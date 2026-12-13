"""Group statistics: subject values, hemisphere pooling, families, matrix panels (spec B3.3-B3.7).

The group level tests one value per subject. This module builds those values in three steps:

1. `subject_table`: the long table of one measure (spec B3.7, ``desc-<measure>_subjects.tsv``),
   one row per subject, condition, band and ordered node pair, with the node regions and
   hemispheres of the result sidecar and the node exclusions of `read_exclusions`.
2. `region_values`: the hemisphere pooling of spec B3.3 for one ``[[group.family]]`` block:
   select the edges whose source region is in ``sources`` and target region in ``targets``,
   drop the excluded edges, keep the ipsilateral or contralateral node pairs, require one edge
   per (region pair, hemisphere pair), and take the arithmetic mean over the available pairs.
   With ``hemispheres = "none"`` every edge is its own hypothesis, keyed by the node names.
3. `test_vector`: the values of one hypothesis and one test, one entry per subject: the value of
   one condition (``zero:<c>``) or the difference ``a - b`` of the pooled values (``<a>-<b>``,
   the difference is taken after the mean, spec A9).

Two functions test them (spec B3.4-B3.6), each test with
`dirconn.stats.signed_rank.signed_rank_test` and each correction family with
`dirconn.stats.signed_rank.adjust`:

4. `family_stats`: the tests of one ``[[group.family]]`` block (``desc-<family>_stats.tsv``).
   One correction family per (family, side, measure, test); its hypotheses are the region pairs
   (or, with ``hemispheres = "none"``, the node pairs).
5. `matrix_panels`: the panels of one ``[[group.matrix]]`` block
   (``desc-<matrix>_<test>_matrix.tsv``). One panel and one correction family per test; only
   the node pairs ``i < j`` are tested, and the results are mirrored to ``(j, i)``.

A subject left out of a test gets a reason from the fixed words of the group level (plan R4):
``design_skipped: <text>``, ``missing_result`` and ``stale_result`` come from
`dirconn.workflows.group_inputs`; this module adds ``excluded_node`` (the only available node
pairs touch a node of the ``exclude_nodes`` table), ``no_edge`` (no available node pair) and
``hemisphere_mismatch`` (the two conditions of a paired test have different available node
pairs).

Missing text values (no session, no region, no hemisphere, not excluded, no reason) are missing
in the returned tables: ``None`` in an ``object`` column or NaN in a ``str`` column, depending on
the pandas version and the column. Test them with `pandas.isna`, not `numpy.isnan`; the group
outputs write them as ``n/a``.

Every error caused by the data (the participant results, the ``exclude_nodes`` table, or a
configuration that does not fit them) is a
`dirconn.workflows.group_inputs.GroupInputError`, so the command line exits with code 2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dirconn.io.derivatives import read_edges
from dirconn.stats.signed_rank import SignedRankResult, adjust, signed_rank_test
from dirconn.workflows.group_config import FamilyConfig, MatrixConfig, TestSpec, parse_test
from dirconn.workflows.group_inputs import (
    DESIGN_SKIPPED,
    MISSING_RESULT,
    STALE_RESULT,
    GroupInputError,
    GroupInputs,
    ResultRef,
    SubjectInputs,
)
from dirconn.workflows.measures import (
    Measure,
    check_measure,
    is_antisymmetric,
    measure_values,
    parse_measure,
)

__all__ = [
    "EXCLUSION_COLUMNS",
    "MATRIX_COLUMNS",
    "REASON_WORDS",
    "STATS_COLUMNS",
    "SUBJECT_COLUMNS",
    "VALUE_COLUMNS",
    "family_stats",
    "matrix_panels",
    "read_exclusions",
    "region_values",
    "subject_table",
    "test_vector",
]

#: Columns of the ``exclude_nodes`` table (`read_exclusions`).
EXCLUSION_COLUMNS: tuple[str, ...] = ("participant_id", "node", "reason")
#: Columns of the subject long table (`subject_table`, ``desc-<measure>_subjects.tsv``).
SUBJECT_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "session",
    "condition",
    "plan",
    "source",
    "target",
    "source_region",
    "target_region",
    "source_hemisphere",
    "target_hemisphere",
    "band",
    "value",
    "excluded",
)
#: Columns of the pooled values (`region_values`, ``desc-<family>_values.tsv``).
VALUE_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "condition",
    "hypothesis",
    "source_region",
    "target_region",
    "source",
    "target",
    "side",
    "value",
    "pairs",
    "reason",
)
#: Columns of the family tests (`family_stats`, ``desc-<family>_stats.tsv``).
STATS_COLUMNS: tuple[str, ...] = (
    "family_id",
    "family",
    "index",
    "family_size",
    "side",
    "measure",
    "test",
    "hypothesis",
    "source_region",
    "target_region",
    "source",
    "target",
    "n",
    "n_zero",
    "n_ties",
    "method",
    "median",
    "q1",
    "q3",
    "mean",
    "p",
    "p_adj",
    "rbc",
    "correction",
    "exploratory",
)
#: Columns of a matrix panel (`matrix_panels`, ``desc-<matrix>_<test>_matrix.tsv``).
MATRIX_COLUMNS: tuple[str, ...] = (
    "i",
    "j",
    "source",
    "target",
    "n",
    "n_zero",
    "n_ties",
    "method",
    "median",
    "q1",
    "q3",
    "mean",
    "p",
    "p_adj",
    "rbc",
)

#: Reason of a hypothesis whose only available node pairs touch an excluded node.
EXCLUDED_NODE = "excluded_node"
#: Reason of a hypothesis without an available node pair.
NO_EDGE = "no_edge"
#: Reason of a paired test whose two conditions have different available node pairs.
HEMISPHERE_MISMATCH = "hemisphere_mismatch"
#: Every reason a subject can be left out of a test (plan R4), in the order of the report's
#: explanation list. `DESIGN_SKIPPED` carries the plan's text after a colon.
REASON_WORDS: tuple[str, ...] = (
    MISSING_RESULT,
    STALE_RESULT,
    DESIGN_SKIPPED,
    NO_EDGE,
    EXCLUDED_NODE,
    HEMISPHERE_MISMATCH,
)

#: The two lateral `dirconn.data.channels.ChannelMeta` hemispheres; ``"mid"`` and ``None`` are
#: neither.
_LATERAL = ("lh", "rh")
_SIDES = {"ipsilateral": "ipsi", "contralateral": "contra", "none": "none"}
_PAIR_SEP = ">"
_PAIRS_SEP = ";"


def _node_labels(subject: SubjectInputs) -> set[str]:
    """Return every ``NodeLabels`` entry of the subject's valid results."""
    labels: set[str] = set()
    for ref in subject.results.values():
        nodes = ref.meta.get("NodeLabels")
        if isinstance(nodes, list):
            labels.update(str(node) for node in nodes)
    return labels


def read_exclusions(path: Path | None, inputs: GroupInputs) -> pd.DataFrame:
    """Read the ``exclude_nodes`` table and check it against the inputs.

    Parameters
    ----------
    path : Path or None
        The tab-separated table, resolved for reading
        (`dirconn.workflows.group_config.exclude_nodes_path`); ``None`` when ``exclude_nodes`` is
        not set.
    inputs : GroupInputs
        The group inputs.

    Returns
    -------
    pandas.DataFrame
        Columns `EXCLUSION_COLUMNS` (``participant_id``, ``node``, ``reason``), all text exactly
        as written (no value is read as missing). Other columns of the file are dropped, and so
        are the rows of a participant that has a ``sub-<label>`` directory in ``inputs.root`` but
        is not in ``inputs`` (left out by ``--participant-label``). An empty table with these
        columns when ``path`` is ``None``.

    Raises
    ------
    GroupInputError
        If the file cannot be read or is empty (0 bytes); if the table lacks one of the three
        columns; if a ``participant_id`` does not start with
        ``sub-`` or has no ``sub-<label>`` directory in ``inputs.root``; if a ``node`` is not in
        the ``NodeLabels`` of any valid result of that participant (plan R18: a misspelt node
        must not be ignored). A participant without valid results (skipped plan, missing or
        stale results only) cannot be checked; its rows are kept.
    """
    if path is None:
        return pd.DataFrame({column: pd.Series([], dtype=object) for column in EXCLUSION_COLUMNS})
    try:
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise GroupInputError(
            f"the exclude_nodes table {path} is empty; it needs a header line with the columns "
            f"{list(EXCLUSION_COLUMNS)}."
        ) from None
    except (OSError, ValueError) as exc:
        raise GroupInputError(f"cannot read the exclude_nodes table {path}: {exc}") from None
    missing = [column for column in EXCLUSION_COLUMNS if column not in table.columns]
    if missing:
        raise GroupInputError(
            f"the exclude_nodes table {path} has no column(s) {missing}; it needs the columns "
            f"{list(EXCLUSION_COLUMNS)}."
        )
    table = table.loc[:, list(EXCLUSION_COLUMNS)]
    subjects = {f"sub-{s.participant}": s for s in inputs.subjects}
    keep: list[bool] = []
    for line, (pid, node) in enumerate(
        zip(table["participant_id"], table["node"], strict=True), start=2
    ):
        if not pid.startswith("sub-"):
            raise GroupInputError(
                f"{path}, line {line}: participant_id {pid!r} must start with 'sub-'."
            )
        if pid not in subjects:
            if not (inputs.root / pid).is_dir():
                raise GroupInputError(
                    f"{path}, line {line}: participant {pid!r} has no directory in "
                    f"{inputs.root}; check the spelling."
                )
            keep.append(False)
            continue
        labels = _node_labels(subjects[pid])
        if labels and node not in labels:
            raise GroupInputError(
                f"{path}, line {line}: {pid} has no node {node!r} (its nodes: "
                f"{', '.join(sorted(labels))}); check the spelling."
            )
        keep.append(True)
    return table.loc[keep].reset_index(drop=True)


def _edge_table(ref: ResultRef, measure: Measure) -> pd.DataFrame:
    """Read one result's ``_edges.tsv``; a damaged table is a data error, not a traceback.

    Parameters
    ----------
    ref : ResultRef
        The result to read.
    measure : Measure
        The measure the table is read for; its ``desc`` goes into the message.

    Returns
    -------
    pandas.DataFrame
        The table, as `dirconn.io.derivatives.read_edges` reads it.

    Raises
    ------
    GroupInputError
        If the file cannot be read or holds no bytes at all (pandas raises a ``ValueError``
        subclass for an empty or unparsable table), or if it has no ``band`` column. Both mean a
        half-written or damaged participant output, which ADR 0009 refuses with one message.
    """
    try:
        edges = read_edges(ref.edges)
    except (OSError, ValueError) as exc:
        raise GroupInputError(
            f"cannot read the edge table {ref.edges} of {measure.desc!r}: {exc}"
        ) from None
    if "band" not in edges.columns:
        columns = ", ".join(str(column) for column in edges.columns) or "none"
        raise GroupInputError(
            f"the edge table {ref.edges} of {measure.desc!r} has no 'band' column "
            f"(columns: {columns}); it is damaged. Rerun the participant level for this subject."
        )
    return edges


def _node_meta(meta: dict[str, Any], key: str, labels: list[str], where: str) -> dict[str, Any]:
    """Map each node label to its entry of the sidecar list ``key`` (``None`` when absent)."""
    entries = meta.get(key)
    if entries is None:
        return dict.fromkeys(labels)
    if not isinstance(entries, list) or len(entries) != len(labels):
        raise GroupInputError(f"{where}: {key} does not have one entry per node of NodeLabels.")
    return dict(zip(labels, entries, strict=True))


def _subject_rows(
    subject: SubjectInputs, condition: str, measure: Measure, excluded: set[str]
) -> pd.DataFrame:
    """Return the `SUBJECT_COLUMNS` rows of one subject and condition."""
    ref = subject.results[(condition, measure.desc)]
    where = str(ref.sidecar)
    try:
        check_measure(measure, ref.meta)
    except ValueError as exc:
        raise GroupInputError(f"{where}: {exc}") from None
    labels = ref.meta.get("NodeLabels")
    if not isinstance(labels, list):
        raise GroupInputError(f"{where} has no NodeLabels list.")
    labels = [str(label) for label in labels]
    regions = _node_meta(ref.meta, "NodeRegions", labels, where)
    hemispheres = _node_meta(ref.meta, "NodeHemispheres", labels, where)
    edges = _edge_table(ref, measure)
    frames = []
    for band in dict.fromkeys(edges["band"]):
        try:
            values = measure_values(measure, edges, band)
        except (ValueError, KeyError) as exc:
            raise GroupInputError(f"{ref.edges}: {exc}") from None
        sources = values.index.get_level_values("source").to_list()
        targets = values.index.get_level_values("target").to_list()
        unknown = sorted(set(sources + targets) - set(labels))
        if unknown:
            raise GroupInputError(f"{ref.edges}: nodes {unknown} are not in the NodeLabels.")
        frames.append(
            pd.DataFrame(
                {
                    "source": sources,
                    "target": targets,
                    "source_region": [regions[s] for s in sources],
                    "target_region": [regions[t] for t in targets],
                    "source_hemisphere": [hemispheres[s] for s in sources],
                    "target_hemisphere": [hemispheres[t] for t in targets],
                    "band": band,
                    "value": values.to_numpy(dtype=float),
                    "excluded": [
                        EXCLUDED_NODE if s in excluded or t in excluded else None
                        for s, t in zip(sources, targets, strict=True)
                    ],
                }
            )
        )
    rows = pd.concat(frames, ignore_index=True) if frames else _empty(SUBJECT_COLUMNS[4:])
    rows.insert(0, "participant_id", f"sub-{subject.participant}")
    rows.insert(1, "session", None if subject.session is None else f"ses-{subject.session}")
    rows.insert(2, "condition", condition)
    rows.insert(3, "plan", subject.plan)
    return rows


def _empty(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series([], dtype=float if c == "value" else object) for c in columns}
    )


def subject_table(inputs: GroupInputs, measure: Measure, exclusions: pd.DataFrame) -> pd.DataFrame:
    """Return the subject long table of one measure (spec B3.7).

    Parameters
    ----------
    inputs : GroupInputs
        The group inputs; the results of ``measure.desc`` are read.
    measure : Measure
        The measure.
    exclusions : pandas.DataFrame
        The `read_exclusions` table.

    Returns
    -------
    pandas.DataFrame
        Columns `SUBJECT_COLUMNS`, in this order: ``participant_id`` (``sub-<label>``),
        ``session`` (``ses-<label>``, missing without a session), ``condition``, ``plan``,
        ``source``, ``target``,
        ``source_region``, ``target_region``, ``source_hemisphere``, ``target_hemisphere`` (from
        the sidecar's ``NodeLabels``, ``NodeRegions`` and ``NodeHemispheres``; missing when the
        field is absent or the entry is null), ``band``, ``value`` (float, `measure_values`) and
        ``excluded`` (``"excluded_node"`` when the source or the target is excluded for that
        participant, else missing). Missing values are ``None`` or NaN; test them with
        `pandas.isna`. One row per subject, condition, band of the edge table and
        ordered node pair. Rows are sorted by participant and condition (both as text); within
        one result they follow the edge table (bands, then pairs, in table order). A skipped
        subject and a ``(condition, measure.desc)`` in the subject's ``problems`` give no rows;
        their reasons are in `dirconn.workflows.group_inputs.SubjectInputs`. An edge table
        without rows also gives no rows, and no reason is recorded for it (not checked in
        0.3.0: dirconn writes no such table for a result with bands).

    Raises
    ------
    GroupInputError
        If the measure cannot be computed from a result (`check_measure`, for example
        ``net()`` of an antisymmetric result), or an edge table is damaged: unreadable or empty
        (`_edge_table`), without a ``band`` column, time-resolved, with a pair twice, without a
        reverse row, or without one of the columns the measure reads (`measure_values`); if a
        sidecar has no ``NodeLabels``, ``NodeRegions`` or ``NodeHemispheres`` of another length,
        or an edge table names a node that is not in ``NodeLabels``.
    """
    excluded_by_pid: dict[str, set[str]] = {}
    for pid, node in zip(exclusions["participant_id"], exclusions["node"], strict=True):
        excluded_by_pid.setdefault(str(pid), set()).add(str(node))
    frames = []
    for subject in sorted(inputs.subjects, key=lambda s: s.participant):
        if subject.skipped is not None:
            continue
        excluded = excluded_by_pid.get(f"sub-{subject.participant}", set())
        conditions = sorted({c for c, desc in subject.results if desc == measure.desc})
        for condition in conditions:
            rows = _subject_rows(subject, condition, measure, excluded)
            if not rows.empty:
                frames.append(rows)
    if not frames:
        return _empty(SUBJECT_COLUMNS)
    table = pd.concat(frames, ignore_index=True)
    return table.loc[:, list(SUBJECT_COLUMNS)]


def _check_regions(rows: pd.DataFrame, family: FamilyConfig) -> None:
    """Raise if a region of ``sources`` or ``targets`` is in no result (plan R18, Ruling 32).

    A region that no subject has would give one hypothesis with no subject at all: ``n = 0``,
    every statistic missing and exit code 0. A misspelt region is refused instead, as a misspelt
    measure or node is (ADR 0009). A region that only *some* subjects have is kept; those
    subjects get ``no_edge``.
    """
    known = ", ".join(
        sorted(
            {str(region) for region in rows["source_region"].dropna()}
            | {str(region) for region in rows["target_region"].dropna()}
        )
    )
    for field, wanted, column in (
        ("sources", family.sources, "source_region"),
        ("targets", family.targets, "target_region"),
    ):
        present = set(rows[column].dropna())
        unknown = [region for region in wanted if region not in present]
        if unknown:
            raise GroupInputError(
                f"family {family.name}: the {field} region(s) {unknown} are in no result of band "
                f"{family.band!r} (its regions: {known or 'none'}). Check the spelling against "
                "NodeRegions in the result sidecars."
            )


def _check_lateral(rows: pd.DataFrame, family: FamilyConfig) -> None:
    """Raise if a node of a candidate edge has no lateral hemisphere (spec B3.3)."""
    for end in ("source", "target"):
        bad = rows.loc[~rows[f"{end}_hemisphere"].isin(_LATERAL)]
        if not bad.empty:
            first = bad.iloc[0]
            hemisphere = first[f"{end}_hemisphere"]
            shown = None if pd.isna(hemisphere) else hemisphere
            raise GroupInputError(
                f"family {family.name}: node {first[end]!r} of {first['participant_id']} "
                f"({first['condition']}) has hemisphere {shown!r}; hemispheres = "
                f"{family.hemispheres!r} needs 'lh' or 'rh' for every node of the source and "
                "target regions. Exclude the node (exclude_nodes) or use hemispheres = 'none'."
            )


def _pool(group: pd.DataFrame) -> tuple[float, Any]:
    """Return the mean and the ``pairs`` text of the available edges of one group."""
    available = group.loc[np.isfinite(group["value"].to_numpy(dtype=float))]
    if available.empty:
        return float("nan"), None
    pairs = sorted(
        zip(available["source"] + _PAIR_SEP + available["target"], available["value"], strict=True)
    )
    value = float(np.mean(np.array([v for _, v in pairs], dtype=float)))
    return value, _PAIRS_SEP.join(name for name, _ in pairs)


def region_values(table: pd.DataFrame, family: FamilyConfig) -> pd.DataFrame:
    """Pool the subject values of one family over hemispheres (spec B3.3, steps 1-4).

    Parameters
    ----------
    table : pandas.DataFrame
        A `subject_table` of one of the family's measures.
    family : FamilyConfig
        The ``[[group.family]]`` block; its ``band``, ``sources``, ``targets`` and
        ``hemispheres`` are used.

    Returns
    -------
    pandas.DataFrame
        Columns `VALUE_COLUMNS`, in this order: ``participant_id``, ``condition``,
        ``hypothesis``, ``source_region``, ``target_region``, ``source``, ``target``, ``side``,
        ``value``, ``pairs``, ``reason``.

        - ``ipsilateral`` and ``contralateral``: one row per (participant, condition) of the
          table and region pair of ``sources x targets`` (in configuration order, sources
          outer). ``hypothesis`` is ``"<source_region>-><target_region>"``; ``source`` and
          ``target`` are missing; ``side`` is ``"ipsi"`` or ``"contra"``.
        - ``none``: one row per (participant, condition) and matching node pair seen in any
          row of the table. ``hypothesis`` is ``"<source>-><target>"``; ``side`` is
          ``"none"``. The node pairs of one region pair follow their first appearance in the
          table (the ``NodeLabels`` order of the first subject that has them). An excluded edge
          with a finite value also makes its node pair a hypothesis, so the subject that
          excluded it is reported with ``"excluded_node"``.

        ``value`` is the arithmetic mean (`numpy.mean`, in ``pairs`` order) of the available
        edges: edges of ``family.band`` on the family's side whose value is finite and that are
        not excluded. An infinite value counts as not available, so the other hemisphere is
        used (the hand-written ds004998 analysis averages it in; dirconn writes finite values).
        ``pairs`` lists the available edges as ``"<source>><target>"``, sorted by name and
        joined by ``";"``. Without an available edge, ``value`` and ``pairs`` are missing
        (NaN, ``None``) and ``reason`` is ``"excluded_node"`` when an excluded edge on the
        family's side had a finite value (spec B3.3 step 1), else ``"no_edge"``; with an
        available edge ``reason`` is missing. Rows are sorted by participant and condition (as
        in ``table``), then by hypothesis order.

    Raises
    ------
    GroupInputError
        If ``table`` has rows but none of ``family.band``; if a region of ``family.sources`` or
        ``family.targets`` is in no row of that band (`_check_regions`); with ``ipsilateral`` or
        ``contralateral``, if a node of a selected edge (source region in ``sources``, target
        region in ``targets``, not excluded) has a hemisphere other than ``"lh"`` or ``"rh"``
        (null or ``"mid"``), or a (participant, condition, region pair, hemisphere pair) has more
        than one edge (spec B3.3 step 3); with ``none``, if one node pair has different regions
        in different rows.
    """
    if table.empty:
        return _empty(VALUE_COLUMNS)
    rows = table.loc[table["band"] == family.band]
    if rows.empty:
        bands = ", ".join(sorted(str(b) for b in table["band"].unique()))
        raise GroupInputError(
            f"family {family.name}: band {family.band!r} is not in the subject table "
            f"(bands: {bands})."
        )
    _check_regions(rows, family)
    units = list(dict.fromkeys(zip(rows["participant_id"], rows["condition"], strict=True)))
    in_family = rows["source_region"].isin(family.sources) & rows["target_region"].isin(
        family.targets
    )
    is_excluded = rows["excluded"].notna()
    candidates = rows.loc[in_family & ~is_excluded]
    # Excluded edges that would have been available: their unit gets "excluded_node", not
    # "no_edge", when nothing else is available (spec B3.3 step 1, plan R4).
    dropped = rows.loc[in_family & is_excluded & np.isfinite(rows["value"].to_numpy(dtype=float))]
    side = _SIDES[family.hemispheres]
    if side == "none":
        return _pool_nodes(candidates, dropped, units, family)
    _check_lateral(candidates, family)
    candidates = candidates.loc[_on_side(candidates, side)]
    dropped = dropped.loc[
        dropped["source_hemisphere"].isin(_LATERAL)
        & dropped["target_hemisphere"].isin(_LATERAL)
        & _on_side(dropped, side)
    ]
    had_edge = set(
        zip(
            dropped["participant_id"],
            dropped["condition"],
            dropped["source_region"],
            dropped["target_region"],
            strict=True,
        )
    )
    keys = [
        "participant_id",
        "condition",
        "source_region",
        "target_region",
        "source_hemisphere",
        "target_hemisphere",
    ]
    counts = candidates.groupby(keys, sort=False).size()
    if (counts > 1).any():
        key = counts.index[counts.to_numpy() > 1][0]
        twice = candidates.loc[(candidates[keys] == pd.Series(key, index=keys)).all(axis=1)]
        names = ", ".join(twice["source"] + "->" + twice["target"])
        raise GroupInputError(
            f"family {family.name}: {key[0]} ({key[1]}) has more than one edge from region "
            f"{key[2]} ({key[4]}) to region {key[3]} ({key[5]}): {names}. The group level needs "
            "exactly one edge per region pair and hemisphere pair; exclude the extra nodes "
            "(exclude_nodes)."
        )
    groups = dict(
        iter(candidates.groupby(["participant_id", "condition", "source_region", "target_region"]))
    )
    out = []
    for pid, condition in units:
        for source_region in family.sources:
            for target_region in family.targets:
                unit = (pid, condition, source_region, target_region)
                group = groups.get(unit)
                value, pairs = (float("nan"), None) if group is None else _pool(group)
                reason = None
                if pairs is None:
                    reason = EXCLUDED_NODE if unit in had_edge else NO_EDGE
                out.append(
                    {
                        "participant_id": pid,
                        "condition": condition,
                        "hypothesis": f"{source_region}->{target_region}",
                        "source_region": source_region,
                        "target_region": target_region,
                        "source": None,
                        "target": None,
                        "side": side,
                        "value": value,
                        "pairs": pairs,
                        "reason": reason,
                    }
                )
    return pd.DataFrame(out, columns=list(VALUE_COLUMNS))


def _on_side(rows: pd.DataFrame, side: str) -> pd.Series:
    """Whether each edge joins the same (``"ipsi"``) or opposite (``"contra"``) hemispheres."""
    same = rows["source_hemisphere"] == rows["target_hemisphere"]
    return same if side == "ipsi" else ~same


def _pool_nodes(
    candidates: pd.DataFrame,
    dropped: pd.DataFrame,
    units: list[tuple[str, str]],
    family: FamilyConfig,
) -> pd.DataFrame:
    """`region_values` for ``hemispheres = "none"``: one hypothesis per node pair.

    ``candidates`` are the edges that are not excluded; ``dropped`` the excluded edges with a
    finite value. Both make node pairs hypotheses, in table order; only ``candidates`` must have
    one region pair per node pair (an excluded node is a way out of a conflict).
    """
    regions: dict[tuple[str, str], tuple[str, str]] = {}
    for s, t, sr, tr in zip(
        candidates["source"],
        candidates["target"],
        candidates["source_region"],
        candidates["target_region"],
        strict=True,
    ):
        if regions.setdefault((s, t), (sr, tr)) != (sr, tr):
            raise GroupInputError(
                f"family {family.name}: the edge {s}->{t} has regions {regions[(s, t)]} in one "
                f"result and {(sr, tr)} in another."
            )
    seen = sorted(
        zip(
            [*candidates.index, *dropped.index],
            [*candidates["source"], *dropped["source"]],
            [*candidates["target"], *dropped["target"]],
            [*candidates["source_region"], *dropped["source_region"]],
            [*candidates["target_region"], *dropped["target_region"]],
            strict=True,
        )
    )
    for _, s, t, sr, tr in seen:
        regions.setdefault((s, t), (sr, tr))
    first = list(dict.fromkeys((s, t) for _, s, t, _, _ in seen))
    order = {region: k for k, region in enumerate(family.sources)}
    order_t = {region: k for k, region in enumerate(family.targets)}
    hypotheses = sorted(first, key=lambda st: (order[regions[st][0]], order_t[regions[st][1]]))
    values = {
        (pid, condition, s, t): value
        for pid, condition, s, t, value in zip(
            candidates["participant_id"],
            candidates["condition"],
            candidates["source"],
            candidates["target"],
            candidates["value"],
            strict=True,
        )
    }
    had_edge = set(
        zip(
            dropped["participant_id"],
            dropped["condition"],
            dropped["source"],
            dropped["target"],
            strict=True,
        )
    )
    out = []
    for pid, condition in units:
        for s, t in hypotheses:
            value = float(values.get((pid, condition, s, t), float("nan")))
            available = bool(np.isfinite(value))
            reason = None
            if not available:
                reason = EXCLUDED_NODE if (pid, condition, s, t) in had_edge else NO_EDGE
            out.append(
                {
                    "participant_id": pid,
                    "condition": condition,
                    "hypothesis": f"{s}->{t}",
                    "source_region": regions[(s, t)][0],
                    "target_region": regions[(s, t)][1],
                    "source": s,
                    "target": t,
                    "side": "none",
                    "value": value if available else float("nan"),
                    "pairs": f"{s}{_PAIR_SEP}{t}" if available else None,
                    "reason": reason,
                }
            )
    return pd.DataFrame(out, columns=list(VALUE_COLUMNS))


def test_vector(
    values: pd.DataFrame, hypothesis: str, test: TestSpec
) -> tuple[pd.Series, dict[str, str]]:
    """Return the per-subject values of one hypothesis and test (spec B3.3, step 5).

    Parameters
    ----------
    values : pandas.DataFrame
        A `region_values` table.
    hypothesis : str
        The hypothesis (its ``hypothesis`` column).
    test : TestSpec
        The test: ``zero`` takes the value of condition ``test.a``; ``diff`` takes
        ``value(a) - value(b)``, the difference of the pooled values.

    Returns
    -------
    pandas.Series
        Float values indexed by ``participant_id`` (sorted), named ``hypothesis``.
    dict of str to str
        The participants left out, sorted, with their reason. When a needed value is NaN, the
        reason is the ``reason`` of that row (``"excluded_node"`` or ``"no_edge"``; for
        ``diff``, the first one given, condition ``a`` first). For ``diff``,
        ``"hemisphere_mismatch"`` when the two conditions have different ``pairs``: the node
        pairs are compared, so two conditions with the same hemisphere pairs but different node
        labels also differ. A participant without a row for a needed condition is in neither
        output:
        its condition was skipped, missing or stale (`dirconn.workflows.group_inputs`), and the
        caller takes the reason from there.

    Raises
    ------
    ValueError
        If ``values`` has rows but none of ``hypothesis``, or a (participant, condition) has more
        than one row of ``hypothesis``: the arguments do not come from `region_values`.
    """
    rows = values.loc[values["hypothesis"] == hypothesis]
    if rows.empty and not values.empty:
        raise ValueError(f"hypothesis {hypothesis!r} is not in the values.")
    if rows.duplicated(["participant_id", "condition"]).any():
        raise ValueError(
            f"hypothesis {hypothesis!r} has more than one row per subject and condition."
        )
    by_key = {
        (pid, condition): (value, pairs, reason)
        for pid, condition, value, pairs, reason in zip(
            rows["participant_id"],
            rows["condition"],
            rows["value"],
            rows["pairs"],
            rows["reason"],
            strict=True,
        )
    }
    needed = [test.a] if test.kind == "zero" else [test.a, str(test.b)]
    kept: dict[str, float] = {}
    excluded: dict[str, str] = {}
    for pid in sorted(set(rows["participant_id"])):
        if any((pid, c) not in by_key for c in needed):
            continue
        found = [by_key[(pid, c)] for c in needed]
        if any(not np.isfinite(value) for value, _, _ in found):
            reasons = [
                str(reason)
                for value, _, reason in found
                if not np.isfinite(value) and not pd.isna(reason)
            ]
            excluded[pid] = reasons[0] if reasons else NO_EDGE
        elif len(found) == 2 and found[0][1] != found[1][1]:
            excluded[pid] = HEMISPHERE_MISMATCH
        else:
            a = float(found[0][0])
            kept[pid] = a if len(found) == 1 else a - float(found[1][0])
    vector = pd.Series(kept, dtype=float, name=hypothesis)
    vector.index.name = "participant_id"
    return vector, excluded


# Not a pytest test, although its name starts with "test": test modules may import it.
test_vector.__test__ = False  # type: ignore[attr-defined]


def _test_spec(text: str) -> TestSpec:
    """Parse a test of a validated configuration.

    `dirconn.workflows.group_config.GroupConfig` has checked the test against its two
    conditions. The blocks do not hold the conditions, so the test is parsed against the
    conditions it names.
    """
    if text.startswith("zero:"):
        named = (text.removeprefix("zero:"), "")
    else:
        a, _, b = text.partition("-")
        named = (a, b)
    return parse_test(text, named)


def _result_fields(result: SignedRankResult | None) -> dict[str, Any]:
    """Return the statistics columns of one test; ``None`` gives a cell without a test."""
    nan = float("nan")
    if result is None:
        return {
            "n": 0,
            "n_zero": None,
            "n_ties": None,
            "method": None,
            "median": nan,
            "q1": nan,
            "q3": nan,
            "mean": nan,
            "p": nan,
            "rbc": nan,
        }
    return {
        "n": result.n,
        "n_zero": result.n_zero,
        "n_ties": result.n_ties,
        "method": result.method,
        "median": result.median,
        "q1": result.q1,
        "q3": result.q3,
        "mean": result.mean,
        "p": result.p,
        "rbc": result.rbc,
    }


def _frame(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> pd.DataFrame:
    """Build a table of test rows: ``n`` as int64, ``n_zero`` and ``n_ties`` as ``Int64``."""
    frame = pd.DataFrame(rows, columns=list(columns))
    frame["n"] = np.array([row["n"] for row in rows], dtype=np.int64)
    for column in ("n_zero", "n_ties"):
        frame[column] = pd.array([row[column] for row in rows], dtype="Int64")
    return frame


def _hypotheses(values: pd.DataFrame, family: FamilyConfig) -> list[tuple[str, Any, Any, Any, Any]]:
    """Return the hypotheses of one measure in family order.

    Each entry is ``(hypothesis, source_region, target_region, source, target)``.
    """
    if family.hemispheres != "none":
        return [
            (f"{source}->{target}", source, target, None, None)
            for source in family.sources
            for target in family.targets
        ]
    seen = dict.fromkeys(
        zip(
            values["hypothesis"],
            values["source_region"],
            values["target_region"],
            values["source"],
            values["target"],
            strict=True,
        )
    )
    order_s = {region: k for k, region in enumerate(family.sources)}
    order_t = {region: k for k, region in enumerate(family.targets)}
    # A stable sort: within one region pair the node pairs keep the order of `region_values`.
    return sorted(
        seen, key=lambda h: (order_s.get(h[1], len(order_s)), order_t.get(h[2], len(order_t)))
    )


def family_stats(
    values_by_measure: Mapping[str, pd.DataFrame], family: FamilyConfig
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Test the hypotheses of one ``[[group.family]]`` block (spec B3.4, B3.5).

    Parameters
    ----------
    values_by_measure : mapping of str to pandas.DataFrame
        The `region_values` table of each measure of the block, keyed by the measure text as
        written in ``family.measures``.
    family : FamilyConfig
        The block. One correction family per (family, side, measure, test).

    Returns
    -------
    pandas.DataFrame
        Columns `STATS_COLUMNS`, one row per measure, test and hypothesis: measures in
        configuration order, then tests in configuration order, then hypotheses. Hypotheses
        are the region pairs ``sources x targets`` in configuration order (sources outer); with
        ``hemispheres = "none"`` the node pairs, sorted by region pair in configuration order
        and, within one region pair, in the order of ``region_values`` (the ``NodeLabels`` order
        of the first subject that has them).

        - ``family_id`` is ``"<family>/<side>/<measure>/<test>"`` (measure and test as written),
          ``side`` is ``"ipsi"``, ``"contra"`` or ``"none"``.
        - ``index`` numbers every row of one correction family from 1, in row order, also the
          rows without a p-value; ``family_size`` is the number of rows of the family with a
          p-value (the rows that enter the correction).
        - ``source`` and ``target`` are missing for ``ipsilateral`` and ``contralateral``.
        - ``n`` (int), ``n_zero``, ``n_ties`` (nullable ``Int64``), ``method``, ``median``,
          ``q1``, ``q3``, ``mean``, ``p`` and ``rbc`` come from
          `dirconn.stats.signed_rank.signed_rank_test` on the `test_vector`. With ``n < 5``
          only ``n`` is set; with every value 0 (``n >= 5``) ``method``, ``p`` and ``rbc`` are
          missing (plan R8). Missing values are NaN or ``pandas.NA`` (``n_zero``, ``n_ties``)
          or missing text (``method``); test them with `pandas.isna`.
        - ``p_adj`` is `dirconn.stats.signed_rank.adjust` of the family's ``p`` with
          ``family.correction``; a row without ``p`` is outside the family and has no
          ``p_adj``.
        - ``correction`` and ``exploratory`` repeat the block's fields.
    list of dict
        For provenance, one entry per row, in row order: ``{"FamilyId": str, "Hypothesis": str,
        "Included": [participant_id, ...], "Excluded": {participant_id: reason}}``. ``Included``
        is the participants of the test vector (also when ``n < 5``); ``Excluded`` holds the
        reasons of `test_vector` (``"no_edge"``, ``"excluded_node"``,
        ``"hemisphere_mismatch"``). A participant without values for a needed condition (a
        skipped plan, a missing or stale result) is in neither; the caller adds it from
        `dirconn.workflows.group_inputs.GroupInputs`.

    Raises
    ------
    ValueError
        If ``values_by_measure`` lacks a measure of ``family.measures`` (a programming error).
    """
    missing = [text for text in family.measures if text not in values_by_measure]
    if missing:
        raise ValueError(f"family {family.name}: no values for the measure(s) {missing}.")
    side = _SIDES[family.hemispheres]
    rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for text in family.measures:
        values = values_by_measure[text]
        hypotheses = _hypotheses(values, family)
        for test_text in family.tests:
            test = _test_spec(test_text)
            family_id = f"{family.name}/{side}/{text}/{test_text}"
            block: list[dict[str, Any]] = []
            for hypothesis, source_region, target_region, source, target in hypotheses:
                vector, excluded = test_vector(values, hypothesis, test)
                result = signed_rank_test(vector.to_numpy(dtype=float))
                block.append(
                    {
                        "family_id": family_id,
                        "family": family.name,
                        "side": side,
                        "measure": text,
                        "test": test_text,
                        "hypothesis": hypothesis,
                        "source_region": source_region,
                        "target_region": target_region,
                        "source": source,
                        "target": target,
                        **_result_fields(result),
                        "correction": family.correction,
                        "exploratory": family.exploratory,
                    }
                )
                provenance.append(
                    {
                        "FamilyId": family_id,
                        "Hypothesis": hypothesis,
                        "Included": [str(pid) for pid in vector.index],
                        "Excluded": dict(excluded),
                    }
                )
            p = np.array([row["p"] for row in block], dtype=float)
            p_adj = adjust(p, family.correction)
            size = int(np.isfinite(p).sum())
            for index, (row, q) in enumerate(zip(block, p_adj, strict=True), start=1):
                row.update(index=index, family_size=size, p_adj=float(q))
            rows.extend(block)
    return _frame(rows, STATS_COLUMNS), provenance


def _node_list(ref: ResultRef) -> list[str]:
    labels = ref.meta.get("NodeLabels")
    if not isinstance(labels, list):
        raise GroupInputError(f"{ref.sidecar} has no NodeLabels list.")
    return [str(label) for label in labels]


def _matrix_nodes(
    matrix: MatrixConfig, measure: Measure, refs: Sequence[tuple[ResultRef, list[str]]]
) -> list[str]:
    """Return the panel nodes: the configured list, or the first subject's ``NodeLabels``."""
    if matrix.nodes != "all":
        known = {label for _, labels in refs for label in labels}
        absent = [node for node in matrix.nodes if node not in known]
        if absent:
            raise GroupInputError(
                f"matrix {matrix.name}: node(s) {absent} are in no result of {measure.desc!r}; "
                "check the spelling (the nodes are matched to the NodeLabels of the sidecars)."
            )
        return list(matrix.nodes)
    if not refs:
        raise GroupInputError(
            f"matrix {matrix.name}: nodes = 'all' takes the nodes of the first subject, but no "
            f"subject has a result of {measure.desc!r}."
        )
    first, nodes = refs[0]
    for ref, labels in refs[1:]:
        if labels != nodes:
            raise GroupInputError(
                f"matrix {matrix.name}: nodes = 'all' needs the same NodeLabels, in the same "
                f"order, in every result; {first.sidecar} has {nodes} and {ref.sidecar} has "
                f"{labels}. List the nodes of the matrix explicitly."
            )
    return list(nodes)


def _subject_matrix(
    ref: ResultRef, measure: Measure, band: str, position: Mapping[str, int]
) -> np.ndarray:
    """Return the N x N measure values of one result; absent nodes and the diagonal are NaN."""
    try:
        values = measure_values(measure, _edge_table(ref, measure), band)
    except (ValueError, KeyError) as exc:
        raise GroupInputError(f"{ref.edges}: {exc}") from None
    n = len(position)
    out = np.full((n, n), np.nan)
    for (source, target), value in zip(values.index, values.to_numpy(dtype=float), strict=True):
        i, j = position.get(source), position.get(target)
        if i is not None and j is not None and i != j:
            out[i, j] = value
    return out


def _without(matrix: np.ndarray, nodes: set[str], position: Mapping[str, int]) -> np.ndarray:
    """Return a copy with the rows and columns of ``nodes`` set to NaN."""
    out = matrix.copy()
    for node in nodes:
        k = position.get(node)
        if k is not None:
            out[k, :] = np.nan
            out[:, k] = np.nan
    return out


def matrix_panels(
    inputs: GroupInputs, matrix: MatrixConfig, exclusions: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]], list[str]]:
    """Test every node pair of one ``[[group.matrix]]`` block (spec A11, B3.6).

    Each subject and condition gives an N x N matrix of the measure in ``matrix.band``: cell
    ``[i, j]`` is the edge ``nodes[i] -> nodes[j]``. A node that the subject's result does not
    have, or that `read_exclusions` excludes for the subject, makes its whole row and column NaN
    for that subject; the diagonal is NaN. A ``zero:<c>`` panel tests the matrices of ``c``; an
    ``<a>-<b>`` panel tests the cell-wise differences ``a - b``.

    Parameters
    ----------
    inputs : GroupInputs
        The group inputs; the results of the matrix measure's desc are read.
    matrix : MatrixConfig
        The block. Each test is one panel and one correction family.
    exclusions : pandas.DataFrame
        The `read_exclusions` table.

    Returns
    -------
    dict of str to pandas.DataFrame
        One panel per test, keyed by `dirconn.workflows.group_config.TestSpec.label` (for
        example ``"zeroMedOff"``, ``"MedOnMinusMedOff"``), in configuration order. Columns
        `MATRIX_COLUMNS`; N x N rows in row-major order (``i`` outer, then ``j``), the diagonal
        included. ``i`` and ``j`` are the positions of ``source`` and ``target`` in the node
        order, from 0.

        - Cells ``i < j``: `dirconn.stats.signed_rank.signed_rank_test` over the subjects
          (non-finite values dropped), as in `family_stats`; ``p_adj`` is
          `dirconn.stats.signed_rank.adjust` with ``matrix.correction`` over the ``p`` of these
          cells only, so a panel of N nodes has at most N(N-1)/2 tests in its family.
        - Cells ``i > j`` mirror cell ``[j, i]`` (spec B3.6, plan R9): ``p``, ``p_adj``, ``n``,
          ``n_zero``, ``n_ties`` and ``method`` are the same; ``median``, ``mean`` and ``rbc``
          are negated; ``q1[i, j] = -q3[j, i]`` and ``q3[i, j] = -q1[j, i]``.
        - The diagonal: ``n`` is 0, every other column is missing.

        ``n`` is int; ``n_zero`` and ``n_ties`` are nullable ``Int64``; missing values are NaN,
        ``pandas.NA`` or missing text, as in `family_stats`.
    list of dict
        For provenance, one entry per test: ``{"Matrix": str, "Test": str (as written),
        "Included": [participant_id, ...], "Excluded": {participant_id: reason}}``, participants
        sorted. A participant is included if it has a finite value in at least one cell
        ``i < j`` of the panel. Excluded are: a skipped plan (``"design_skipped: <text>"``); a
        needed condition without a valid result (``"missing_result"`` or ``"stale_result"``,
        condition ``a`` first); a participant whose cells are all NaN (``"excluded_node"`` when
        it had a finite cell before the exclusions, else ``"no_edge"``). Cell-wise losses of an
        included participant (an absent or excluded node) are not listed; ``n`` of each cell
        shows them.
    list of str
        The node order of the panels.

    Raises
    ------
    GroupInputError
        If a result's measure is not antisymmetric (`dirconn.workflows.measures.is_antisymmetric`
        on its sidecar: only ``i < j`` is tested and mirrored, so ``value(j, i)`` must be
        ``-value(i, j)``) or cannot be computed (`dirconn.workflows.measures.check_measure`); if
        a sidecar has no ``NodeLabels`` list; if an edge table lacks ``matrix.band`` or is
        damaged (`dirconn.workflows.measures.measure_values`). With ``nodes = "all"``: if no
        subject has a result, or the ``NodeLabels`` of a result differ from those of the first
        subject (participants sorted, conditions sorted) in content or order. With a node list:
        if a node is in no result's ``NodeLabels`` (a misspelt node must not give an empty
        row, plan R18).
    """
    measure = parse_measure(matrix.measure)
    tests = [_test_spec(text) for text in matrix.tests]
    needed = sorted({c for test in tests for c in (test.a, test.b) if c is not None})
    subjects = sorted(inputs.subjects, key=lambda s: s.participant)

    refs: list[tuple[ResultRef, list[str]]] = []
    keys: list[tuple[str, str]] = []
    for subject in subjects:
        if subject.skipped is not None:
            continue
        for condition in needed:
            ref = subject.results.get((condition, measure.desc))
            if ref is None:
                continue
            try:
                check_measure(measure, ref.meta)
            except ValueError as exc:
                raise GroupInputError(f"{ref.sidecar}: {exc}") from None
            if not is_antisymmetric(measure, ref.meta):
                raise GroupInputError(
                    f"matrix {matrix.name}: measure {measure.text!r} is not antisymmetric in "
                    f"{ref.sidecar} (its Antisymmetric is not true). A matrix tests only the "
                    "pairs i < j and mirrors them, so it needs an antisymmetric measure, such "
                    "as a time-reversed contrast or net(<desc>)."
                )
            refs.append((ref, _node_list(ref)))
            keys.append((f"sub-{subject.participant}", condition))
    nodes = _matrix_nodes(matrix, measure, refs)
    position = {node: k for k, node in enumerate(nodes)}
    raw = {
        key: _subject_matrix(ref, measure, matrix.band, position)
        for key, (ref, _) in zip(keys, refs, strict=True)
    }
    excluded_nodes: dict[str, set[str]] = {}
    for pid, node in zip(exclusions["participant_id"], exclusions["node"], strict=True):
        excluded_nodes.setdefault(str(pid), set()).add(str(node))

    n = len(nodes)
    upper = [(i, j) for i in range(n) for j in range(i + 1, n)]  # row-major, as numpy.triu
    panels: dict[str, pd.DataFrame] = {}
    provenance: list[dict[str, Any]] = []
    for test in tests:
        conditions = [test.a] if test.b is None else [test.a, test.b]
        stack: list[np.ndarray] = []
        included: list[str] = []
        left_out: dict[str, str] = {}
        for subject in subjects:
            pid = f"sub-{subject.participant}"
            if subject.skipped is not None:
                left_out[pid] = subject.skipped
                continue
            if any((pid, c) not in raw for c in conditions):
                reasons = [
                    subject.problems[(c, measure.desc)]
                    for c in conditions
                    if (pid, c) not in raw and (c, measure.desc) in subject.problems
                ]
                left_out[pid] = reasons[0] if reasons else "missing_result"
                continue
            drop = excluded_nodes.get(pid, set())
            before = raw[(pid, test.a)]
            after = _without(before, drop, position)
            if test.b is not None:
                before = before - raw[(pid, test.b)]
                after = after - _without(raw[(pid, test.b)], drop, position)
            if not any(np.isfinite(after[i, j]) for i, j in upper):
                had = any(np.isfinite(before[i, j]) for i, j in upper)
                left_out[pid] = EXCLUDED_NODE if had else NO_EDGE
                continue
            stack.append(after)
            included.append(pid)
        data = np.array(stack) if stack else np.empty((0, n, n))
        results = {(i, j): signed_rank_test(data[:, i, j]) for i, j in upper}
        p = np.array([results[cell].p for cell in upper], dtype=float)
        p_adj = dict(zip(upper, adjust(p, matrix.correction), strict=True))
        rows: list[dict[str, Any]] = []
        for i in range(n):
            for j in range(n):
                row: dict[str, Any] = {"i": i, "j": j, "source": nodes[i], "target": nodes[j]}
                if i == j:
                    row.update(_result_fields(None), p_adj=float("nan"))
                elif i < j:
                    row.update(_result_fields(results[(i, j)]), p_adj=float(p_adj[(i, j)]))
                else:
                    fields = _result_fields(results[(j, i)])
                    fields.update(
                        median=-fields["median"],
                        q1=-fields["q3"],
                        q3=-fields["q1"],
                        mean=-fields["mean"],
                        rbc=-fields["rbc"],
                    )
                    row.update(fields, p_adj=float(p_adj[(j, i)]))
                rows.append(row)
        panels[test.label] = _frame(rows, MATRIX_COLUMNS)
        provenance.append(
            {"Matrix": matrix.name, "Test": test.text, "Included": included, "Excluded": left_out}
        )
    return panels, provenance, nodes
