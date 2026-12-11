"""Subject values and hemisphere pooling of the group level (spec B3.3, B3.7).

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

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dirconn.io.derivatives import read_edges
from dirconn.workflows.group_config import FamilyConfig, TestSpec
from dirconn.workflows.group_inputs import GroupInputError, GroupInputs, SubjectInputs
from dirconn.workflows.measures import Measure, check_measure, measure_values

__all__ = [
    "EXCLUSION_COLUMNS",
    "SUBJECT_COLUMNS",
    "VALUE_COLUMNS",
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

EXCLUDED_NODE = "excluded_node"
NO_EDGE = "no_edge"
HEMISPHERE_MISMATCH = "hemisphere_mismatch"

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
    edges = read_edges(ref.edges)
    frames = []
    for band in dict.fromkeys(edges["band"]):
        try:
            values = measure_values(measure, edges, band)
        except ValueError as exc:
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
        ``net()`` of an antisymmetric result), or an edge table is time-resolved, has a pair
        twice or lacks a reverse row (`measure_values`); if a sidecar has no ``NodeLabels``,
        ``NodeRegions`` or ``NodeHemispheres`` of another length, or an edge table names a node
        that is not in ``NodeLabels``.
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
        If ``table`` has rows but none of ``family.band``; with ``ipsilateral`` or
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
