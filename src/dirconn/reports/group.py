"""Assemble the offline group report ``group.html`` from the files of a group-level run.

:func:`build_group_report` reads what :func:`dirconn.workflows.group.run_group` wrote into
``<root>/group`` (the subject tables, the family tables, the matrix panels and
``provenance.json``) and renders one self-contained HTML page: inline CSS and SVG, no script and
no external resource except DOI links. It computes no statistic (ADR 0004): every number on the
page is read from a file, and the figures only draw those numbers.

The threshold of the stars and counts (``alpha``), the ``condition_order_randomised`` flag and the
order of the family and matrix blocks come from the copy of the configuration file that the run
stored in ``logs/group-run-*/group_config.toml``; the run whose ``provenance.json`` matches
``group/provenance.json`` byte for byte is the one that wrote ``group/``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from markupsafe import Markup

from dirconn.io.derivatives import _exact_float_parsing
from dirconn.reports.assemble import MAX_OPEN_ROWS, _css, _environment, _Page, _version, _write
from dirconn.reports.boilerplate import Boilerplate, reference_entries
from dirconn.workflows.group_config import (
    GroupConfig,
    group_config_hash,
    load_group_config,
    parse_test,
)

__all__ = ["REPORT_FILE", "GroupReportError", "build_group_report"]

#: Name of the page below the derivatives root.
REPORT_FILE = "group.html"

# The names `dirconn.workflows.group` writes. They are repeated here, not imported: importing
# that module would pull `dirconn.workflows.participant` and, through it, `dirconn.simulation`
# into `dirconn.reports`, which the import contracts forbid.
GROUP_DIR = "group"
PROVENANCE_FILE = "provenance.json"
CONFIG_COPY = "group_config.toml"

_LOGS_DIR = "logs"
_RUN_GLOB = "group-run-*"
_MISSING = "n/a"
#: Columns of the group tables that hold a label and must be read as text.
_TEXT_COLUMNS = frozenset(
    {
        "band",
        "condition",
        "correction",
        "excluded",
        "family",
        "family_id",
        "hypothesis",
        "measure",
        "method",
        "participant_id",
        "pairs",
        "plan",
        "reason",
        "session",
        "side",
        "source",
        "source_hemisphere",
        "source_region",
        "target",
        "target_hemisphere",
        "target_region",
        "test",
    }
)
#: Columns of ``desc-<family>_stats.tsv`` that the family table does not repeat.
_STATS_DROP = ("family_id", "family", "exploratory")

_WILCOXON = "Wilcoxon_1945"
_BH = "Benjamini_1995"
_KERBY = "Kerby_2014"

#: The known limits of the group level (spec E), in display order.
_LIMITATIONS = (
    "The group level reads the participant results only. It does not know in which order the "
    "recordings of the two conditions were made.",
    "A time-reversed measure weakens an asymmetry that comes from noise, but it does not remove "
    "it. Two signal types with different signal-to-noise ratios can still differ.",
    "A hypothesis with fewer than five subjects gets no p value. This rule follows the hand "
    "implementation of the reproduction; it is not a statistically optimal choice.",
    "The paired design supports two conditions and the 'first' equalisation rule only.",
)
#: Added when ``condition_order_randomised`` is false.
_ORDER_SENTENCE = (
    "The order of the two conditions was not randomised. A contrast between them also holds "
    "order, fatigue and time effects."
)
# The fixed reasons a subject can be left out of a test (plan R4), explained for the page. The
# words are repeated here: `dirconn.workflows.group_stats.REASON_WORDS` holds the same list, but
# importing that module would pull `dirconn.workflows.participant` and, through it,
# `dirconn.simulation` into `dirconn.reports`, which the import contracts forbid.
# `tests/reports/test_group_report.py::test_the_reason_codes_match_the_workflow` pins the two.
_REASON_CODES = (
    ("ok", "The result is there and matches the design record."),
    ("missing_result", "The participant level wrote no result for this condition and measure."),
    (
        "stale_result",
        "The result does not match its design record any more: the participant level was rerun "
        "for other subjects only.",
    ),
    ("design_skipped", "The participant level skipped every plan of the subject."),
    ("no_edge", "No node pair of the hypothesis has a value for this subject."),
    (
        "excluded_node",
        "Every node pair of the hypothesis touches a node of the exclude_nodes table.",
    ),
    (
        "hemisphere_mismatch",
        "The two conditions do not have the same available node pairs, so the paired difference "
        "would mix different pairs.",
    ),
)


class GroupReportError(ValueError):
    """The files of ``group/`` and the configuration of the run do not belong together."""


# --------------------------------------------------------------------------------------------
# reading


@dataclass(frozen=True)
class _Table:
    """A table of text cells, folded into a ``<details>`` element when it is long."""

    columns: list[str]
    rows: list[list[str]]
    n_rows: int
    collapsed: bool


@dataclass(frozen=True)
class _Figure:
    """One inline figure of the page; ``tested`` counts the hypotheses with a p value."""

    id: str
    title: str
    svg: Markup
    caption: str
    tested: int = 0


def _read_table(path: Path) -> pd.DataFrame:
    """Read one group table with the options of `dirconn.io.derivatives.read_edges`.

    Only ``n/a`` is missing, every label column is read as text, and the floats come back exactly
    as they were written.
    """
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
    dtype = {name: str for name in header if name in _TEXT_COLUMNS}
    return pd.read_csv(
        path,
        sep="\t",
        na_values=[_MISSING],
        keep_default_na=False,
        dtype=dtype,
        **_exact_float_parsing(),
    )


def _configuration(root: Path, record: bytes, expected: str) -> tuple[GroupConfig, str, bool]:
    """Return the configuration of the run that wrote ``group/``, its run and whether it matched.

    The run is the one whose copy of ``provenance.json`` is byte-identical to
    ``group/provenance.json``. Without such a copy, the newest run directory whose configuration
    has the hash that ``group/provenance.json`` records is used (Rulings 21 and 26): a
    configuration of another run would put a wrong ``alpha``, wrong stars and wrong limits on the
    page.

    Parameters
    ----------
    root : pathlib.Path
        Dataset root.
    record : bytes
        The bytes of ``group/provenance.json``.
    expected : str
        Its ``GroupConfigHash``.

    Returns
    -------
    GroupConfig
        The configuration of the run.
    str
        Name of the run directory the configuration was read from.
    bool
        Whether that run's ``provenance.json`` copy matched ``group/provenance.json``.

    Raises
    ------
    GroupReportError
        If no run directory below ``logs/`` holds a configuration copy, or no copy has the
        recorded hash (Ruling 26: one error for "the configuration of this ``group/`` cannot be
        found or does not match").
    """
    written = Path(GROUP_DIR) / PROVENANCE_FILE
    runs = sorted((root / _LOGS_DIR).glob(_RUN_GLOB), reverse=True)
    with_config = [run for run in runs if (run / CONFIG_COPY).is_file()]
    for run in with_config:
        copy = run / PROVENANCE_FILE
        if copy.is_file() and copy.read_bytes() == record:
            cfg, _ = load_group_config(run / CONFIG_COPY)
            return cfg, run.name, True
    if not with_config:
        raise GroupReportError(
            f"no {_LOGS_DIR}/{_RUN_GLOB}/{CONFIG_COPY} below {root}; the report needs the "
            f"configuration of the run that wrote {GROUP_DIR}/, which decides alpha, the stars, "
            "the order of the blocks and one sentence of the limitations. Keep the run directory "
            f"of that run, or run the group level again. {written} records the configuration "
            f"hash {expected}."
        )
    # No copy of the record is left, so every run is a candidate: take the newest configuration
    # that has the recorded hash (Ruling 26). A copy that cannot be read is named in the refusal.
    seen: list[str] = []
    for run in with_config:
        try:
            cfg, _ = load_group_config(run / CONFIG_COPY)
        except (OSError, ValueError) as error:
            seen.append(f"{run.name}: unreadable ({type(error).__name__})")
            continue
        found = group_config_hash(cfg)
        if found == expected:
            return cfg, run.name, False
        seen.append(f"{run.name}: {found}")
    raise GroupReportError(
        f"no run directory below {root / _LOGS_DIR} holds a copy of {written} as written, and no "
        f"{CONFIG_COPY} there has the hash {written} records ({expected}); found "
        + ", ".join(seen)
        + ". The report would show another run's alpha, stars and limits. Keep the run directory "
        f"of the run that wrote {GROUP_DIR}/, or run the group level again."
    )


# --------------------------------------------------------------------------------------------
# cells and tables


def _cell(value: Any) -> str:
    """Format one table cell; a missing value becomes ``n/a``."""
    if isinstance(value, str):
        return value if value else _MISSING
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None or pd.isna(value):
        return _MISSING
    if isinstance(value, float):
        return format(value, ".4g") if math.isfinite(value) else _MISSING
    return str(value)


def _table(frame: pd.DataFrame, columns: Sequence[str]) -> _Table:
    """Return the text table of ``columns`` of ``frame`` (columns that are absent are skipped)."""
    names = [name for name in columns if name in frame.columns]
    rows = [
        [_cell(value) for value in row] for row in frame[names].itertuples(index=False, name=None)
    ]
    return _Table(names, rows, len(rows), len(rows) > MAX_OPEN_ROWS)


def _counted(frame: pd.DataFrame, alpha: float) -> tuple[int, int]:
    """How many rows of ``frame`` have an adjusted p value, and how many are below ``alpha``."""
    if "p_adj" not in frame.columns:
        return 0, 0
    p_adj = pd.to_numeric(frame["p_adj"], errors="coerce")
    return int((p_adj < alpha).sum()), int(p_adj.notna().sum())


# --------------------------------------------------------------------------------------------
# sections


def _subject_labels(provenance: Mapping[str, Any]) -> list[str]:
    """Every subject of the run, sorted; a subject whose plans were skipped is included."""
    labels = {str(entry["Participant"]) for entry in provenance["DesignRecords"]}
    labels |= {str(entry["Participant"]) for entry in provenance["Inputs"]}
    labels |= {str(key) for key in provenance["Excluded"]["Subjects"]}
    return sorted(labels)


def _descs(provenance: Mapping[str, Any]) -> list[str]:
    """Return the descs the run needed, sorted."""
    descs = {str(entry["Desc"]) for entry in provenance["Inputs"]}
    descs |= {str(entry["Desc"]) for entry in provenance["Excluded"]["Results"]}
    return sorted(descs)


def _completeness(provenance: Mapping[str, Any], conditions: Sequence[str]) -> _Table:
    """Return the completeness matrix: one row per subject, one column per condition and desc.

    A cell is ``ok``, ``missing_result``, ``stale_result`` or ``design_skipped``.
    """
    skipped = {str(key) for key in provenance["Excluded"]["Subjects"]}
    state: dict[tuple[str, str, str], str] = {}
    for entry in provenance["Inputs"]:
        state[(str(entry["Participant"]), str(entry["Condition"]), str(entry["Desc"]))] = "ok"
    for entry in provenance["Excluded"]["Results"]:
        key = (str(entry["Participant"]), str(entry["Condition"]), str(entry["Desc"]))
        state[key] = str(entry["Reason"])
    descs = _descs(provenance)
    keys = [(condition, desc) for condition in conditions for desc in descs]
    columns = ["subject", *(f"{condition} / {desc}" for condition, desc in keys)]
    rows: list[list[str]] = []
    for subject in _subject_labels(provenance):
        cells = [subject]
        for condition, desc in keys:
            if subject in skipped:
                cells.append("design_skipped")
            else:
                cells.append(state.get((subject, condition, desc), "missing_result"))
        rows.append(cells)
    return _Table(columns, rows, len(rows), len(rows) > MAX_OPEN_ROWS)


def _counts(provenance: Mapping[str, Any], conditions: Sequence[str]) -> list[dict[str, Any]]:
    """Per condition, the number of subjects with a usable result for every needed desc."""
    descs = _descs(provenance)
    usable: dict[str, set[str]] = {condition: set() for condition in conditions}
    found: dict[tuple[str, str], set[str]] = {}
    for entry in provenance["Inputs"]:
        key = (str(entry["Participant"]), str(entry["Condition"]))
        found.setdefault(key, set()).add(str(entry["Desc"]))
    for (subject, condition), have in found.items():
        if condition in usable and set(descs) <= have:
            usable[condition].add(subject)
    return [{"condition": c, "n": len(usable[c])} for c in conditions]


def _excluded(provenance: Mapping[str, Any]) -> list[dict[str, str]]:
    """One row per subject that was left out of at least one test, with its reasons."""
    reasons: dict[str, set[str]] = {}
    for subject, reason in provenance["Excluded"]["Subjects"].items():
        reasons.setdefault(str(subject), set()).add(str(reason))
    for subject, texts in provenance["Excluded"]["Tests"].items():
        reasons.setdefault(str(subject), set()).update(str(text) for text in texts)
    return [
        {"participant": subject, "reasons": ", ".join(sorted(reasons[subject]))}
        for subject in sorted(reasons)
    ]


def _node_exclusions(provenance: Mapping[str, Any]) -> _Table | None:
    """Return the ``exclude_nodes`` rows the run used; ``None`` when there are none."""
    rows = [
        [str(entry["Participant"]), str(entry["Node"]), str(entry["Reason"])]
        for entry in provenance["Excluded"]["Nodes"]
    ]
    if not rows:
        return None
    columns = ["subject", "node", "reason"]
    return _Table(columns, rows, len(rows), len(rows) > MAX_OPEN_ROWS)


def _families(
    group_dir: Path, cfg: GroupConfig, alpha: float, missing: list[str]
) -> list[dict[str, Any]]:
    """One entry per family block, in configuration order; a missing table is reported."""
    out: list[dict[str, Any]] = []
    for family in cfg.family:
        path = group_dir / f"desc-{family.name}_stats.tsv"
        if not path.is_file():
            missing.append(path.name)
            continue
        frame = _read_table(path)
        columns = [name for name in frame.columns if name not in _STATS_DROP]
        marked, tested = _counted(frame, alpha)
        out.append(
            {
                "id": f"family-{family.name}",
                "name": family.name,
                "exploratory": family.exploratory,
                "tested": tested,
                "table": _table(frame, columns),
                "caption": (
                    f"Band {family.band}, {family.hemispheres} node pairs, correction "
                    f"{family.correction}. {len(frame)} row(s), {tested} with a p value, "
                    f"{marked} with an adjusted p value below {alpha:g}."
                ),
            }
        )
    return out


def _paired_plots(
    group_dir: Path, cfg: GroupConfig, page: _Page, missing: list[str]
) -> list[_Figure]:
    """One paired plot per family, measure and hypothesis, in configuration order."""
    from dirconn.reports.figures import paired_points, paired_svg

    figures: list[_Figure] = []
    for family in cfg.family:
        path = group_dir / f"desc-{family.name}_values.tsv"
        if not path.is_file():
            missing.append(path.name)
            continue
        values = _read_table(path)
        for measure in family.measures:
            rows = values.loc[values["measure"].astype(str) == measure]
            for hypothesis in dict.fromkeys(str(key) for key in rows["hypothesis"]):
                svg = page.svg(paired_svg(rows, hypothesis, cfg.conditions))
                if svg is None:
                    continue
                points = [
                    value
                    for _, low, high in paired_points(rows, hypothesis, cfg.conditions)
                    for value in (low, high)
                ]
                # M13: the y limits come from the drawn values, so zero can be off the figure.
                zero = (
                    "The line at zero is inside the drawn range."
                    if points and min(points) <= 0.0 <= max(points)
                    else "Every drawn value is on one side of zero, so the line at zero is "
                    "outside the figure; read the tick labels."
                )
                figures.append(
                    _Figure(
                        id=f"paired-{family.name}-{len(figures)}",
                        title=f"{family.name}: {measure}, {hypothesis}",
                        svg=svg,
                        caption=(
                            f"Pooled value of each subject in {cfg.conditions[0]} and "
                            f"{cfg.conditions[1]}, band {family.band}, {family.hemispheres} "
                            "node pairs. A subject without a value in both conditions is not "
                            f"drawn. {zero}"
                        ),
                    )
                )
    return figures


def _nodes(panel: pd.DataFrame) -> list[str]:
    """Node names of a matrix panel in panel order, taken from the ``i`` column."""
    names: dict[int, str] = {}
    for index, source in zip(panel["i"], panel["source"], strict=False):
        names.setdefault(int(index), str(source))
    return [names[index] for index in sorted(names)]


def _matrix_panels(
    group_dir: Path, cfg: GroupConfig, alpha: float, page: _Page, missing: list[str]
) -> list[_Figure]:
    """One median matrix per matrix block and test, in configuration order."""
    from dirconn.reports.figures import median_matrix_svg

    figures: list[_Figure] = []
    for matrix in cfg.matrix:
        for text in matrix.tests:
            spec = parse_test(text, cfg.conditions)
            path = group_dir / f"desc-{matrix.name}_{spec.label}_matrix.tsv"
            if not path.is_file():
                missing.append(path.name)
                continue
            panel = _read_table(path)
            title = f"{matrix.name}, {text}"
            svg = page.svg(median_matrix_svg(panel, _nodes(panel), alpha, title))
            if svg is None:
                continue
            marked, tested = _counted(panel.loc[panel["i"] < panel["j"]], alpha)
            figures.append(
                _Figure(
                    id=f"matrix-{matrix.name}-{spec.label}",
                    title=title,
                    svg=svg,
                    caption=(
                        f"Median over subjects of {matrix.measure}, band {matrix.band}, "
                        f"correction {matrix.correction}"
                        f"{' (exploratory)' if matrix.exploratory else ''}. {tested} node pair(s) "
                        f"have a p value; a star marks an adjusted p value below {alpha:g}, "
                        f"which {marked} of them have."
                    ),
                    tested=tested,
                )
            )
    return figures


class _Cites:
    """Reference keys numbered in order of first citation."""

    def __init__(self) -> None:
        self.keys: list[str] = []

    def cite(self, key: str) -> str:
        if key not in self.keys:
            self.keys.append(key)
        return f"[{self.keys.index(key) + 1}]"


def _methods(cfg: GroupConfig, alpha: float) -> dict[str, Any]:
    """Return the methods text of the group level and its references."""
    cites = _Cites()
    corrections = sorted(
        {block.correction for block in cfg.family} | {block.correction for block in cfg.matrix}
    )
    wilcoxon = cites.cite(_WILCOXON)
    kerby = cites.cite(_KERBY)
    names = {"holm": "Holm", "bonferroni": "Bonferroni", "none": "none"}
    # Benjamini-Hochberg is cited only when a block uses it. A correction this module does not
    # know yet is named as the configuration writes it.
    used = ", ".join(
        f"Benjamini-Hochberg {cites.cite(_BH)}"
        if correction == "fdr_bh"
        else names.get(correction, correction)
        for correction in corrections
    )
    paragraphs = [
        "The group level tested one value per subject and hypothesis with the Wilcoxon "
        f"signed-rank test {wilcoxon}. Every parameter is fixed: the test is two-sided, zero "
        "differences are removed before ranking, and no continuity correction is applied. The "
        "test is exact when no difference is zero, no two absolute differences are tied and at "
        "most 50 values remain; otherwise it is asymptotic. A hypothesis with fewer than five "
        "finite values gets no p value and enters no correction family.",
        "A value of one subject, condition and hypothesis is the arithmetic mean over the "
        "available node pairs of one hemisphere side. A paired test needs the same available "
        "node pairs in both conditions; the difference is taken after the mean. A subject "
        "without such a value is left out of that test, with a reason.",
        "The tables report the rank-biserial correlation as the effect size "
        f"{kerby}. Zero differences enter neither the ranks nor its denominator.",
        "p values are adjusted inside one correction family. A family block corrects over "
        "(block, side, measure, test); a matrix panel corrects over the node pairs i < j of one "
        f"test. This run used: {used}.",
        f"The stars and the counts of this page use alpha = {alpha:g}. The threshold changes no "
        "value of the tables in group/.",
    ]
    bp = Boilerplate(paragraphs=tuple(paragraphs), references=tuple(cites.keys), version="")
    return {"paragraphs": paragraphs, "references": reference_entries(bp)}


def _limitations(cfg: GroupConfig) -> list[str]:
    """Return the known limits of the group level; the order sentence is added when it applies."""
    limits = list(_LIMITATIONS)
    if not cfg.condition_order_randomised:
        limits.append(_ORDER_SENTENCE)
    return limits


# --------------------------------------------------------------------------------------------
# page


def _render(
    root: Path, provenance: Mapping[str, Any], cfg: GroupConfig, source: tuple[str, bool]
) -> str:
    group_dir = root / GROUP_DIR
    alpha = cfg.alpha
    page = _Page()
    missing: list[str] = []
    plots = _paired_plots(group_dir, cfg, page, missing)
    matrices = _matrix_panels(group_dir, cfg, alpha, page, missing)
    families = _families(group_dir, cfg, alpha, missing)
    tested = sum(int(entry["tested"]) for entry in families) + sum(f.tested for f in matrices)
    run, matched = source
    return (
        _environment()
        .get_template(REPORT_FILE)
        .render(
            css=_css(),
            conditions=list(cfg.conditions),
            n_subjects=len(_subject_labels(provenance)),
            counts=_counts(provenance, cfg.conditions),
            excluded=_excluded(provenance),
            excluded_nodes=_node_exclusions(provenance),
            reason_codes=[{"code": code, "text": text} for code, text in _REASON_CODES],
            completeness=_completeness(provenance, cfg.conditions),
            families=families,
            missing=sorted(set(missing)),
            no_tests=tested == 0,
            plots=plots,
            matrices=matrices,
            methods=_methods(cfg, alpha),
            limitations=_limitations(cfg),
            configuration=f"{_LOGS_DIR}/{run}/{CONFIG_COPY}",
            configuration_matched=matched,
            version=_version(),
            generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    )


def build_group_report(root: Path) -> Path:
    """Write ``root/group.html`` from the files of the last group-level run.

    The page is read-only on the data: the tables of ``root/group`` and its ``provenance.json``
    are read, never recomputed. It has seven sections: summary, completeness matrix, family
    tables, paired plots, median matrices, methods and limitations.

    Parameters
    ----------
    root : pathlib.Path
        Dataset root (``<out_dir>/dirconn``); it must hold ``group/provenance.json`` and the run
        directory ``logs/group-run-*`` of the run that wrote ``group/``.

    Returns
    -------
    pathlib.Path
        ``root/group.html``, replaced atomically.

    Raises
    ------
    FileNotFoundError
        If ``group/provenance.json`` is missing.
    GroupReportError
        If the configuration of the run that wrote ``group/`` cannot be found: no run directory
        below ``logs/`` holds a configuration copy, or every copy belongs to another
        configuration (Rulings 21 and 26).
    ValueError
        If the configuration copy is not a valid ``[group]`` section
        (`dirconn.workflows.group_config.GroupConfigError`), or a group table cannot be read.
    """
    root = Path(root)
    record = (root / GROUP_DIR / PROVENANCE_FILE).read_bytes()
    provenance = json.loads(record.decode("utf-8"))
    cfg, run, matched = _configuration(root, record, str(provenance.get("GroupConfigHash") or ""))
    text = _render(root, provenance, cfg, (run, matched))
    target = root / REPORT_FILE
    _write(target, text)
    return target
