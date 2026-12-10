"""Type I calibration of :func:`dirconn.graph.graph_test` (stage G2, rule T10 of ADR 0008).

The observed graphs are drawn so that every thresholded graph is a draw from the null model:

- ``"iid"`` (primary, decides the result): a complete graph with independent U(0, 1) weights.
  At every density the thresholded graph is a uniform random graph with that number of edges,
  so given its degrees it is a uniform draw from the degree null model.
- ``"hetero"`` (supplementary, reported only): ``W_ij = a_i * a_j * e_ij`` with ``a_i`` from a
  Pareto distribution (shape 2) and ``e_ij`` from U(0, 1). The degrees are heterogeneous. The
  thresholded graph has structure that the degree null model removes, so the null hypothesis
  does not hold (see ``docs/graph_validation.md``).

Each observed graph is one unit of work (:func:`run_one`). :func:`summarize` counts the
rejections, computes the Clopper–Pearson intervals at the family-wise level of rule T10 and
judges each cell; :func:`render_report` writes ``docs/graph_validation.md``. The runner is
``tools/run_graph_calibration.py``.
"""

from __future__ import annotations

import json
import math
import platform
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from dirconn.graph import Graph, density_grid, graph_test

CALIBRATION_SEED = 20261209
"""Root seed of the calibration: every observed graph and its test seed derive from it."""

DESIGNS: tuple[str, ...] = ("iid", "hetero")
"""Observed-graph designs."""

PRIMARY_DESIGN = "iid"
"""The design that decides whether the calibration passes."""

UNDIRECTED_METRICS: tuple[str, ...] = (
    "clustering",
    "global_efficiency",
    "path_length",
    "assortativity",
    "modularity",
)
"""Metrics of an undirected study."""

DIRECTED_METRICS: tuple[str, ...] = UNDIRECTED_METRICS[:-1]
"""Metrics of a directed study (modularity does not support directed graphs)."""

ALPHAS: tuple[float, ...] = (0.05, 0.01)
"""Significance levels at which every cell is judged."""

FAMILY_CONFIDENCE = 0.95
"""Family-wise confidence of the Clopper–Pearson intervals (Bonferroni over the cells)."""

MARGIN = 1.5
"""A cell passes if ``L <= alpha`` or ``U <= MARGIN * alpha``."""

MIN_N = 100
"""A cell with fewer valid observed graphs is ``"insufficient"`` and is not judged."""

WARNING_KINDS: dict[str, str] = {
    "ties": "tied edges",
    "degenerate": "no main replicate has a successful edge swap",
    "not_converged": "poor mixing",
    "unmixed": "are unmixed",
    "few_valid": "n_valid / n_null",
    "resolution": "Increase n_null",
}
"""Kinds of :func:`graph_test` warnings and a text that identifies each."""


@dataclass(frozen=True)
class Study:
    """One arm of the calibration: a design, a graph type and its sizes."""

    design: str
    directed: bool
    n_nodes: int
    n_graphs: int
    n_null: int

    @property
    def label(self) -> str:
        """Short name, for example ``"iid-undirected"``."""
        return f"{self.design}-{'directed' if self.directed else 'undirected'}"

    @property
    def metrics(self) -> tuple[str, ...]:
        """The tested metrics."""
        return DIRECTED_METRICS if self.directed else UNDIRECTED_METRICS


FULL: tuple[Study, ...] = (
    Study("iid", False, 30, 500, 999),
    Study("iid", True, 30, 500, 999),
    Study("hetero", False, 30, 500, 999),
)
"""The full calibration (Q13, Q14 of the G2 plan)."""

SMOKE = Study("iid", False, 20, 50, 199)
"""The smoke version that CI runs (marker ``slow``)."""


# ---------------------------------------------------------------------- observed graphs


def _seeds(study: Study, index: int) -> tuple[np.random.Generator, int]:
    """Return the weight generator and the test seed of observed graph ``index``."""
    key = (DESIGNS.index(study.design), int(study.directed), study.n_nodes, index)
    sequence = np.random.SeedSequence(CALIBRATION_SEED, spawn_key=key)
    weights_seq, test_seq = sequence.spawn(2)
    return np.random.default_rng(weights_seq), int(test_seq.generate_state(1)[0])


def observed_graph(design: str, directed: bool, n_nodes: int, rng: np.random.Generator) -> Graph:
    """Return one observed graph of a design.

    Parameters
    ----------
    design : {"iid", "hetero"}
        The design (see the module docstring). No default.
    directed : bool
        Directed graph or not. No default. ``"hetero"`` is undirected only.
    n_nodes : int
        Number of nodes. No default.
    rng : numpy.random.Generator
        The generator of the weights. No default.

    Returns
    -------
    Graph
        A complete weighted graph with continuous weights (no ties).

    Raises
    ------
    ValueError
        If ``design`` is not known, or ``"hetero"`` is asked for a directed graph.
    """
    if design == "iid":
        w = rng.random((n_nodes, n_nodes))
    elif design == "hetero":
        if directed:
            raise ValueError("The 'hetero' design is undirected only.")
        a = rng.pareto(2.0, n_nodes) + 1.0
        w = np.outer(a, a) * rng.random((n_nodes, n_nodes))
    else:
        raise ValueError(f"design must be one of {DESIGNS}, got {design!r}.")
    np.fill_diagonal(w, 0.0)
    if not directed:
        w = np.triu(w, 1)
        w = w + w.T
    names = [f"n{i:02d}" for i in range(n_nodes)]
    return Graph.from_array(w, names, directed=directed, kind="structural")


# ---------------------------------------------------------------------- one unit


def units(studies: Iterable[Study]) -> list[tuple[Study, int]]:
    """Return every (study, index) unit of work, in order."""
    return [(study, index) for study in studies for index in range(study.n_graphs)]


def run_one(unit: tuple[Study, int]) -> dict[str, Any]:
    """Run :func:`graph_test` on one observed graph and return a compact record.

    The record has the study label, the index, the test seed, the time in seconds, the rows of
    the table in their order (``metric``, ``density`` (None for the AUC row), ``role``, ``p``,
    ``p_adj``, ``n_valid``, ``status``), the kinds of warnings issued, and the mixing table
    (status, D1, D2, excess overlap and unmixed fraction for each density).
    """
    study, index = unit
    rng, seed = _seeds(study, index)
    graph = observed_graph(study.design, study.directed, study.n_nodes, rng)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = graph_test(graph, list(study.metrics), n_null=study.n_null, seed=seed)
    seconds = time.perf_counter() - started
    messages = [str(w.message) for w in caught]
    kinds = sorted(k for k, text in WARNING_KINDS.items() if any(text in m for m in messages))
    table = result.table
    mixing = result.mixing
    return {
        "study": study.label,
        "n_nodes": study.n_nodes,
        "n_null": study.n_null,
        "index": index,
        "seed": seed,
        "seconds": round(seconds, 3),
        "metric": table["metric"].tolist(),
        "density": [None if math.isnan(d) else float(d) for d in table["density"]],
        "role": table["role"].tolist(),
        "p": [_number(v) for v in table["p"]],
        "p_adj": [_number(v) for v in table["p_adj"]],
        "n_valid": [int(v) for v in table["n_valid"]],
        "status": table["status"].tolist(),
        "warnings": kinds,
        "mixing_status": mixing["mixing_status"].tolist(),
        "d1_user": [_number(v) for v in mixing["d1_user"]],
        "d1_ref": [_number(v) for v in mixing["d1_ref"]],
        "d2_ref": [_number(v) for v in mixing["d2_ref"]],
        "excess_overlap": [_number(v) for v in mixing["excess_overlap"]],
        "unmixed_fraction": [_number(v) for v in mixing["unmixed_fraction"]],
    }


def _number(value: float) -> float | None:
    value = float(value)
    return None if math.isnan(value) else round(value, 9)


# ---------------------------------------------------------------------- criterion (rule T10)


def clopper_pearson(x: int, n: int, confidence: float) -> tuple[float, float]:
    """Return the exact Clopper–Pearson interval of ``x`` successes in ``n`` trials."""
    from scipy.stats import beta

    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if x == 0 else float(beta.ppf(tail, x, n - x + 1))
    upper = 1.0 if x == n else float(beta.ppf(1.0 - tail, x + 1, n - x))
    return lower, upper


def judge(x: int, n: int, alpha: float, n_cells: int) -> dict[str, Any]:
    """Judge one cell with rule T10.

    Parameters
    ----------
    x, n : int
        Rejections and valid observed graphs of the cell.
    alpha : float
        The significance level of the cell.
    n_cells : int
        ``K``: the number of cells of the family times the number of alpha values.

    Returns
    -------
    dict
        ``x``, ``n``, ``rate``, ``lower``, ``upper``, ``confidence`` and ``verdict``
        (``"pass"``, ``"fail"`` or ``"insufficient"`` if ``n < MIN_N``). A cell passes if and
        only if ``lower <= alpha`` or ``upper <= MARGIN * alpha``.
    """
    confidence = 1.0 - (1.0 - FAMILY_CONFIDENCE) / n_cells
    if n < MIN_N:
        lower = upper = math.nan
        verdict = "insufficient"
    else:
        lower, upper = clopper_pearson(x, n, confidence)
        verdict = "pass" if lower <= alpha or upper <= MARGIN * alpha else "fail"
    return {
        "x": int(x),
        "n": int(n),
        "rate": x / n if n else math.nan,
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "verdict": verdict,
    }


def summarize(records: Sequence[Mapping[str, Any]], study: Study) -> dict[str, Any]:
    """Count the rejections of one study and judge every cell with rule T10.

    Returns
    -------
    dict
        ``study`` (its fields), ``n_records``, ``cells`` (one dict per cell and alpha: ``family``
        (``"primary"``: the single-density tests; the descriptive AUC rows have no test),
        ``kind`` (``"test"`` or ``"family-wise"``), ``metric``, ``density``, ``alpha``, ``k`` and
        the fields of :func:`judge`), ``p_histogram`` (for each metric, counts of its primary
        p-values over all densities in 20 bins of width 0.05),
        ``warnings`` (fraction of graphs with each kind), ``mixing`` (per density: fraction
        ``"not_converged"`` and ``"degenerate"``, mean D1 at ``L_user`` and ``L_ref``, mean D2,
        mean excess overlap, mean unmixed fraction), ``invalid`` (fraction of graphs with an
        invalid observed value, per row) and ``seconds`` (mean and total).
    """
    mine = [
        r
        for r in records
        if r["study"] == study.label
        and r["n_nodes"] == study.n_nodes
        and r["n_null"] == study.n_null
    ]
    if not mine:
        raise ValueError(f"No records of study {study.label}.")
    rows = list(zip(mine[0]["metric"], mine[0]["density"], mine[0]["role"], strict=True))
    n_rows = len(rows)
    p = np.array([[np.nan if v is None else v for v in r["p"]] for r in mine], dtype=float)
    p_adj = np.array([[np.nan if v is None else v for v in r["p_adj"]] for r in mine], dtype=float)
    status = np.array([r["status"] for r in mine], dtype=object)
    cells: list[dict[str, Any]] = []
    for family in ("primary",):
        members = [i for i in range(n_rows) if rows[i][2] == family]
        k = (len(members) + 1) * len(ALPHAS)
        for alpha in ALPHAS:
            for i in members:
                valid = ~np.isnan(p[:, i])
                x = int(np.count_nonzero(p[valid, i] <= alpha))
                cells.append(
                    {
                        "family": family,
                        "kind": "test",
                        "metric": rows[i][0],
                        "density": rows[i][1],
                        "alpha": alpha,
                        "k": k,
                        **judge(x, int(valid.sum()), alpha, k),
                    }
                )
            any_rejection = np.any(np.nan_to_num(p_adj[:, members], nan=2.0) <= alpha, axis=1)
            cells.append(
                {
                    "family": family,
                    "kind": "family-wise",
                    "metric": None,
                    "density": None,
                    "alpha": alpha,
                    "k": k,
                    **judge(int(any_rejection.sum()), len(mine), alpha, k),
                }
            )
    histogram = {}
    for metric in dict.fromkeys(rows[i][0] for i in range(n_rows)):
        columns = [i for i in range(n_rows) if rows[i][0] == metric and rows[i][2] == "primary"]
        values = p[:, columns].ravel()
        counts = np.histogram(values[~np.isnan(values)], bins=20, range=(0.0, 1.0))[0]
        histogram[metric] = counts.tolist()
    densities = [d for d in mine[0]["density"] if d is not None]
    densities = sorted(set(densities))
    mixing = []
    for j, d in enumerate(densities):
        statuses = [r["mixing_status"][j] for r in mine]
        mixing.append(
            {
                "density": d,
                "not_converged": statuses.count("not_converged") / len(mine),
                "degenerate": statuses.count("degenerate") / len(mine),
                "d1_user": _mean(r["d1_user"][j] for r in mine),
                "d1_ref": _mean(r["d1_ref"][j] for r in mine),
                "d2_ref": _mean(r["d2_ref"][j] for r in mine),
                "excess_overlap": _mean(r["excess_overlap"][j] for r in mine),
                "unmixed_fraction": _mean(r["unmixed_fraction"][j] for r in mine),
            }
        )
    invalid = [
        {
            "metric": rows[i][0],
            "density": rows[i][1],
            "fraction": float(np.mean([s != "ok" for s in status[:, i]])),
        }
        for i in range(n_rows)
    ]
    seconds = [float(r["seconds"]) for r in mine]
    return {
        "study": asdict(study),
        "label": study.label,
        "metrics": list(study.metrics),
        "densities": densities,
        "n_records": len(mine),
        "cells": cells,
        "p_histogram": histogram,
        "warnings": {k: sum(k in r["warnings"] for r in mine) / len(mine) for k in WARNING_KINDS},
        "mixing": mixing,
        "invalid": invalid,
        "seconds": {"mean": float(np.mean(seconds)), "total": float(np.sum(seconds))},
    }


def passes(summaries: Iterable[Mapping[str, Any]]) -> bool:
    """Return True if every judged cell of the primary design passes (rule T10)."""
    judged = [
        cell
        for s in summaries
        if s["study"]["design"] == PRIMARY_DESIGN
        for cell in s["cells"]
        if cell["verdict"] != "insufficient"
    ]
    return all(cell["verdict"] == "pass" for cell in judged)


def _mean(values: Iterable[float | None]) -> float | None:
    finite = [v for v in values if v is not None]
    return float(np.mean(finite)) if finite else None


# ---------------------------------------------------------------------- files


def environment() -> dict[str, str]:
    """Return the Python, platform and package versions of the run."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "scipy", "networkx", "dirconn"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[package] = "not installed"
    return info


def save_results(
    summaries: Sequence[Mapping[str, Any]], meta: Mapping[str, Any], path: Path
) -> None:
    """Write the summaries and the run metadata as JSON."""
    payload = {
        "kind": "graph_calibration",
        "meta": _clean(dict(meta)),
        "summaries": [clean(s) for s in summaries],
    }
    text = json.dumps(payload, indent=1, allow_nan=False, default=_json_default)
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def load_results(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the summaries and the metadata that :func:`save_results` wrote."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("kind") != "graph_calibration":
        raise ValueError(f"{path} is not a graph calibration result.")
    return payload["summaries"], payload["meta"]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if math.isnan(value) else float(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _clean(value: Any) -> Any:
    """Replace NaN with None (JSON has no NaN)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def clean(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Return a summary with NaN replaced by None, ready for :func:`save_results`."""
    return dict(_clean(dict(summary)))


# ---------------------------------------------------------------------- report


def render_report(
    summaries: Sequence[Mapping[str, Any]], meta: Mapping[str, Any], *, findings: str = ""
) -> str:
    """Return the Markdown report ``docs/graph_validation.md``. Deterministic."""
    out: list[str] = []
    verdict = "passes" if passes(summaries) else "FAILS"
    out += [
        "# Graph test validation: Type I calibration",
        "",
        "Type I error of `dirconn.graph.graph_test` with the `degree` null model, on observed "
        "graphs that are drawn under the null hypothesis. Generated by "
        "`tools/run_graph_calibration.py` from `docs/graph_calibration_results.json`; do not "
        "edit the tables by hand. The rules are T1 to T10 of "
        "[ADR 0008](decisions/0008-graph-analysis.md).",
        "",
        f"**Result: the calibration {verdict}** (rule T10: every judged cell of the "
        f"`{PRIMARY_DESIGN}` design passes).",
        "",
    ]
    if findings.strip():
        out += ["## What was observed", "", findings.strip(), ""]
    out += [
        "## Set-up",
        "",
        "- Designs: `iid` (complete graph, independent U(0, 1) weights; decides the result) and "
        "`hetero` (`W_ij = a_i a_j e_ij`, `a_i` Pareto with shape 2, `e_ij` U(0, 1); reported "
        "only; the thresholded graphs have structure that the degree null model removes).",
        f"- Densities: {', '.join(f'{d:g}' for d in density_grid())}; `binarize=True`; "
        "`n_swaps_per_edge=10`; correction `fdr_bh`.",
        f"- Criterion (T10): a cell passes if and only if `L <= alpha` or "
        f"`U <= {MARGIN:g} alpha`, where `[L, U]` is the exact Clopper–Pearson interval at the "
        f"confidence `1 - {1 - FAMILY_CONFIDENCE:g} / K` (`K` = cells of the family times "
        f"{len(ALPHAS)}). Cells with fewer than {MIN_N} valid observed graphs are "
        "`insufficient` and are not judged. A family-wise cell counts the graphs with at least "
        "one corrected rejection in the family (under the global null this is the false "
        "discovery rate).",
        "- Tests: one primary test for each metric and density, corrected as one family. The AUC "
        "rows are descriptive (no p-value), so they are not judged.",
        "",
        "| Study | Nodes | Graphs (M) | Replicates (R) | Mean time per graph |",
        "|---|---|---|---|---|",
    ]
    for s in summaries:
        st = s["study"]
        out.append(
            f"| {s['label']} | {st['n_nodes']} | {s['n_records']} | {st['n_null']} | "
            f"{s['seconds']['mean']:.1f} s |"
        )
    out.append("")
    out += _run_lines(meta)
    for s in summaries:
        out += _study_lines(s)
    return "\n".join(out).rstrip() + "\n"


def _run_lines(meta: Mapping[str, Any]) -> list[str]:
    lines = []
    gate = meta.get("gate")
    if gate:
        lines.append(
            f"- Run: {gate['jobs']} worker processes; the gate measured one graph alone and a "
            f"parallel efficiency of {gate['efficiency']:.2f}, and estimated "
            f"{gate['estimate_s'] / 3600:.2f} h."
        )
    if meta.get("actual_wall_s"):
        lines.append(f"- Measured wall-clock time: {meta['actual_wall_s'] / 3600:.2f} h.")
    env = meta.get("environment")
    if env:
        lines.append("- Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()) + ".")
    return [*lines, ""] if lines else []


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def _where(cell: Mapping[str, Any]) -> str:
    if cell["kind"] == "family-wise":
        return "family-wise"
    if cell["density"] is None:
        return f"{cell['metric']} (AUC)"
    return f"{cell['metric']} at {cell['density']:g}"


def _study_lines(s: Mapping[str, Any]) -> list[str]:
    out = [f"## {s['label']}", ""]
    for family in ("primary",):
        cells = [c for c in s["cells"] if c["family"] == family]
        k = cells[0]["k"]
        title = "Primary tests (one density)"
        out += [
            f"### {title}",
            "",
            f"`K = {k}`, interval confidence {cells[0]['confidence']:.5f}.",
            "",
            "| Test | alpha | Rejected / valid | Rate | L | U | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in cells:
            out.append(
                f"| {_where(c)} | {c['alpha']:g} | {c['x']} / {c['n']} | {_fmt(c['rate'])} | "
                f"{_fmt(c['lower'])} | {_fmt(c['upper'])} | {c['verdict']} |"
            )
        out.append("")
    out += [
        "### Primary p-values",
        "",
        "Counts of the p-values of each metric over all densities, in 20 bins of width 0.05 "
        "(from 0 to 1). Under the null hypothesis the counts are about equal; with ties counted "
        "on both sides the last bins hold more.",
        "",
        "| Metric | Counts |",
        "|---|---|",
    ]
    for metric, counts in s["p_histogram"].items():
        out.append(f"| {metric} | {' '.join(str(c) for c in counts)} |")
    out += [
        "",
        "### Mixing diagnostics and warnings",
        "",
        "Fraction of graphs with each kind of warning: "
        + ", ".join(f"{k} {v:.2f}" for k, v in s["warnings"].items())
        + ".",
        "",
        "| Density | Not converged | Degenerate | D1 (L_user) | D1 (L_ref) | D2 (L_ref) | "
        "Excess overlap | Unmixed fraction |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in s["mixing"]:
        out.append(
            f"| {m['density']:g} | {m['not_converged']:.2f} | {m['degenerate']:.2f} | "
            f"{_fmt(m['d1_user'])} | {_fmt(m['d1_ref'])} | {_fmt(m['d2_ref'])} | "
            f"{_fmt(m['excess_overlap'])} | {_fmt(m['unmixed_fraction'])} |"
        )
    invalid = [i for i in s["invalid"] if i["fraction"] > 0]
    if invalid:
        out += ["", "Rows with invalid observed values (fraction of graphs):", ""]
        for i in invalid:
            where = "AUC" if i["density"] is None else f"at {i['density']:g}"
            out.append(f"- {i['metric']} {where}: {i['fraction']:.2f}")
    out.append("")
    return out
