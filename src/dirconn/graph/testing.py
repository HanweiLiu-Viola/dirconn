"""Statistical tests of graph-level metrics against a null model.

:func:`graph_test` compares the metrics of a graph with the metrics of null replicates: one
primary test for each metric and density, corrected as one family. The area under the density
curve (AUC) of each metric is descriptive only: it has no p-value, because the product null does
not give a calibrated AUC test (``docs/graph_validation.md``). The rules are T1 to T10 of
``docs/decisions/0008-graph-analysis.md``; the terms are defined in ``docs/glossary.md``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from dirconn.data.exceptions import DirconnWarning
from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError
from dirconn.graph.metrics import _check_request, graph_metrics
from dirconn.graph.nulls import (
    NULL_KEY,
    PILOT_KEY,
    check_count,
    check_null,
    check_seed,
    null_replicate,
    null_rng,
    pilot_rng,
)
from dirconn.graph.threshold import density_grid, threshold
from dirconn.stats.correction import METHODS, adjust_pvalues

ALTERNATIVES: tuple[str, ...] = ("two-sided", "greater", "less")
"""Allowed values of ``alternative``."""

PILOT_LEVELS: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100)
"""Swap levels (attempts per edge) of the pilot run, before ``L_user`` and ``L_ref`` are added."""

PILOT_REPLICATES = 20
"""Number of pilot replicates at each swap level and density."""

PLATEAU_TOLERANCE = 0.02
"""Largest allowed ``|mean D1(L_user) - mean D1(L_ref)|`` of a density (rule T4)."""

UNMIXED_MARGIN = 0.05
"""A main replicate with ``D1 > mean D1(L_ref) + UNMIXED_MARGIN`` is unmixed (rule T4)."""

UNMIXED_FRACTION = 0.05
"""Warn if more than this fraction of the main replicates of a density is unmixed."""

VALID_FRACTION = 0.95
"""Warn if ``n_valid / n_null`` of a row is less than this value (rule T6)."""

D3_ALPHA = 0.05
"""Family-wise level of the metric-stability check D3 (Bonferroni over metrics and densities)."""

TABLE_COLUMNS: tuple[str, ...] = (
    "metric",
    "density",
    "null",
    "role",
    "observed",
    "null_mean",
    "null_sd",
    "z",
    "p",
    "p_adj",
    "p_min",
    "n_valid",
    "status",
)
"""Columns of :attr:`GraphTestResult.table`."""

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "density",
    "stage",
    "n_swaps_per_edge",
    "replicate",
    "attempted",
    "successful",
    "acceptance_rate",
    "overlap_observed",
    "strength_mre_in",
    "strength_mre_out",
    "reciprocity",
    "unmixed",
)
"""First columns of :attr:`GraphTestResult.diagnostics`; pilot metric columns follow."""

MIXING_COLUMNS: tuple[str, ...] = (
    "density",
    "ties_at_cut",
    "d1_user",
    "d1_ref",
    "d2_ref",
    "d2_main",
    "excess_overlap",
    "d3_max_abs",
    "n_unmixed",
    "unmixed_fraction",
    "observed_reciprocity",
    "mixing_status",
)
"""Columns of :attr:`GraphTestResult.mixing`."""


@dataclass(frozen=True, eq=False)
class GraphTestResult:
    """Result of :func:`graph_test`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row for each metric and density, and one AUC row for each metric. Columns:
        ``metric``, ``density`` (NaN for the AUC row), ``null``, ``role`` (``"primary"`` for a
        single-density test, ``"descriptive"`` for the AUC row), ``observed``, ``null_mean``,
        ``null_sd`` (ddof 1), ``z``, ``p``, ``p_adj`` (corrected over all primary rows),
        ``p_min`` (``1 / (n_valid + 1)``, the smallest p-value that the row can have),
        ``n_valid`` (valid replicates) and ``status`` (``"ok"`` or ``"invalid:<reason>"``). The
        AUC row has the observed AUC and the mean of :attr:`null_auc` only: ``null_sd``, ``z``,
        ``p``, ``p_adj`` and ``p_min`` are NaN. Sorted by ``metric`` and then ``density``; the
        AUC row of a metric is its last row.
    null_values : xarray.DataArray
        Metric values of the main replicates, dims ``(metric, density, replicate)``. An invalid
        value is NaN.
    null_auc : xarray.DataArray
        AUC of the main replicates, dims ``(metric, replicate)``. NaN if the replicate is invalid
        at one or more densities. The densities of a replicate are independent (product null),
        but the observed graphs at the densities are nested, so the spread of this distribution
        is smaller than the spread of the observed AUC under the null hypothesis. Do not use it
        to test the observed AUC.
    diagnostics : pandas.DataFrame
        One row for each replicate and density, pilot and main (column ``stage``: ``"pilot"`` or
        ``"null"``), with the columns of :data:`DIAGNOSTIC_COLUMNS`. Pilot rows also have one
        column ``metric:<name>`` for each metric.
    mixing : pandas.DataFrame
        One row for each density, with the columns of :data:`MIXING_COLUMNS`: the mixing
        diagnostics D1, D2 and D3 and ``mixing_status`` (``"ok"``, ``"not_converged"`` or
        ``"degenerate"``).
    provenance : dict
        All arguments, the pilot levels, the reference level, the spawn-key constants, the
        provenance of the input graph and the package versions.
    """

    table: pd.DataFrame
    null_values: xr.DataArray
    null_auc: xr.DataArray
    diagnostics: pd.DataFrame
    mixing: pd.DataFrame
    provenance: dict[str, Any]


def graph_test(
    graph: Graph,
    metrics: Sequence[str],
    *,
    null: str = "degree",
    n_null: int = 1000,
    densities: Sequence[float] | None = None,
    seed: int,
    alternative: str = "two-sided",
    correction: str = "fdr_bh",
    alpha: float = 0.05,
    n_swaps_per_edge: int = 10,
    binarize: bool = True,
    normalize: str = "max",
    length: str = "inverse",
) -> GraphTestResult:
    """Test graph-level metrics of a weighted graph against a null model.

    Parameters
    ----------
    graph : Graph
        The observed graph. No default. It must have at least 2 different weights more than 0.
    metrics : sequence of str
        Graph-level metrics (see :func:`~dirconn.graph.graph_metrics`). No default.
    null : {"degree"}
        The null model. Default ``"degree"``.
    n_null : int
        Number of main null replicates. Default 1000.
    densities : sequence of float, optional
        The density grid. Default None: :func:`~dirconn.graph.density_grid`, 0.05 to 0.30.
    seed : int
        Seed of all random streams, and Louvain seed of the observed graphs. No default.
    alternative : {"two-sided", "greater", "less"}
        Direction of the test. Default ``"two-sided"``.
    correction : {"fdr_bh", "bonferroni", "none"}
        Multiple-comparison correction over all primary rows. Default ``"fdr_bh"``.
    alpha : float
        Significance level of the resolution check. Default 0.05.
    n_swaps_per_edge : int
        Swap attempts per edge of a main replicate (``L_user``). Default 10.
    binarize : bool
        If True, the thresholded graphs are binary. If False, they keep their weights. Default
        True.
    normalize : {"max", "none"}
        Weight normalization of the path metrics. Default ``"max"``.
    length : {"inverse", "neglog"}
        Conversion of weights to edge lengths. Default ``"inverse"``.

    Input constraints
    -----------------
    - ``graph`` has at least 2 different weights more than 0 (rule T1).
    - ``densities`` has at least 2 values, strictly increasing, each in (0, 1].
    - Every metric is a graph-level metric that supports the thresholded graph (directed or
      undirected; binary if ``binarize`` is True, else weighted).
    - ``seed`` is an integer of 0 or more; ``n_null`` and ``n_swaps_per_edge`` are integers of 1
      or more; ``alpha`` is in (0, 1).

    Behavior
    --------
    - For each density ``d``, the observed graph is ``threshold(graph, density=d,
      binarize=binarize)``. Its metrics are computed with ``seed`` as the Louvain seed, before
      any replicate.
    - Pilot run: at each density, 20 replicates at each level of ``{1, 2, 5, 10, 20, 50, 100,
      L_user, L_ref}``, with ``L_user = n_swaps_per_edge`` and ``L_ref = max(100, 10 *
      L_user)``.
    - Main run: replicate ``r`` at density ``d`` uses ``null_rng(seed, r, d)`` for the edge
      swaps of :func:`~dirconn.graph.null_replicate` and then draws its Louvain seed from the
      same generator. The densities are independent (product null).
    - Mixing diagnostics D1, D2 and D3 (rule T4) find poor mixing; they do not show that the
      chain has converged.
    - AUC: trapezoidal integral over the density grid, descriptive only (no p-value). Only
      replicates that are valid at every density are in :attr:`GraphTestResult.null_auc`.
    - p-values: ``p_greater = (1 + #{T_r >= T_obs}) / (1 + R)``, ``p_less`` likewise, two-sided
      ``min(1, 2 * min(p_greater, p_less))``; ties count on both sides. ``R`` is ``n_valid``.
      ``z`` uses the standard deviation with ddof 1 and is NaN if it is 0.
    - Family: the single-density tests of all metrics are one family, corrected with
      ``correction``. Rows with an invalid observed value have ``p = NaN`` and are not in the
      family.
    - Warnings (:class:`~dirconn.DirconnWarning`, at most one of each kind): ties at the cut of a
      density, densities that are degenerate or not converged, more than 5 % unmixed
      replicates, primary rows with ``n_valid / n_null < 0.95``, and primary rows whose
      ``p_min`` is more than ``alpha`` divided by the number of valid p-values of the family.
    - ``graph`` is not modified. The same arguments give the same result.

    Returns
    -------
    GraphTestResult
        The table, the null values, the null AUC, the diagnostics, the mixing table and the
        provenance.

    Raises
    ------
    GraphInputError
        If an argument is not valid, or if ``graph`` has fewer than 2 different weights more
        than 0.
    GraphMetricError
        If a metric is not a graph-level metric or does not support the thresholded graph.
    NullModelError
        If ``null`` is not ``"degree"``.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, graph_test
    >>> rng = np.random.default_rng(0)
    >>> w = np.triu(rng.random((20, 20)), 1); w = w + w.T
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(20)], directed=False, kind="structural")
    >>> result = graph_test(g, ["clustering"], n_null=99, seed=1)  # doctest: +SKIP
    >>> result.table[["metric", "density", "role", "p"]]  # doctest: +SKIP
    """
    grid = _check_inputs(
        graph,
        metrics,
        null,
        n_null,
        densities,
        seed,
        alternative,
        correction,
        alpha,
        n_swaps_per_edge,
        binarize,
        normalize,
        length,
    )
    names = tuple(metrics)
    n_metrics, n_dens = len(names), len(grid)
    level_user = int(n_swaps_per_edge)
    level_ref = max(100, 10 * level_user)
    levels = tuple(sorted({*PILOT_LEVELS, level_user, level_ref}))
    settings = (names, normalize, length)

    # observed graphs and their metrics, before any replicate (rule T8)
    observed_graphs = [threshold(graph, density=d, binarize=binarize) for d in grid]
    observed = np.full((n_metrics, n_dens), np.nan)
    observed_status = np.full((n_metrics, n_dens), "ok", dtype=object)
    for j, g in enumerate(observed_graphs):
        observed[:, j], observed_status[:, j] = _metric_values(g, settings, seed)
    ties = [_ties_at_cut(graph, d) for d in grid]

    diag_rows: list[dict[str, Any]] = []
    # pilot run (rule T3)
    pilot_overlap: dict[tuple[int, int], np.ndarray] = {}
    pilot_values: dict[tuple[int, int], np.ndarray] = {}
    d2_ref = np.full(n_dens, np.nan)
    for j, (d, g) in enumerate(zip(grid, observed_graphs, strict=True)):
        for level in levels:
            overlaps = np.full(PILOT_REPLICATES, np.nan)
            values = np.full((PILOT_REPLICATES, n_metrics), np.nan)
            edge_sets: list[np.ndarray] = []
            for q in range(PILOT_REPLICATES):
                rng = pilot_rng(seed, level, q, d)
                rep = null_replicate(g, null=null, rng=rng, n_swaps_per_edge=level)
                vals, status = _metric_values(rep.graph, settings, _louvain_seed(rng))
                values[q] = np.where(status == "ok", vals, np.nan)
                overlaps[q] = rep.overlap_observed
                if level == level_ref:
                    edge_sets.append(rep.graph.weights > 0)
                row = _diag_row(d, "pilot", level, q, rep, unmixed=False)
                row.update({f"metric:{m}": values[q, i] for i, m in enumerate(names)})
                diag_rows.append(row)
            pilot_overlap[j, level] = overlaps
            pilot_values[j, level] = values
            if level == level_ref:
                pairs = [
                    _shared_fraction(edge_sets[a], edge_sets[b], g.directed)
                    for a in range(len(edge_sets))
                    for b in range(a + 1, len(edge_sets))
                ]
                d2_ref[j] = _nanmean(np.asarray(pairs))
    d1_user = np.array([_nanmean(pilot_overlap[j, level_user]) for j in range(n_dens)])
    d1_ref = np.array([_nanmean(pilot_overlap[j, level_ref]) for j in range(n_dens)])

    # main run (rule T9)
    null_values = np.full((n_metrics, n_dens, n_null), np.nan)
    successful_any = np.zeros(n_dens, dtype=bool)
    n_unmixed = np.zeros(n_dens, dtype=int)
    main_pairs: list[list[float]] = [[] for _ in grid]
    held: list[np.ndarray] = [np.zeros(0, dtype=bool) for _ in grid]
    for r in range(n_null):
        for j, (d, g) in enumerate(zip(grid, observed_graphs, strict=True)):
            rng = null_rng(seed, r, d)
            rep = null_replicate(g, null=null, rng=rng, n_swaps_per_edge=level_user)
            vals, status = _metric_values(rep.graph, settings, _louvain_seed(rng))
            null_values[:, j, r] = np.where(status == "ok", vals, np.nan)
            successful_any[j] |= rep.successful > 0
            unmixed = bool(rep.overlap_observed > d1_ref[j] + UNMIXED_MARGIN)
            n_unmixed[j] += unmixed
            diag_rows.append(_diag_row(d, "null", level_user, r, rep, unmixed=unmixed))
            edges = rep.graph.weights > 0
            if r % 2 == 0:
                held[j] = edges
            else:
                main_pairs[j].append(_shared_fraction(held[j], edges, g.directed))
    d2_main = np.array([_nanmean(np.asarray(p)) for p in main_pairs])

    # mixing diagnostics (rule T4)
    z_crit = _normal_quantile(1 - D3_ALPHA / (2 * n_metrics * n_dens))
    mixing_rows = []
    not_converged, degenerate, many_unmixed = [], [], []
    for j, d in enumerate(grid):
        d3 = _d3_max(pilot_values[j, level_user], pilot_values[j, level_ref])
        if not successful_any[j]:
            state = "degenerate"
            degenerate.append(d)
        elif abs(d1_user[j] - d1_ref[j]) > PLATEAU_TOLERANCE or d3 > z_crit:
            state = "not_converged"
            not_converged.append(d)
        else:
            state = "ok"
        fraction = n_unmixed[j] / n_null
        if fraction > UNMIXED_FRACTION:
            many_unmixed.append(d)
        g = observed_graphs[j]
        mixing_rows.append(
            {
                "density": d,
                "ties_at_cut": ties[j],
                "d1_user": d1_user[j],
                "d1_ref": d1_ref[j],
                "d2_ref": d2_ref[j],
                "d2_main": d2_main[j],
                "excess_overlap": d1_user[j] - d2_ref[j],
                "d3_max_abs": d3,
                "n_unmixed": int(n_unmixed[j]),
                "unmixed_fraction": fraction,
                "observed_reciprocity": _reciprocity(g) if g.directed else math.nan,
                "mixing_status": state,
            }
        )

    # tests
    x = np.asarray(grid, dtype=float)
    null_auc = np.full((n_metrics, n_null), np.nan)
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        for j, d in enumerate(grid):
            rows.append(
                _test_row(
                    name,
                    d,
                    null,
                    "primary",
                    observed[i, j],
                    str(observed_status[i, j]),
                    null_values[i, j],
                    alternative,
                )
            )
        complete = ~np.isnan(null_values[i]).any(axis=0)
        null_auc[i, complete] = _trapezoid(null_values[i][:, complete], x)
        invalid = [str(s) for s in observed_status[i] if s != "ok"]
        if invalid:
            obs_auc, auc_status = math.nan, invalid[0]
        else:
            obs_auc, auc_status = float(_trapezoid(observed[i][:, None], x)[0]), "ok"
        rows.append(_auc_row(name, null, obs_auc, auc_status, null_auc[i]))
    table = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    members = table["role"] == "primary"
    table.loc[members, "p_adj"] = adjust_pvalues(
        table.loc[members, "p"].to_numpy(dtype=float), correction
    )
    valid = members & table["p"].notna()
    m = int(valid.sum())
    resolution = (
        [_row_label(row) for _, row in table[valid & (table["p_min"] > alpha / m)].iterrows()]
        if m
        else []
    )
    table = table.sort_values(["metric", "density"], na_position="last", kind="stable")
    table = table.reset_index(drop=True)
    few_valid = [
        _row_label(row)
        for _, row in table.iterrows()
        if row["role"] == "primary"
        and row["status"] == "ok"
        and row["n_valid"] / n_null < VALID_FRACTION
    ]

    _warn_all(
        ties=[(d, t) for d, t in zip(grid, ties, strict=True) if t],
        degenerate=degenerate,
        not_converged=not_converged,
        unmixed=many_unmixed,
        few_valid=few_valid,
        resolution=resolution,
        alpha=alpha,
    )

    null_da = xr.DataArray(
        null_values,
        dims=("metric", "density", "replicate"),
        coords={"metric": list(names), "density": list(grid), "replicate": np.arange(n_null)},
        name="null_values",
    )
    auc_da = xr.DataArray(
        null_auc,
        dims=("metric", "replicate"),
        coords={"metric": list(names), "replicate": np.arange(n_null)},
        name="null_auc",
    )
    metric_columns = [f"metric:{m}" for m in names]
    diagnostics = pd.DataFrame(diag_rows, columns=[*DIAGNOSTIC_COLUMNS, *metric_columns])
    provenance = {
        "function": "dirconn.graph.graph_test",
        "metrics": list(names),
        "null": null,
        "n_null": int(n_null),
        "densities": list(grid),
        "seed": int(seed),
        "alternative": alternative,
        "correction": correction,
        "alpha": float(alpha),
        "n_swaps_per_edge": level_user,
        "reference_level": level_ref,
        "pilot_levels": list(levels),
        "pilot_replicates": PILOT_REPLICATES,
        "binarize": bool(binarize),
        "normalize": normalize,
        "length": length,
        "spawn_keys": {"null": NULL_KEY, "pilot": PILOT_KEY},
        "graph": graph.provenance.to_dict(),
        "versions": _versions(),
    }
    return GraphTestResult(
        table=table,
        null_values=null_da,
        null_auc=auc_da,
        diagnostics=diagnostics,
        mixing=pd.DataFrame(mixing_rows, columns=list(MIXING_COLUMNS)),
        provenance=provenance,
    )


def empirical_pvalues(
    observed: float, null: np.ndarray, alternative: str = "two-sided"
) -> tuple[float, float]:
    """Return the empirical p-value and the z-score of one observed statistic.

    Parameters
    ----------
    observed : float
        The observed statistic ``T_obs``. No default.
    null : numpy.ndarray
        The valid null statistics ``T_r`` (no NaN). No default.
    alternative : {"two-sided", "greater", "less"}
        Direction of the test. Default ``"two-sided"``.

    Input constraints
    -----------------
    - ``null`` is one-dimensional and has no NaN.

    Behavior
    --------
    - ``p_greater = (1 + #{T_r >= T_obs}) / (1 + R)`` and ``p_less = (1 + #{T_r <= T_obs}) /
      (1 + R)``, with ``R = len(null)``. A tie counts on both sides.
    - ``"two-sided"`` gives ``min(1, 2 * min(p_greater, p_less))``.
    - ``z = (T_obs - mean(T_r)) / sd(T_r, ddof=1)``; NaN if ``R < 2`` or the standard deviation
      is 0.
    - If ``R`` is 0 or ``T_obs`` is not finite, both values are NaN.

    Returns
    -------
    tuple of float
        ``(p, z)``.

    Raises
    ------
    GraphInputError
        If ``alternative`` is not valid.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph.testing import empirical_pvalues
    >>> empirical_pvalues(3.0, np.array([1.0, 2.0, 3.0, 3.0]), "greater")
    (0.6, 0.7833494518006403)
    """
    if alternative not in ALTERNATIVES:
        raise GraphInputError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}.")
    values = np.asarray(null, dtype=float).ravel()
    n = values.size
    if n == 0 or not math.isfinite(observed):
        return math.nan, math.nan
    p_greater = (1 + int(np.count_nonzero(values >= observed))) / (1 + n)
    p_less = (1 + int(np.count_nonzero(values <= observed))) / (1 + n)
    if alternative == "greater":
        p = p_greater
    elif alternative == "less":
        p = p_less
    else:
        p = min(1.0, 2 * min(p_greater, p_less))
    z = math.nan
    if n >= 2:
        sd = float(np.std(values, ddof=1))
        if sd > 0:
            z = (observed - float(np.mean(values))) / sd
    return p, z


# ---------------------------------------------------------------------- input checks


def _check_inputs(
    graph: Graph,
    metrics: Sequence[str],
    null: str,
    n_null: int,
    densities: Sequence[float] | None,
    seed: int,
    alternative: str,
    correction: str,
    alpha: float,
    n_swaps_per_edge: int,
    binarize: bool,
    normalize: str,
    length: str,
) -> tuple[float, ...]:
    if not isinstance(graph, Graph):
        raise GraphInputError(f"graph must be a Graph, got {type(graph).__name__}.")
    positive = graph.weights[graph.weights > 0]
    n_distinct = int(np.unique(positive).size)
    if n_distinct < 2:
        raise GraphInputError(
            f"graph has {n_distinct} different weight(s) more than 0; graph_test needs at least "
            "2. With one weight value (a binary graph, or no edges), the row-major tie order of "
            "threshold alone would select the edges at each density. Give a weighted graph, or "
            "use null_replicate and graph_metrics directly."
        )
    grid = _check_grid(densities)
    if not isinstance(binarize, (bool, np.bool_)):
        raise GraphInputError(f"binarize must be True or False, got {binarize!r}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        first = threshold(graph, density=grid[0], binarize=bool(binarize))
    check_seed(seed)
    _check_request(first, metrics, "graph", normalize, length, seed)
    check_count(n_null, "n_null")
    check_count(n_swaps_per_edge, "n_swaps_per_edge")
    if alternative not in ALTERNATIVES:
        raise GraphInputError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}.")
    if correction not in METHODS:
        raise GraphInputError(f"correction must be one of {METHODS}, got {correction!r}.")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.floating))
        or not 0 < alpha < 1
    ):
        raise GraphInputError(f"alpha must be in (0, 1), got {alpha!r}.")
    check_null(null)
    return grid


def _check_grid(densities: Sequence[float] | None) -> tuple[float, ...]:
    if densities is None:
        return density_grid()
    if isinstance(densities, str):
        raise GraphInputError("densities must be a sequence of numbers, not a string.")
    grid = tuple(densities)
    if len(grid) < 2:
        raise GraphInputError(
            f"densities must have at least 2 values for the AUC, got {len(grid)}. Use "
            "density_grid() or give more densities."
        )
    for d in grid:
        if (
            isinstance(d, bool)
            or not isinstance(d, (int, float, np.floating, np.integer))
            or not 0 < float(d) <= 1
        ):
            raise GraphInputError(f"every density must be in (0, 1], got {d!r}.")
    values = [float(d) for d in grid]
    if any(b <= a for a, b in zip(values[:-1], values[1:], strict=True)):
        raise GraphInputError(f"densities must be strictly increasing, got {values}.")
    return tuple(values)


# ---------------------------------------------------------------------- computations


def _metric_values(
    graph: Graph, settings: tuple[tuple[str, ...], str, str], louvain_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the metrics of one graph with the settings of the test (rule T8)."""
    names, normalize, length = settings
    frame = graph_metrics(graph, names, normalize=normalize, length=length, seed=louvain_seed)
    return frame["value"].to_numpy(dtype=float), frame["status"].to_numpy(dtype=object)


def _louvain_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(2**32))


def _ties_at_cut(graph: Graph, density: float) -> int:
    """Return the number of candidate edges tied at the cut of ``density`` (0 if no tie)."""
    if graph.directed:
        mask = ~np.eye(graph.n_nodes, dtype=bool)
    else:
        mask = np.triu(np.ones((graph.n_nodes, graph.n_nodes), dtype=bool), k=1)
    values = graph.weights[mask]
    values = np.sort(values[values > 0])[::-1]
    k = max(1, math.floor(density * graph.possible_edges + 0.5))
    if values.size <= k or values[k - 1] != values[k]:
        return 0
    return int(np.count_nonzero(values == values[k - 1]))


def _shared_fraction(a: np.ndarray, b: np.ndarray, directed: bool) -> float:
    edges = int(np.count_nonzero(a))
    if edges == 0:
        return math.nan
    return int(np.count_nonzero(a & b)) / edges


def _reciprocity(graph: Graph) -> float:
    present = graph.weights > 0
    edges = int(np.count_nonzero(present))
    return int(np.count_nonzero(present & present.T)) / edges if edges else math.nan


def _nanmean(values: np.ndarray) -> float:
    finite = values[~np.isnan(values)]
    return float(np.mean(finite)) if finite.size else math.nan


def _d3_max(user: np.ndarray, ref: np.ndarray) -> float:
    """Largest absolute Welch statistic of the pilot metric means at ``L_user`` and ``L_ref``."""
    best = math.nan
    for i in range(user.shape[1]):
        a = user[:, i][~np.isnan(user[:, i])]
        b = ref[:, i][~np.isnan(ref[:, i])]
        if a.size < 2 or b.size < 2:
            continue
        diff = float(np.mean(a) - np.mean(b))
        se = math.sqrt(float(np.var(a, ddof=1)) / a.size + float(np.var(b, ddof=1)) / b.size)
        if diff == 0:
            stat = 0.0
        elif se == 0:
            stat = math.inf
        else:
            stat = abs(diff) / se
        best = stat if math.isnan(best) else max(best, stat)
    return best


def _normal_quantile(q: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(q))


def _trapezoid(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Trapezoidal integral of ``values`` (densities on axis 0) over ``x``."""
    widths = np.diff(x)[:, None]
    return np.sum(widths * (values[1:] + values[:-1]) / 2.0, axis=0)


def _test_row(
    metric: str,
    density: float,
    null: str,
    role: str,
    observed: float,
    status: str,
    null_values: np.ndarray,
    alternative: str,
) -> dict[str, Any]:
    valid = null_values[~np.isnan(null_values)]
    n_valid = int(valid.size)
    mean = float(np.mean(valid)) if n_valid else math.nan
    sd = float(np.std(valid, ddof=1)) if n_valid >= 2 else math.nan
    p = z = math.nan
    if status != "ok":
        observed = math.nan if not math.isfinite(observed) else observed
    elif n_valid == 0:
        status = "invalid:no_valid_null"
    else:
        p, z = empirical_pvalues(observed, valid, alternative)
    return {
        "metric": metric,
        "density": density,
        "null": null,
        "role": role,
        "observed": observed,
        "null_mean": mean,
        "null_sd": sd,
        "z": z,
        "p": p,
        "p_adj": math.nan,
        "p_min": 1.0 / (n_valid + 1),
        "n_valid": n_valid,
        "status": status,
    }


def _auc_row(
    metric: str, null: str, observed: float, status: str, null_auc: np.ndarray
) -> dict[str, Any]:
    """Return the descriptive AUC row: observed AUC and null mean, no test."""
    valid = null_auc[~np.isnan(null_auc)]
    if status == "ok" and valid.size == 0:
        status = "invalid:no_valid_null"
    return {
        "metric": metric,
        "density": math.nan,
        "null": null,
        "role": "descriptive",
        "observed": observed,
        "null_mean": float(np.mean(valid)) if valid.size else math.nan,
        "null_sd": math.nan,
        "z": math.nan,
        "p": math.nan,
        "p_adj": math.nan,
        "p_min": math.nan,
        "n_valid": int(valid.size),
        "status": status,
    }


def _diag_row(
    density: float, stage: str, level: int, index: int, rep: Any, *, unmixed: bool
) -> dict[str, Any]:
    return {
        "density": density,
        "stage": stage,
        "n_swaps_per_edge": level,
        "replicate": index,
        "attempted": rep.attempted,
        "successful": rep.successful,
        "acceptance_rate": rep.acceptance_rate,
        "overlap_observed": rep.overlap_observed,
        "strength_mre_in": rep.strength_mre_in,
        "strength_mre_out": rep.strength_mre_out,
        "reciprocity": rep.reciprocity,
        "unmixed": unmixed,
    }


def _row_label(row: pd.Series) -> str:
    density = row["density"]
    where = "AUC" if pd.isna(density) else f"density {density:g}"
    return f"{row['metric']} ({where})"


def _warn_all(
    *,
    ties: list[tuple[float, int]],
    degenerate: list[float],
    not_converged: list[float],
    unmixed: list[float],
    few_valid: list[str],
    resolution: list[str],
    alpha: float,
) -> None:
    messages = []
    if ties:
        listed = ", ".join(f"{d:g} ({t} tied edges)" for d, t in ties)
        messages.append(
            f"At densities {listed}, edges with equal weights cross the threshold, so the "
            "row-major tie order of threshold selects some edges. Check the weights for ties."
        )
    if degenerate:
        messages.append(
            f"At densities {_numbers(degenerate)}, no main replicate has a successful edge swap. "
            "The null distribution there is the observed value only (p = 1). Use other "
            "densities, or a graph with more edges."
        )
    if not_converged:
        messages.append(
            f"At densities {_numbers(not_converged)}, the pilot run shows poor mixing at "
            "n_swaps_per_edge: the edge overlap or a metric mean changes between the user level "
            "and the reference level (see result.mixing). Increase n_swaps_per_edge."
        )
    if unmixed:
        messages.append(
            f"At densities {_numbers(unmixed)}, more than {UNMIXED_FRACTION:.0%} of the main "
            "replicates are unmixed (edge overlap more than the reference overlap + "
            f"{UNMIXED_MARGIN}). Increase n_swaps_per_edge."
        )
    if few_valid:
        messages.append(
            f"Rows {', '.join(few_valid)} have n_valid / n_null < {VALID_FRACTION}. Removing the "
            "invalid replicates conditions the null model and can bias the test."
        )
    if resolution:
        messages.append(
            f"Rows {', '.join(resolution)} have a smallest possible p-value 1 / (n_valid + 1) "
            f"more than alpha ({alpha:g}) divided by the number of valid p-values of their "
            "family, so they cannot pass the correction. Increase n_null."
        )
    for message in messages:
        warnings.warn(message, DirconnWarning, stacklevel=3)


def _numbers(values: list[float]) -> str:
    return ", ".join(f"{v:g}" for v in values)


def _versions() -> dict[str, str]:
    versions = {"numpy": np.__version__}
    for package in ("dirconn", "networkx"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions
