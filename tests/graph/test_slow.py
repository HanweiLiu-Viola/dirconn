"""Slow acceptance tests of stage G2: networkx comparison, metric convergence and power.

Run them with ``pytest -m slow``. The default test run skips them; CI runs them in one job.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dirconn import DirconnWarning
from dirconn.graph import Graph, graph_metrics, graph_test, null_replicate, null_rng
from dirconn.graph.testing import _check_inputs, _ties_at_cut
from dirconn.graph.threshold import density_grid
from tests.graph.test_nulls import FAMILIES, _erdos_renyi, _graph

nx = pytest.importorskip("networkx")

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

POWER_SEEDS = 20
POWER_N_NULL = 999


def _welch_within(a, b, level):
    from scipy.stats import norm

    diff = float(np.mean(a) - np.mean(b))
    se = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    return abs(diff) <= norm.ppf(1 - (1 - level) / 2) * se, diff, se


def watts_strogatz_weighted(n: int, k: int, p: float, seed: int) -> Graph:
    """Complete weighted graph: Watts-Strogatz edges U(1, 2), all other pairs U(0, 1)."""
    rng = np.random.default_rng(seed)
    ws = nx.to_numpy_array(nx.watts_strogatz_graph(n, k, p, seed=seed), nodelist=range(n)) > 0
    w = np.where(ws, 1.0 + rng.random((n, n)), rng.random((n, n)))
    w = np.triu(w, 1)
    return Graph.from_array(
        w + w.T, [f"n{i:02d}" for i in range(n)], directed=False, kind="structural"
    )


@pytest.mark.slow
@pytest.mark.parametrize("directed", [False, True])
def test_mean_clustering_agrees_with_networkx_edge_swaps(directed):
    """The dirconn null model and the networkx swap functions give the same mean clustering."""
    w = _erdos_renyi(30, 0.15, 11, directed=directed)
    g = _graph(w, directed)
    m = g.n_edges
    ours, theirs = [], []
    for r in range(200):
        rep = null_replicate(g, rng=np.random.default_rng(r), n_swaps_per_edge=10)
        ours.append(graph_metrics(rep.graph, ["clustering"])["value"].iloc[0])
        h = nx.DiGraph(w) if directed else nx.Graph(w)
        if directed:
            nx.directed_edge_swap(h, nswap=10 * m, max_tries=10**7, seed=r)
        else:
            nx.double_edge_swap(h, nswap=10 * m, max_tries=10**7, seed=r)
        a = nx.to_numpy_array(h, nodelist=range(30))
        theirs.append(graph_metrics(_graph(a, directed), ["clustering"])["value"].iloc[0])
    within, diff, se = _welch_within(np.array(ours), np.array(theirs), 1 - 0.05 / 2)
    assert within, f"difference {diff:.4g}, standard error {se:.4g}"


@pytest.mark.slow
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_clustering_null_mean_is_the_same_at_10_and_100_swaps_per_edge(family):
    """Acceptance test 6.9.3: Welch interval at 1 - 0.05/5 (five families), fixed seeds."""
    w, directed = FAMILIES[family](0)
    g = _graph(w, directed)
    means = {}
    for level in (10, 100):
        values = []
        for r in range(500):
            rep = null_replicate(g, rng=null_rng(level, r, 0.5), n_swaps_per_edge=level)
            values.append(graph_metrics(rep.graph, ["clustering"])["value"].iloc[0])
        means[level] = np.array(values)
    within, diff, se = _welch_within(means[10], means[100], 1 - 0.05 / 5)
    assert within, f"{family}: difference {diff:.4g}, standard error {se:.4g}"


def test_the_power_design_passes_the_input_checks_without_ties():
    g = watts_strogatz_weighted(60, 6, 0.1, 0)
    _check_inputs(
        g,
        ["clustering"],
        "degree",
        2,
        None,
        0,
        "two-sided",
        "fdr_bh",
        0.05,
        10,
        True,
        "max",
        "inverse",
    )
    assert all(_ties_at_cut(g, d) == 0 for d in density_grid())


@pytest.mark.slow
def test_clustering_tests_detect_a_watts_strogatz_graph():
    """Acceptance test 6.9.7: rejection rate >= 0.95 over 20 seeds.

    A graph is rejected if at least one primary clustering test (one per density, FDR over the
    densities) has ``p_adj <= 0.05``.
    """
    rejected = 0
    for seed in range(POWER_SEEDS):
        g = watts_strogatz_weighted(60, 6, 0.1, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DirconnWarning)
            res = graph_test(g, ["clustering"], n_null=POWER_N_NULL, seed=seed)
        primary = res.table[res.table["role"] == "primary"]
        rejected += bool((primary["p_adj"] <= 0.05).any())
    print(f"power: {rejected} of {POWER_SEEDS} graphs rejected")
    assert rejected / POWER_SEEDS >= 0.95, f"{rejected} of {POWER_SEEDS} rejected"
