"""Cross-validation of the graph metrics against bctpy (GPL-3.0, a test-only dependency)."""

from __future__ import annotations

import numpy as np
import pytest

from dirconn.graph import Graph, graph_metrics, node_metrics
from dirconn.graph.metrics import edge_lengths

pytest.importorskip("networkx")

bct = pytest.importorskip("bct")
SEEDS = range(20)
TOL = 1e-10


def _graph(w, directed=False):
    names = [f"n{i:02d}" for i in range(len(w))]
    return Graph.from_array(np.asarray(w, dtype=float), names, directed=directed, kind="structural")


def _value(frame, metric):
    row = frame[frame["metric"] == metric].iloc[0]
    return row["value"], row["status"]


def _random_weights(seed, directed, n=30, p=0.3):
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < p
    w = rng.random((n, n)) * mask
    np.fill_diagonal(w, 0)
    if not directed:
        w = np.triu(w, 1)
        w = w + w.T
    return w


def _q(w, labels):
    """Newman modularity Q of a given partition (bctpy has no function for a given partition)."""
    two_m = w.sum()
    k = w.sum(axis=1)
    same = labels[:, None] == labels[None, :]
    return float(((w - np.outer(k, k) / two_m) * same).sum() / two_m)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("directed", [False, True])
def test_against_bct(seed, directed):
    w = _random_weights(seed, directed)
    g = _graph(w, directed=directed)
    wn = w / w.max()
    nodes = node_metrics(g, ["clustering", "betweenness", "strength"])
    clustering = nodes.loc[nodes["metric"] == "clustering", "value"].to_numpy()
    expected = bct.clustering_coef_wd(wn) if directed else bct.clustering_coef_wu(wn)
    np.testing.assert_allclose(clustering, expected, atol=TOL)

    lengths = edge_lengths(g)  # normalize="max", length="inverse"
    finite = np.where(np.isfinite(lengths), lengths, 0.0)
    # BCT betweenness_wei counts ordered pairs; networkx normalized=True divides the
    # unordered (undirected) or ordered (directed) count by its number of pairs, so both
    # equal the BCT count divided by (n-1)(n-2)
    n = len(w)
    betweenness = nodes.loc[nodes["metric"] == "betweenness", "value"].to_numpy()
    np.testing.assert_allclose(
        betweenness, bct.betweenness_wei(finite) / ((n - 1) * (n - 2)), atol=1e-8
    )

    if directed:
        # bctpy 0.6 strengths_dir returns only in + out, although its docstring lists three
        got_in = nodes.loc[nodes["metric"] == "in_strength", "value"].to_numpy()
        got_out = nodes.loc[nodes["metric"] == "out_strength", "value"].to_numpy()
        np.testing.assert_allclose(got_in + got_out, bct.strengths_dir(w), atol=TOL)
        np.testing.assert_allclose(got_in, w.sum(axis=0), atol=TOL)
    else:
        got = nodes.loc[nodes["metric"] == "strength", "value"].to_numpy()
        np.testing.assert_allclose(got, bct.strengths_und(w), atol=TOL)

    table = graph_metrics(g, ["global_efficiency", "path_length"])
    assert _value(table, "global_efficiency")[0] == pytest.approx(bct.efficiency_wei(wn), abs=TOL)
    distance, _ = bct.distance_wei(finite)
    lam, *_ = bct.charpath(distance, include_infinite=False)
    value, status = _value(table, "path_length")
    if np.all(np.isfinite(distance[~np.eye(n, dtype=bool)])):
        assert (value, status) == (pytest.approx(lam, abs=TOL), "ok")
    else:
        assert status == "invalid:disconnected"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("directed", [False, True])
def test_binary_against_bct(seed, directed):
    a = (_random_weights(seed, directed) > 0).astype(float)
    g = _graph(a, directed=directed)
    value = _value(graph_metrics(g, ["assortativity"]), "assortativity")[0]
    if directed:
        # BCT assortativity_bin(flag=1) averages the two end variances (the undirected
        # formula); dirconn uses the Pearson correlation of Newman (2003), as networkx
        nx = pytest.importorskip("networkx")
        digraph = nx.from_numpy_array(a, create_using=nx.DiGraph)
        expected = nx.degree_assortativity_coefficient(digraph, x="out", y="in")
    else:
        expected = bct.assortativity_bin(a, flag=0)
    assert value == pytest.approx(expected, abs=TOL)
    clustering = node_metrics(g, ["clustering"])["value"].to_numpy()
    reference = bct.clustering_coef_bd(a) if directed else bct.clustering_coef_bu(a)
    np.testing.assert_allclose(clustering, reference, atol=TOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_modularity_q_matches_formula(seed):
    w = _random_weights(seed, directed=False)
    g = _graph(w)
    q = graph_metrics(g, ["modularity"], seed=seed)["value"].iloc[0]
    labels = node_metrics(g, ["modularity"], seed=seed)["value"].to_numpy()
    assert q == pytest.approx(_q(w, labels), abs=TOL)
