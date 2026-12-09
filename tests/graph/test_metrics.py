"""Graph metrics: known graphs, disconnected graphs, type checks and BCT cross-validation."""

from __future__ import annotations

import numpy as np
import pytest

from dirconn.graph import Graph, GraphInputError, GraphMetricError, graph_metrics, node_metrics
from dirconn.graph.metrics import edge_lengths

pytest.importorskip("networkx")

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")


def _graph(w, directed=False):
    names = [f"n{i:02d}" for i in range(len(w))]
    return Graph.from_array(np.asarray(w, dtype=float), names, directed=directed, kind="structural")


def _value(frame, metric):
    row = frame[frame["metric"] == metric].iloc[0]
    return row["value"], row["status"]


def _ring_lattice(n, k):
    w = np.zeros((n, n))
    for i in range(n):
        for step in range(1, k // 2 + 1):
            w[i, (i + step) % n] = w[(i + step) % n, i] = 1
    return w


# ---------------------------------------------------------------------- known graphs


def test_complete_graph():
    g = _graph(np.ones((12, 12)) - np.eye(12))
    table = graph_metrics(g, ["clustering", "path_length", "global_efficiency"])
    assert table["value"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert set(table["status"]) == {"ok"}


@pytest.mark.parametrize("k", [4, 6, 8])
def test_ring_lattice_clustering(k):
    g = _graph(_ring_lattice(20, k))
    value, _ = _value(graph_metrics(g, ["clustering"]), "clustering")
    assert value == pytest.approx(3 * (k - 2) / (4 * (k - 1)))


def test_star_betweenness():
    n = 11
    w = np.zeros((n, n))
    w[0, 1:] = w[1:, 0] = 1
    table = node_metrics(_graph(w), ["betweenness"])
    # the centre lies on every shortest path between two leaves: (n-1)(n-2)/2 pairs,
    # normalized by (n-1)(n-2)/2 for an undirected graph
    assert table["value"].iloc[0] == pytest.approx(1.0)
    assert table["value"].iloc[1:].tolist() == pytest.approx([0.0] * (n - 1))


def test_directed_cycle_clustering_is_zero():
    n = 10
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i + 1) % n] = 1
    value, status = _value(graph_metrics(_graph(w, directed=True), ["clustering"]), "clustering")
    assert (value, status) == (0.0, "ok")


def test_weighted_path_length_by_hand():
    # path a-b-c with weights 1 and 0.5: lengths (normalize="none", inverse) 1 and 2
    w = np.zeros((10, 10))
    w[0, 1] = w[1, 0] = 1.0
    w[1, 2] = w[2, 1] = 0.5
    for i in range(2, 9):  # a chain to keep the graph connected
        w[i, i + 1] = w[i + 1, i] = 1.0
    g = _graph(w)
    lengths = edge_lengths(g, normalize="none")
    assert lengths[0, 1] == 1.0 and lengths[1, 2] == 2.0 and np.isinf(lengths[0, 2])


# ---------------------------------------------------------------------- disconnected graphs


def test_two_cliques_efficiency_and_path_length():
    block = np.ones((5, 5)) - np.eye(5)
    w = np.zeros((10, 10))
    w[:5, :5] = block
    w[5:, 5:] = block
    table = graph_metrics(_graph(w), ["global_efficiency", "path_length"])
    # 2 cliques of 5: 2*5*4 = 40 reachable ordered pairs of distance 1, out of 90
    assert _value(table, "global_efficiency") == (pytest.approx(40 / 90), "ok")
    value, status = _value(table, "path_length")
    assert np.isnan(value) and status == "invalid:disconnected"


def test_weakly_but_not_strongly_connected_directed():
    n = 10
    w = np.zeros((n, n))
    for i in range(n - 1):
        w[i, i + 1] = 1  # a directed chain: no path back
    value, status = _value(graph_metrics(_graph(w, directed=True), ["path_length"]), "path_length")
    assert np.isnan(value) and status == "invalid:disconnected"


def test_constant_degree_assortativity_is_invalid():
    value, status = _value(
        graph_metrics(_graph(_ring_lattice(12, 4)), ["assortativity"]), "assortativity"
    )
    assert np.isnan(value) and status == "invalid:constant_degree"


def test_empty_graph():
    table = graph_metrics(
        _graph(np.zeros((10, 10))),
        ["clustering", "global_efficiency", "path_length", "modularity", "assortativity"],
        seed=0,
    )
    assert dict(zip(table["metric"], table["status"], strict=True)) == {
        "clustering": "ok",
        "global_efficiency": "ok",
        "path_length": "invalid:disconnected",
        "modularity": "invalid:no_edges",
        "assortativity": "invalid:no_edges",
    }


# ---------------------------------------------------------------------- type checks and errors


def test_unsupported_types_raise():
    rng = np.random.default_rng(0)
    directed = _graph(rng.random((10, 10)) * (1 - np.eye(10)), directed=True)
    with pytest.raises(GraphMetricError, match="directed"):
        graph_metrics(directed, ["modularity"], seed=0)
    with pytest.raises(GraphMetricError, match="weighted"):
        graph_metrics(directed, ["assortativity"])
    binary = _graph(_ring_lattice(10, 4))
    with pytest.raises(GraphMetricError, match="needs a weighted graph"):
        node_metrics(binary, ["strength"])
    with pytest.raises(GraphMetricError, match="not a graph-level metric"):
        graph_metrics(binary, ["degree"])
    with pytest.raises(GraphInputError, match="seed"):
        graph_metrics(binary, ["modularity"])
    with pytest.raises(GraphInputError, match="once"):
        graph_metrics(binary, ["clustering", "clustering"])
    with pytest.raises(GraphInputError, match="normalize"):
        graph_metrics(binary, ["clustering"], normalize="sum")


def test_neglog_needs_weights_below_one():
    rng = np.random.default_rng(1)
    w = rng.random((10, 10)) * 0.9 + 0.05
    w = np.triu(w, 1)
    g = _graph(w + w.T)
    with pytest.raises(GraphMetricError, match="neglog"):
        graph_metrics(g, ["global_efficiency"], length="neglog")  # normalize="max" gives 1
    table = graph_metrics(g, ["global_efficiency"], normalize="none", length="neglog")
    assert table["status"].iloc[0] == "ok"


def test_directed_degree_rows_and_order():
    rng = np.random.default_rng(2)
    w = (rng.random((10, 10)) < 0.3).astype(float) * (1 - np.eye(10))
    g = _graph(w, directed=True)
    table = node_metrics(g, ["degree", "clustering"])
    assert table["metric"].tolist() == (
        ["in_degree"] * 10 + ["out_degree"] * 10 + ["clustering"] * 10
    )
    assert table["node"].tolist()[:10] == list(g.names)
    assert table.loc[table["metric"] == "in_degree", "value"].tolist() == w.sum(axis=0).tolist()


def test_modularity_is_reproducible_and_finds_two_cliques():
    block = np.ones((6, 6)) - np.eye(6)
    w = np.zeros((12, 12))
    w[:6, :6] = block
    w[6:, 6:] = block
    w[0, 6] = w[6, 0] = 1
    g = _graph(w)
    first = node_metrics(g, ["modularity"], seed=3)
    second = node_metrics(g, ["modularity"], seed=3)
    assert first.equals(second)
    assert first["value"].tolist() == [0.0] * 6 + [1.0] * 6


def test_metrics_do_not_modify_the_graph():
    rng = np.random.default_rng(3)
    w = np.triu(rng.random((12, 12)), 1)
    g = _graph(w + w.T)
    before = g.weights.copy()
    graph_metrics(g, ["clustering", "global_efficiency", "path_length", "modularity"], seed=0)
    node_metrics(g, ["degree", "strength", "clustering", "betweenness"])
    assert np.array_equal(g.weights, before)
