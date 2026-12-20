"""Local efficiency and fixed-partition participation on undirected graphs."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from dirconn.graph import (
    Graph,
    GraphInputError,
    GraphMetricError,
    graph_metrics,
    list_metrics,
    metric_definition,
    node_metrics,
    node_metrics_by_density,
    threshold,
)


def _graph(edges=(), *, directed=False):
    w = np.zeros((10, 10))
    for i, j, weight in edges:
        w[i, j] = weight
        if not directed:
            w[j, i] = weight
    return _graph_from_matrix(w, directed=directed)


def _graph_from_matrix(weights, *, directed=False):
    names = [f"n{i:02d}" for i in range(len(weights))]
    return Graph.from_array(weights, names, directed=directed, kind="structural")


def test_weighted_triangle_efficiency_and_global_mean():
    graph = _graph([(0, 1, 8), (1, 2, 1), (0, 2, 27), (3, 4, 1)])
    values = node_metrics(graph, ["local_efficiency"], normalize="none")
    expected = [6.0] * 3 + [0.0] * 7  # cube root of the product on every triangle vertex
    assert values["value"].tolist() == pytest.approx(expected)
    assert values["status"].tolist() == ["ok"] * 10
    raw = graph_metrics(graph, ["local_efficiency"], normalize="none")
    assert raw.at[0, "value"] == pytest.approx(np.mean(expected))
    normalised = graph_metrics(graph, ["local_efficiency"])
    assert normalised.at[0, "value"] == pytest.approx(raw.at[0, "value"] / 27)
    scaled = _graph_from_matrix(graph.weights * 10.0)
    assert graph_metrics(scaled, ["local_efficiency"]).at[0, "value"] == pytest.approx(
        normalised.at[0, "value"]
    )


def test_weighted_efficiency_uses_cube_root_lengths_and_all_neighbour_pairs():
    graph = _graph([(0, 1, 8), (0, 2, 1), (0, 3, 1), (0, 4, 64), (1, 2, 8), (2, 3, 27)])
    got = node_metrics(graph, ["local_efficiency"], normalize="none")
    # Of the six unordered pairs for node 0, three connect within its neighbourhood.
    # For 1-3 that connection has length 1/2 + 1/3. Node 4 can only go through node 0.
    expected = (2 / (1 / 2) + 1 / (1 / 3) + 2 / (1 / 2 + 1 / 3)) / 6
    assert got.at[0, "value"] == pytest.approx(expected)


def test_binary_local_efficiency_matches_networkx():
    nx = pytest.importorskip("networkx")
    graph = _graph([(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (1, 2, 1), (2, 3, 1)])
    got = node_metrics(graph, ["local_efficiency"])
    assert got.at[0, "value"] == pytest.approx(5 / 12)
    ref = nx.local_efficiency(nx.from_numpy_array(graph.weights))
    assert got["value"].mean() == pytest.approx(ref)
    assert graph_metrics(_graph(), ["local_efficiency"]).at[0, "value"] == 0.0


def test_weighted_local_efficiency_matches_networkx_shortest_paths():
    nx = pytest.importorskip("networkx")
    rng = np.random.default_rng(42)
    upper = np.triu(rng.integers(0, 20, size=(12, 12)) * (rng.random((12, 12)) < 0.5), 1)
    weights = upper + upper.T
    weighted = nx.from_numpy_array(weights)
    for _, _, data in weighted.edges(data=True):
        data["distance"] = data["weight"] ** (-1 / 3)
    expected = []
    for i in weighted:
        neighbours = weighted[i]
        induced = weighted.subgraph(neighbours)
        distances = dict(nx.all_pairs_dijkstra_path_length(induced, weight="distance"))
        terms = [
            (weights[i, j] * weights[i, k]) ** (1 / 3) / distances[j].get(k, np.inf)
            for j, k in combinations(neighbours, 2)
        ]
        expected.append(np.mean(terms) if terms else 0.0)
    got = node_metrics(_graph_from_matrix(weights), ["local_efficiency"], normalize="none")
    np.testing.assert_allclose(got["value"], expected, atol=1e-12)


def test_participation_is_strength_based_for_a_fixed_partition():
    graph = _graph([(0, 1, 3), (0, 2, 1), (0, 3, 2)])
    communities = ["A", "A", "B", "C"] + ["A"] * 6
    table = node_metrics(graph, ["degree", "participation_coefficient"], communities=communities)
    values = table.loc[table["metric"] == "participation_coefficient", "value"]
    expected_node_zero = 1 - (3 / 6) ** 2 - (1 / 6) ** 2 - (2 / 6) ** 2
    assert values.tolist() == pytest.approx([expected_node_zero] + [0.0] * 9)
    assert table.attrs["communities"] == [0, 0, 1, 2] + [0] * 6
    assert communities == ["A", "A", "B", "C"] + ["A"] * 6

    scaled = _graph_from_matrix(graph.weights * 10.0)
    equivalent_labels = np.array([4.0, 4.0, -2.0, 9.0] + [4.0] * 6)
    got = node_metrics(scaled, ["participation_coefficient"], communities=equivalent_labels)
    np.testing.assert_allclose(got["value"], values)


def test_binary_participation_uses_edge_counts():
    graph = _graph([(0, 1, 1), (0, 2, 1), (0, 3, 1)])
    labels = [0, 0, 1, 1] + [0] * 6
    got = node_metrics(graph, ["participation_coefficient"], communities=labels)
    assert got.at[0, "value"] == pytest.approx(4 / 9)


@pytest.mark.parametrize(
    "communities",
    [
        None,
        4,
        "abcdefghij",
        set(range(10)),
        dict.fromkeys(range(10), 0),
        [0] * 9,
        np.zeros((10, 1)),
        [0] * 9 + [None],
        [0] * 9 + [np.nan],
        [0] * 9 + [np.inf],
        [0] * 9 + [1.25],
        [0] * 9 + [True],
        [0] * 9 + [" "],
    ],
)
def test_invalid_communities_are_refused(communities):
    with pytest.raises(GraphInputError, match="communit"):
        node_metrics(_graph(), ["participation_coefficient"], communities=communities)


def test_unsupported_metric_requests():
    directed = _graph([(0, 1, 2)], directed=True)
    undirected = _graph([(0, 1, 2)])
    with pytest.raises(GraphMetricError, match="directed"):
        graph_metrics(directed, ["local_efficiency"])
    with pytest.raises(GraphMetricError, match="directed"):
        node_metrics(directed, ["local_efficiency"])
    with pytest.raises(GraphMetricError, match="directed"):
        node_metrics(directed, ["participation_coefficient"], communities=[0] * 10)
    with pytest.raises(GraphMetricError, match="length='inverse'"):
        node_metrics(undirected, ["local_efficiency"], length="neglog")
    with pytest.raises(GraphMetricError, match="not a graph-level metric"):
        graph_metrics(undirected, ["participation_coefficient"])
    with pytest.raises(GraphInputError, match="only"):
        node_metrics(undirected, ["clustering"], communities=[0] * 10)


def test_metric_registry_and_density_interface():
    names = {spec.name for spec in list_metrics()}
    assert {"local_efficiency", "participation_coefficient"} <= names
    assert metric_definition("local_efficiency", directed=False, weighted=True) == (
        "local_efficiency_und_wei"
    )
    assert metric_definition("participation_coefficient", directed=False, weighted=False) == (
        "participation_coefficient_und_bin"
    )
    with pytest.raises(GraphMetricError, match="undirected"):
        metric_definition("local_efficiency", directed=True, weighted=True)
    graph = _graph([(i, j, 2) for i in range(10) for j in range(i + 1, 10)])
    table = node_metrics_by_density(
        graph, ["local_efficiency"], densities=[0.2, 1.0], binarize=False
    )
    assert table["definition"].unique().tolist() == ["local_efficiency_und_wei"]
    assert table.loc[table["density"] == 1.0, "value"].tolist() == pytest.approx([1.0] * 10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_structural_metrics_against_bct(seed):
    bct = pytest.importorskip("bct")
    rng = np.random.default_rng(seed)
    upper = np.triu(10 * rng.random((12, 12)) * (rng.random((12, 12)) < 0.45), 1)
    weights = upper + upper.T
    weights[-1, :] = weights[:, -1] = 0
    graph = _graph_from_matrix(weights)
    groups = rng.integers(1, 5, size=graph.n_nodes)
    raw = node_metrics(
        graph,
        ["local_efficiency", "participation_coefficient"],
        normalize="none",
        communities=groups,
    )
    np.testing.assert_allclose(
        raw.loc[raw["metric"] == "local_efficiency", "value"],
        bct.efficiency_wei(weights, local=True),
        atol=1e-10,
    )
    with np.errstate(invalid="ignore"):  # bctpy divides 0 by 0 for the isolate, then sets 0
        reference = bct.participation_coef(weights, groups)
    np.testing.assert_allclose(
        raw.loc[raw["metric"] == "participation_coefficient", "value"], reference, atol=1e-10
    )
    np.testing.assert_allclose(
        node_metrics(graph, ["local_efficiency"])["value"],
        bct.efficiency_wei(weights / weights.max(), local=True),
        atol=1e-10,
    )


def test_density_table_passes_communities_to_every_density():
    graph = _graph([(i, j, 1 + i + j) for i in range(10) for j in range(i + 1, 10)])
    labels = ["A"] * 5 + ["B"] * 5
    table = node_metrics_by_density(
        graph, ["participation_coefficient"], densities=[0.3, 1.0], communities=labels
    )
    assert table["definition"].unique().tolist() == ["participation_coefficient_und_bin"]
    assert table.attrs["communities"] == [0] * 5 + [1] * 5
    for d in (0.3, 1.0):
        thresholded = threshold(graph, density=d)
        direct = node_metrics(thresholded, ["participation_coefficient"], communities=labels)
        np.testing.assert_allclose(table.loc[table["density"] == d, "value"], direct["value"])
    full = table.loc[table["density"] == 1.0, "value"]
    assert full.tolist() == pytest.approx([1 - (4 / 9) ** 2 - (5 / 9) ** 2] * 10)
    with pytest.raises(GraphInputError, match="one community label per node"):
        node_metrics_by_density(graph, ["participation_coefficient"], densities=[0.3, 1.0])
