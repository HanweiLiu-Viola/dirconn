"""node_metrics_by_density and metric_definition: one name, one meaning (rules G3-2, G3-3)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from dirconn import DirconnWarning
from dirconn.graph import (
    Graph,
    GraphInputError,
    GraphMetricError,
    metric_definition,
    node_metrics,
    node_metrics_by_density,
    threshold,
)
from dirconn.graph.nodes import NODE_COLUMNS

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

GRID = (0.2, 0.3, 0.5)


def _graph(directed: bool, n: int = 12, seed: int = 0) -> Graph:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.1, 1.0, size=(n, n))
    np.fill_diagonal(w, 0.0)
    if not directed:
        w = np.triu(w, 1) + np.triu(w, 1).T
    return Graph.from_array(w, [f"n{i}" for i in range(n)], directed=directed, kind="structural")


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("binarize", [True, False])
def test_equals_node_metrics_on_each_thresholded_graph(directed, binarize):
    g = _graph(directed)
    names = ["degree", "clustering"]
    table = node_metrics_by_density(g, names, densities=GRID, binarize=binarize)
    assert list(table.columns) == list(NODE_COLUMNS)
    for d in GRID:
        expected = node_metrics(threshold(g, density=d, binarize=binarize), names)
        got = table[table["density"] == d].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            got[["node", "metric", "value", "status"]], expected, check_exact=True
        )
    assert table.attrs["densities"] == list(GRID)
    assert table.attrs["binarize"] is binarize


def test_a_directed_graph_has_in_and_out_degree_and_no_degree():
    table = node_metrics_by_density(_graph(True), ["degree"], densities=GRID)
    assert set(table["metric"]) == {"in_degree", "out_degree"}
    assert set(table["definition"]) == {"in_degree", "out_degree"}
    undirected = node_metrics_by_density(_graph(False), ["degree"], densities=GRID)
    assert set(undirected["metric"]) == {"degree"}


@pytest.mark.parametrize(
    ("directed", "binarize", "key"),
    [
        (False, True, "clustering_und_bin"),
        (False, False, "clustering_und_wei"),
        (True, True, "clustering_dir_bin"),
        (True, False, "clustering_dir_wei"),
    ],
)
def test_each_clustering_formula_has_its_own_key(directed, binarize, key):
    table = node_metrics_by_density(
        _graph(directed), ["clustering"], densities=GRID, binarize=binarize
    )
    assert set(table["definition"]) == {key}


@pytest.mark.parametrize("directed", [False, True])
def test_the_bin_keys_match_the_networkx_binary_clustering(directed):
    nx = pytest.importorskip("networkx")
    g = threshold(_graph(directed), density=0.3, binarize=True)
    table = node_metrics_by_density(_graph(directed), ["clustering"], densities=(0.3, 0.5))
    ours = table[table["density"] == 0.3]["value"].to_numpy()
    graph = nx.from_numpy_array(g.weights, create_using=nx.DiGraph if directed else nx.Graph)
    theirs = np.array([nx.clustering(graph)[i] for i in range(g.n_nodes)])
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_the_weighted_undirected_key_matches_the_networkx_weighted_clustering():
    nx = pytest.importorskip("networkx")
    g = threshold(_graph(False), density=0.5, binarize=False)
    table = node_metrics_by_density(
        _graph(False), ["clustering"], densities=(0.3, 0.5), binarize=False
    )
    ours = table[table["density"] == 0.5]["value"].to_numpy()
    graph = nx.from_numpy_array(g.weights)
    theirs = np.array([nx.clustering(graph, weight="weight")[i] for i in range(g.n_nodes)])
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_metric_definition_refuses_names_that_do_not_exist_on_the_graph_type():
    with pytest.raises(GraphMetricError, match="in_degree"):
        metric_definition("degree", directed=True, weighted=False)
    with pytest.raises(GraphMetricError, match="directed graphs only"):
        metric_definition("out_degree", directed=False, weighted=False)
    with pytest.raises(GraphMetricError, match="weighted graph"):
        metric_definition("strength", directed=False, weighted=False)
    with pytest.raises(GraphMetricError, match="undirected graphs only"):
        metric_definition("community", directed=True, weighted=True)
    with pytest.raises(GraphMetricError, match="binary graphs only"):
        metric_definition("assortativity", directed=False, weighted=True)
    with pytest.raises(GraphMetricError, match="not a metric output"):
        metric_definition("hubness", directed=False, weighted=False)


def test_metric_definition_keys():
    assert metric_definition("assortativity", directed=True, weighted=False) == (
        "assortativity_dir_out_in"
    )
    assert metric_definition("path_length", directed=False, weighted=True) == (
        "path_length_und_wei"
    )
    assert metric_definition("in_strength", directed=True, weighted=True) == "in_strength"


def test_strength_on_a_binarized_graph_is_an_error():
    with pytest.raises(GraphMetricError):
        node_metrics_by_density(_graph(False), ["strength"], densities=GRID)


def test_input_checks():
    g = _graph(False)
    with pytest.raises(GraphInputError, match="Graph"):
        node_metrics_by_density(np.eye(3), ["degree"], densities=GRID)
    with pytest.raises(GraphInputError, match="strictly increasing"):
        node_metrics_by_density(g, ["degree"], densities=(0.3, 0.2))
    with pytest.raises(GraphInputError, match="binarize"):
        node_metrics_by_density(g, ["degree"], densities=GRID, binarize="yes")


def test_the_input_graph_is_not_modified():
    g = _graph(False)
    before = g.weights.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        node_metrics_by_density(g, ["degree", "clustering"], densities=GRID)
    np.testing.assert_array_equal(g.weights, before)
