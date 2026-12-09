"""Graph construction, validation, warnings and thresholding."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from dirconn.data.channels import ChannelMeta
from dirconn.data.exceptions import DirconnWarning
from dirconn.graph import Graph, GraphInputError, density_grid, threshold

NAMES = [f"n{i:02d}" for i in range(12)]


def _sym(seed=0, n=12):
    rng = np.random.default_rng(seed)
    w = np.triu(rng.random((n, n)), 1)
    return w + w.T


def _from(w, directed=False, **kwargs):
    return Graph.from_array(w, NAMES[: len(w)], directed=directed, kind="structural", **kwargs)


# ---------------------------------------------------------------------- construction


def test_from_array_copies_and_freezes():
    w = _sym()
    g = _from(w)
    w[0, 1] = 99.0
    assert g.weights[0, 1] != 99.0
    with pytest.raises(ValueError):
        g.weights[0, 1] = 1.0
    assert g.provenance.method == "external"
    assert g.n_nodes == 12 and g.n_edges == 66 and g.density == 1.0 and not g.is_binary


def test_from_array_zeroes_diagonal_with_warning():
    w = _sym() + np.eye(12)
    with pytest.warns(DirconnWarning, match="diagonal"):
        g = _from(w)
    assert np.all(np.diag(g.weights) == 0)
    assert g.provenance.details["diagonal_zeroed"] == 12


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (np.ones((12, 11)), "square"),
        (np.ones((2, 2)), "3 or more"),
        (np.full((12, 12), np.nan), "NaN"),
        (-np.ones((12, 12)), "negative"),
    ],
)
def test_from_array_rejects_bad_matrices(weights, match):
    with pytest.raises(GraphInputError, match=match):
        _from(weights)


def test_undirected_needs_exact_symmetry():
    w = _sym()
    w[0, 1] += 1e-12
    with pytest.raises(GraphInputError, match="not symmetric"):
        _from(w)
    assert _from(w, directed=True).directed


def test_directed_must_be_a_bool():
    with pytest.raises(GraphInputError, match="directed"):
        Graph.from_array(_sym(), NAMES, directed="yes", kind="structural")


def test_names_and_kind_are_checked():
    with pytest.raises(GraphInputError, match="unique"):
        Graph.from_array(_sym(), ["a"] * 12, directed=False, kind="structural")
    with pytest.raises(GraphInputError, match="names for 12 nodes"):
        Graph.from_array(_sym(), NAMES[:5], directed=False, kind="structural")
    with pytest.raises(GraphInputError, match="kind"):
        Graph.from_array(_sym(), NAMES, directed=False, kind="anatomical")


def test_coords_give_distance_in_metres():
    coords = np.arange(36, dtype=float).reshape(12, 3) * 10
    g = _from(_sym(), coords=coords, coord_units="mm")
    expected = np.linalg.norm(coords[0] - coords[1]) / 1000
    assert g.distance[0, 1] == pytest.approx(expected)
    assert g.nodes[1].pos == pytest.approx(tuple(coords[1] / 1000))


def test_coords_rules():
    coords = np.arange(36, dtype=float).reshape(12, 3)
    with pytest.raises(GraphInputError, match="coord_units"):
        _from(_sym(), coords=coords)
    with pytest.raises(GraphInputError, match="coords is None"):
        _from(_sym(), coord_units="mm")
    with pytest.raises(GraphInputError, match="coord_units must be"):
        _from(_sym(), coords=coords, coord_units="cm")
    same = coords.copy()
    same[1] = same[0]
    with pytest.raises(GraphInputError, match="same position"):
        _from(_sym(), coords=same, coord_units="mm")
    nodes = [ChannelMeta(name, pos=(i, 0, 0) if i else None) for i, name in enumerate(NAMES)]
    with pytest.raises(GraphInputError, match="Only some nodes"):
        _from(_sym(), nodes=nodes)


def test_few_nodes_warning():
    w = np.ones((5, 5)) - np.eye(5)
    with pytest.warns(DirconnWarning, match="5 nodes"):
        Graph.from_array(w, NAMES[:5], directed=False, kind="structural")


def test_sensor_warning_only_for_functional():
    nodes = [ChannelMeta(name, node_kind="sensor") for name in NAMES]
    with pytest.warns(DirconnWarning, match="Volume conduction"):
        Graph.from_array(_sym(), NAMES, directed=False, kind="functional", nodes=nodes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Graph.from_array(_sym(), NAMES, directed=False, kind="structural", nodes=nodes)


# ---------------------------------------------------------------------- threshold


@pytest.mark.parametrize("directed", [False, True])
def test_threshold_edge_count(directed):
    rng = np.random.default_rng(1)
    w = rng.random((12, 12)) * (1 - np.eye(12))
    g = _from(w if directed else _sym(1), directed=directed)
    for density in density_grid():
        out = threshold(g, density=density)
        k = max(1, int(np.floor(density * g.possible_edges + 0.5)))
        assert out.n_edges == k
        assert out.is_binary
        assert out.provenance.history[-1]["achieved_density"] == pytest.approx(k / g.possible_edges)


def test_threshold_ties_are_row_major_and_nested():
    w = np.ones((12, 12)) - np.eye(12)  # every weight is equal
    g = _from(w)
    previous: set[tuple[int, int]] = set()
    for density in density_grid():
        out = threshold(g, density=density)
        edges = set(zip(*np.nonzero(np.triu(out.weights, 1)), strict=True))
        assert previous <= edges
        previous = edges
    first = threshold(g, density=0.05)
    rows, cols = np.nonzero(np.triu(first.weights, 1))
    # k = 3 of the 66 pairs: the first three in row-major order
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 1), (0, 2), (0, 3)]


def test_threshold_keeps_weights_and_does_not_modify_input():
    g = _from(_sym(2))
    before = g.weights.copy()
    out = threshold(g, density=0.2, binarize=False)
    assert np.array_equal(g.weights, before)
    kept = out.weights[out.weights > 0]
    assert set(kept.tolist()) <= set(before[before > 0].tolist())
    assert kept.min() >= np.sort(before[np.triu_indices(12, 1)])[::-1][out.n_edges - 1]


def test_threshold_too_few_edges_warns():
    w = np.zeros((12, 12))
    w[0, 1] = w[1, 0] = 1
    with pytest.warns(DirconnWarning, match="keeps all"):
        out = threshold(_from(w), density=0.5)
    assert out.n_edges == 1


def test_threshold_absolute_and_errors():
    g = _from(_sym(3))
    out = threshold(g, absolute=0.5, binarize=False)
    assert np.all((out.weights == 0) | (out.weights >= 0.5))
    with pytest.raises(GraphInputError, match="not both"):
        threshold(g, density=0.1, absolute=0.5)
    with pytest.raises(GraphInputError, match="not both"):
        threshold(g)
    with pytest.raises(GraphInputError, match="density"):
        threshold(g, density=1.5)
    with pytest.raises(GraphInputError, match="absolute"):
        threshold(g, absolute=0.0)


def test_threshold_does_not_repeat_entry_warnings():
    nodes = [ChannelMeta(name, node_kind="sensor") for name in NAMES]
    with pytest.warns(DirconnWarning):
        g = Graph.from_array(_sym(), NAMES, directed=False, kind="functional", nodes=nodes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        threshold(g, density=0.2)


def test_density_grid():
    assert density_grid() == (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
    assert density_grid(0.1, 0.1, 0.05) == (0.1,)
    with pytest.raises(GraphInputError, match="divide"):
        density_grid(0.05, 0.3, 0.07)
    with pytest.raises(GraphInputError):
        density_grid(0.0, 0.3, 0.05)
