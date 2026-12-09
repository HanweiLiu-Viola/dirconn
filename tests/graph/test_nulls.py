"""Degree null model: degree preservation, swap constraints, weights, edge cases, streams."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dirconn.graph import (
    Graph,
    GraphInputError,
    NullModelError,
    null_replicate,
    null_rng,
)
from dirconn.graph.nulls import _swap_directed, _swap_undirected, pilot_rng

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")


def _graph(w, directed=False):
    names = [f"n{i:02d}" for i in range(len(w))]
    return Graph.from_array(np.asarray(w, dtype=float), names, directed=directed, kind="structural")


def _ring_lattice(n, k):
    w = np.zeros((n, n))
    for i in range(n):
        for step in range(1, k // 2 + 1):
            w[i, (i + step) % n] = w[(i + step) % n, i] = 1
    return w


def _erdos_renyi(n, p, seed, directed=False):
    rng = np.random.default_rng(seed)
    a = (rng.random((n, n)) < p).astype(float)
    np.fill_diagonal(a, 0)
    if not directed:
        a = np.triu(a, 1)
        a = a + a.T
    return a


def _hub_directed(n, seed):
    a = _erdos_renyi(n, 0.08, seed, directed=True)
    a[0, 1:] = 1  # node 0 drives every other node
    a[1:6, 0] = 1
    return a


def _fixed_density(n, density, seed):
    rng = np.random.default_rng(seed)
    rows, cols = np.triu_indices(n, 1)
    k = int(round(density * rows.size))
    pick = rng.choice(rows.size, size=k, replace=False)
    a = np.zeros((n, n))
    a[rows[pick], cols[pick]] = 1
    return a + a.T


def _heavy_tailed(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.pareto(2.0, n) + 1.0
    p = np.minimum(1.0, np.outer(a, a) / a.sum() * 1.5)
    upper = np.triu(rng.random((n, n)) < p, 1).astype(float)
    return upper + upper.T


FAMILIES = {
    "erdos_renyi": lambda seed: (_erdos_renyi(30, 0.15, seed), False),
    "ring_lattice": lambda seed: (_ring_lattice(30, 6), False),
    "hub_directed": lambda seed: (_hub_directed(30, seed), True),
    "density_030": lambda seed: (_fixed_density(30, 0.30, seed), False),
    "heavy_tailed": lambda seed: (_heavy_tailed(40, seed), False),
}


# ---------------------------------------------------------------------- degree preservation (6.9.1)


@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize("seed", range(10))
def test_degrees_are_kept_exactly(family, seed):
    w, directed = FAMILIES[family](seed)
    g = _graph(w, directed)
    rep = null_replicate(g, rng=np.random.default_rng(seed), n_swaps_per_edge=10)
    a, b = g.weights > 0, rep.graph.weights > 0
    np.testing.assert_array_equal(a.sum(axis=0), b.sum(axis=0))  # in-degree (degree)
    np.testing.assert_array_equal(a.sum(axis=1), b.sum(axis=1))  # out-degree
    assert not np.any(np.diag(rep.graph.weights))  # no self-loops
    assert set(np.unique(rep.graph.weights)) <= {0.0, 1.0}  # no multiple edges
    if not directed:
        np.testing.assert_array_equal(rep.graph.weights, rep.graph.weights.T)
    assert rep.graph.n_edges == g.n_edges
    assert rep.successful > 0
    assert rep.graph.directed == directed


# ---------------------------------------------------------------------- swap constraints (T2)


def _edge_list(w, directed):
    src, dst = np.nonzero(np.triu(w > 0, 1) if not directed else w > 0)
    return src.tolist(), dst.tolist()


def _adjacency(n, src, dst, directed):
    adj = bytearray(n * n)
    for a, b in zip(src, dst, strict=True):
        adj[a * n + b] = 1
        if not directed:
            adj[b * n + a] = 1
    return adj


def _edge_set(src, dst, directed):
    if directed:
        return set(zip(src, dst, strict=True))
    return {frozenset(e) for e in zip(src, dst, strict=True)}


@pytest.mark.parametrize("directed", [False, True])
def test_every_accepted_swap_changes_the_edge_set_and_every_rejection_breaks_a_rule(directed):
    n = 12
    w = _erdos_renyi(n, 0.3, 3, directed=directed)
    src, dst = _edge_list(w, directed)
    m = len(src)
    rng = np.random.default_rng(0)
    accepted = rejected = 0
    for _ in range(3000):
        e1 = int(rng.integers(m))
        e2 = int(rng.integers(m - 1))
        e2 += e2 >= e1
        before = _edge_set(src, dst, directed)
        adj = _adjacency(n, src, dst, directed)
        if directed:
            a, b, c, d = src[e1], dst[e1], src[e2], dst[e2]
            ok, s2, d2 = _swap_directed(n, list(src), list(dst), [e1], [e2], adj)
            rule_broken = a == c or b == d or a == d or c == b or adj[a * n + d] or adj[c * n + b]
        else:
            flip = int(rng.integers(2))
            u, v = src[e1], dst[e1]
            x, y = (dst[e2], src[e2]) if flip else (src[e2], dst[e2])
            ok, s2, d2 = _swap_undirected(n, list(src), list(dst), [e1], [e2], [flip], adj)
            rule_broken = len({u, v, x, y}) < 4 or adj[u * n + x] or adj[v * n + y]
        after = _edge_set(s2, d2, directed)
        if ok:
            accepted += 1
            assert not rule_broken
            assert len(before - after) == 2 and len(after - before) == 2
            src, dst = s2, d2
        else:
            rejected += 1
            assert rule_broken
            assert after == before
    assert accepted > 100 and rejected > 100


@pytest.mark.parametrize("directed", [False, True])
def test_one_accepted_swap_gives_an_overlap_of_m_minus_2_over_m(directed):
    n = 12
    w = _erdos_renyi(n, 0.3, 5, directed=directed)
    g = _graph(w, directed)
    m = g.n_edges
    for seed in range(200):
        rep = null_replicate(g, rng=np.random.default_rng(seed), n_swaps_per_edge=1)
        assert rep.overlap_observed >= (m - 2 * rep.successful) / m - 1e-12
    # run single attempts until exactly one is accepted
    src, dst = _edge_list(w, directed)
    adj = _adjacency(n, src, dst, directed)
    for e2 in range(1, m):
        if directed:
            ok, s2, d2 = _swap_directed(n, list(src), list(dst), [0], [e2], bytearray(adj))
        else:
            ok, s2, d2 = _swap_undirected(n, list(src), list(dst), [0], [e2], [0], bytearray(adj))
        if ok:
            shared = len(_edge_set(src, dst, directed) & _edge_set(s2, d2, directed))
            assert shared / m == pytest.approx((m - 2) / m)
            return
    pytest.fail("no accepted single swap found")


# ---------------------------------------------------------------------- weights (6.9.2, T5)


def _weighted(n, seed, directed):
    rng = np.random.default_rng(seed)
    w = _erdos_renyi(n, 0.25, seed, directed=directed) * rng.random((n, n))
    if not directed:
        w = np.triu(w, 1)
        w = w + w.T
    return w


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_the_weight_multiset_is_kept_exactly(directed, seed):
    g = _graph(_weighted(25, seed, directed), directed)
    rep = null_replicate(g, rng=np.random.default_rng(seed))
    before = np.sort(g.weights[g.weights > 0])
    after = np.sort(rep.graph.weights[rep.graph.weights > 0])
    np.testing.assert_array_equal(before, after)
    assert rep.successful > 0
    assert math.isfinite(rep.strength_mre_in)


@pytest.mark.parametrize("seed", range(5))
def test_directed_weights_follow_the_source_node(seed):
    g = _graph(_weighted(25, seed, True), True)
    rep = null_replicate(g, rng=np.random.default_rng(seed))
    for i in range(g.n_nodes):
        row_before = np.sort(g.weights[i][g.weights[i] > 0])
        row_after = np.sort(rep.graph.weights[i][rep.graph.weights[i] > 0])
        np.testing.assert_array_equal(row_before, row_after)  # out-weights of each node
    assert rep.strength_mre_out <= 1e-12  # 0 up to floating-point rounding
    assert rep.strength_mre_in > 0  # in-strengths are not kept


def test_undirected_weighted_reports_one_strength_error():
    g = _graph(_weighted(25, 1, False))
    rep = null_replicate(g, rng=np.random.default_rng(1))
    assert rep.strength_mre_in == rep.strength_mre_out > 0
    assert math.isnan(rep.reciprocity)


def test_binary_graph_has_no_strength_error_and_directed_reports_reciprocity():
    g = _graph(_erdos_renyi(20, 0.2, 1, directed=True), True)
    rep = null_replicate(g, rng=np.random.default_rng(0))
    assert math.isnan(rep.strength_mre_in) and math.isnan(rep.strength_mre_out)
    a = rep.graph.weights > 0
    assert rep.reciprocity == pytest.approx(np.count_nonzero(a & a.T) / np.count_nonzero(a))


# ---------------------------------------------------------------------- attempts (T3)


@pytest.mark.parametrize("level", [1, 3, 10])
def test_attempted_swaps_are_n_swaps_per_edge_times_edges(level):
    g = _graph(_ring_lattice(20, 4))
    rep = null_replicate(g, rng=np.random.default_rng(0), n_swaps_per_edge=level)
    assert rep.attempted == level * g.n_edges
    assert rep.acceptance_rate == rep.successful / rep.attempted
    step = rep.graph.provenance.history[-1]
    assert step == {
        "op": "null",
        "null": "degree",
        "n_swaps_per_edge": level,
        "attempted": rep.attempted,
        "successful": rep.successful,
    }


# ---------------------------------------------------------------------- edge cases (T6)


def test_graph_without_edges_returns_a_copy_with_nan_diagnostics():
    g = _graph(np.zeros((12, 12)))
    rep = null_replicate(g, rng=np.random.default_rng(0))
    assert rep.attempted == rep.successful == 0
    assert math.isnan(rep.acceptance_rate) and math.isnan(rep.overlap_observed)
    assert math.isnan(rep.reciprocity)
    np.testing.assert_array_equal(rep.graph.weights, g.weights)


def test_graph_with_one_edge_attempts_nothing():
    w = np.zeros((12, 12))
    w[0, 1] = w[1, 0] = 1
    rep = null_replicate(_graph(w), rng=np.random.default_rng(0))
    assert rep.attempted == 0 and math.isnan(rep.acceptance_rate)
    assert rep.overlap_observed == 1.0


@pytest.mark.parametrize("kind", ["star", "complete"])
def test_graph_where_every_swap_is_rejected(kind):
    n = 12
    if kind == "star":
        w = np.zeros((n, n))
        w[0, 1:] = w[1:, 0] = 1
    else:
        w = np.ones((n, n)) - np.eye(n)
    g = _graph(w)
    rep = null_replicate(g, rng=np.random.default_rng(0))
    assert rep.attempted == 10 * g.n_edges
    assert rep.successful == 0 and rep.acceptance_rate == 0.0
    assert rep.overlap_observed == 1.0
    np.testing.assert_array_equal(rep.graph.weights, g.weights)


# ---------------------------------------------------------------------- arguments


@pytest.mark.parametrize("null", ["strength", "geometry"])
def test_later_null_models_raise(null):
    g = _graph(_ring_lattice(12, 4))
    with pytest.raises(NullModelError, match="stage G"):
        null_replicate(g, null=null, rng=np.random.default_rng(0))


def test_unknown_null_model_raises():
    with pytest.raises(NullModelError, match="null must be one of"):
        null_replicate(_graph(_ring_lattice(12, 4)), null="random", rng=np.random.default_rng(0))


@pytest.mark.parametrize("bad", [0, -1, True, 2.0])
def test_n_swaps_per_edge_must_be_a_positive_integer(bad):
    with pytest.raises(GraphInputError, match="n_swaps_per_edge"):
        null_replicate(
            _graph(_ring_lattice(12, 4)), rng=np.random.default_rng(0), n_swaps_per_edge=bad
        )


def test_rng_must_be_a_generator():
    with pytest.raises(GraphInputError, match="numpy.random.Generator"):
        null_replicate(_graph(_ring_lattice(12, 4)), rng=0)


def test_input_graph_is_not_modified_and_same_state_gives_same_replicate():
    g = _graph(_ring_lattice(16, 4))
    before = g.weights.copy()
    a = null_replicate(g, rng=np.random.default_rng(4))
    b = null_replicate(g, rng=np.random.default_rng(4))
    np.testing.assert_array_equal(g.weights, before)
    np.testing.assert_array_equal(a.graph.weights, b.graph.weights)


# ---------------------------------------------------------------------- streams (T9)


def test_null_rng_streams_are_reproducible_and_separate():
    draw = lambda rng: rng.integers(2**32, size=4).tolist()  # noqa: E731
    assert draw(null_rng(3, 5, 0.1)) == draw(null_rng(3, 5, 0.1))
    assert draw(null_rng(3, 5, 0.1)) != draw(null_rng(3, 5, 0.15))
    assert draw(null_rng(3, 5, 0.1)) != draw(null_rng(3, 6, 0.1))
    assert draw(null_rng(3, 5, 0.1)) != draw(pilot_rng(3, 5, 0, 0.1))


@pytest.mark.parametrize(
    ("seed", "replicate", "density"),
    [(-1, 0, 0.1), (0, -1, 0.1), (0, 0, 0.0), (0, 0, 1.5), (True, 0, 0.1), (0, 0, "0.1")],
)
def test_null_rng_arguments(seed, replicate, density):
    with pytest.raises(GraphInputError):
        null_rng(seed, replicate, density)
