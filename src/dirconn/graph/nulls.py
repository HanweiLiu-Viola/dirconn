"""Null models for graph tests: the degree-preserving edge-swap model.

The rules are T2, T3, T5, T6 and T9 of ``docs/decisions/0008-graph-analysis.md``. The terms
(null model, null replicate, edge swap, edge overlap) are defined in ``docs/glossary.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError, NullModelError

NULL_MODELS: tuple[str, ...] = ("degree",)
"""Null models that this version supports."""

LATER_NULL_MODELS: dict[str, str] = {"strength": "G4", "geometry": "G5"}
"""Null models of later stages of the graph plan, and their stage."""

NULL_KEY = 0x4E554C4C
"""First element of the spawn key of a main null replicate (ASCII ``NULL``)."""

PILOT_KEY = 0x50494C54
"""First element of the spawn key of a pilot replicate (ASCII ``PILT``)."""

DENSITY_KEY_SCALE = 10**6
"""A density ``d`` enters a spawn key as ``round(d * DENSITY_KEY_SCALE)``."""


@dataclass(frozen=True)
class NullReplicate:
    """One null replicate and its diagnostics.

    Attributes
    ----------
    graph : Graph
        The replicate. It has the nodes, the type (directed or not) and the kind of the input
        graph, and one more provenance step (``"op": "null"``).
    attempted : int
        Number of attempted edge swaps: ``n_swaps_per_edge * n_edges`` if the input graph has 2
        or more edges, else 0.
    successful : int
        Number of accepted edge swaps. Every accepted swap changes the edge set.
    acceptance_rate : float
        ``successful / attempted``; NaN if ``attempted`` is 0.
    overlap_observed : float
        Edge overlap: the number of edges that the replicate shares with the input graph,
        divided by the number of edges of the input graph; NaN if the input graph has no edges.
    strength_mre_in : float
        Mean relative error of the in-strengths over the nodes with an in-strength more than 0
        in the input graph. NaN for a binary graph. For an undirected graph it is the error of
        the strengths, and it equals ``strength_mre_out``.
    strength_mre_out : float
        The same for the out-strengths. It is 0 (up to floating-point rounding) for a directed
        graph: the weight of an edge follows its source node.
    reciprocity : float
        For a directed graph, the number of edges ``i -> j`` for which ``j -> i`` is also an
        edge, divided by the number of edges. NaN for an undirected graph or a graph without
        edges.
    """

    graph: Graph
    attempted: int
    successful: int
    acceptance_rate: float
    overlap_observed: float
    strength_mre_in: float
    strength_mre_out: float
    reciprocity: float


def null_replicate(
    graph: Graph,
    *,
    null: str = "degree",
    rng: np.random.Generator,
    n_swaps_per_edge: int = 10,
) -> NullReplicate:
    """Make one null replicate of a graph with degree-preserving edge swaps.

    Parameters
    ----------
    graph : Graph
        The graph to randomize. No default. Any type: binary or weighted, directed or
        undirected.
    null : {"degree"}
        The null model. Default ``"degree"``.
    rng : numpy.random.Generator
        The random generator. No default. :func:`null_rng` gives the generator that
        :func:`~dirconn.graph.graph_test` uses for a replicate and a density.
    n_swaps_per_edge : int
        Number of swap **attempts** per edge. Default 10. Rejected attempts count.

    Input constraints
    -----------------
    - ``null`` is ``"degree"``.
    - ``rng`` is a :class:`numpy.random.Generator`.
    - ``n_swaps_per_edge`` is an integer of 1 or more.

    Behavior
    --------
    - The function attempts ``n_swaps_per_edge * n_edges`` swaps if the graph has 2 or more
      edges. With fewer edges it attempts no swap and returns a copy.
    - Undirected graph: an attempt selects two different edges ``{u, v}`` and ``{x, y}``
      uniformly, uses ``(y, x)`` for the second edge with probability 1/2, and replaces the two
      edges with ``{u, x}`` and ``{v, y}``. It is accepted only if ``u, v, x, y`` are four
      different nodes and the two new edges are not present.
    - Directed graph: an attempt selects two different edges ``a -> b`` and ``c -> d``
      uniformly and replaces them with ``a -> d`` and ``c -> b``. It is accepted only if
      ``a != c``, ``b != d``, ``a != d``, ``c != b`` and the two new edges are not present.
    - An accepted swap removes 2 edges and adds 2 edges that were not present, so the edge set
      changes. The degrees (in-degrees and out-degrees of a directed graph) stay exactly the
      same. There are no self-loops and no multiple edges.
    - A weight moves with its edge, so the weight multiset stays exactly the same. In an
      undirected graph, ``{u, x}`` gets the weight of ``{u, v}`` and ``{v, y}`` gets the weight
      of ``{x, y}``; the strengths are not kept. In a directed graph, ``a -> d`` gets the weight
      of ``a -> b`` and ``c -> b`` gets the weight of ``c -> d``: the weight follows the source
      node, so the out-strengths stay exactly the same and the in-strengths are not kept. The
      directed weighted model is therefore not symmetric: reversing all edges gives a different
      null model, and a statistic that depends only on the out-strengths has no variance in it.
    - The directed two-edge swap cannot reverse a directed 3-cycle, so it does not reach every
      graph with the same in-degrees and out-degrees.
    - The function does not need networkx.
    - The same generator state gives the same replicate.

    Returns
    -------
    NullReplicate
        The replicate and its diagnostics. ``graph`` is not modified.

    Raises
    ------
    NullModelError
        If ``null`` is not ``"degree"``. ``"strength"`` and ``"geometry"`` come in later stages.
    GraphInputError
        If ``rng`` is not a generator or ``n_swaps_per_edge`` is not an integer of 1 or more.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, null_replicate
    >>> w = np.zeros((10, 10))
    >>> for i in range(10):
    ...     w[i, (i + 1) % 10] = w[(i + 1) % 10, i] = 1.0
    ...     w[i, (i + 2) % 10] = w[(i + 2) % 10, i] = 1.0
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(10)], directed=False, kind="structural")
    >>> rep = null_replicate(g, rng=np.random.default_rng(0))
    >>> rep.attempted, bool(np.array_equal(rep.graph.weights.sum(0), w.sum(0)))
    (200, True)
    """
    check_null(null)
    if not isinstance(rng, np.random.Generator):
        raise GraphInputError(
            f"rng must be a numpy.random.Generator, got {type(rng).__name__}. Use "
            "numpy.random.default_rng(seed) or dirconn.graph.null_rng(seed, replicate, density)."
        )
    n_swaps = check_count(n_swaps_per_edge, "n_swaps_per_edge")
    n = graph.n_nodes
    weights = graph.weights
    if graph.directed:
        src, dst = np.nonzero(weights > 0)
    else:
        src, dst = np.nonzero(np.triu(weights > 0, k=1))
    values = weights[src, dst]
    m = int(src.size)
    original = bytearray(n * n)
    for a, b in zip(src.tolist(), dst.tolist(), strict=True):
        original[a * n + b] = 1
        if not graph.directed:
            original[b * n + a] = 1
    attempted = n_swaps * m if m >= 2 else 0
    if attempted:
        first = rng.integers(0, m, size=attempted)
        second = rng.integers(0, m - 1, size=attempted)
        second += second >= first
        if graph.directed:
            successful, src_l, dst_l = _swap_directed(
                n, src.tolist(), dst.tolist(), first.tolist(), second.tolist(), original
            )
        else:
            flips = rng.integers(0, 2, size=attempted)
            successful, src_l, dst_l = _swap_undirected(
                n,
                src.tolist(),
                dst.tolist(),
                first.tolist(),
                second.tolist(),
                flips.tolist(),
                original,
            )
        new_src = np.asarray(src_l, dtype=np.intp)
        new_dst = np.asarray(dst_l, dtype=np.intp)
    else:
        successful, new_src, new_dst = 0, src, dst
    new = np.zeros_like(weights)
    new[new_src, new_dst] = values
    if not graph.directed:
        new[new_dst, new_src] = values
    shared = sum(
        original[a * n + b] for a, b in zip(new_src.tolist(), new_dst.tolist(), strict=True)
    )
    step = {
        "op": "null",
        "null": null,
        "n_swaps_per_edge": n_swaps,
        "attempted": attempted,
        "successful": successful,
    }
    binary = bool(m == 0 or np.all(values == 1.0))
    mre_in, mre_out = _strength_errors(weights, new, graph.directed, binary)
    return NullReplicate(
        graph=graph._derive(new, step),
        attempted=attempted,
        successful=successful,
        acceptance_rate=successful / attempted if attempted else math.nan,
        overlap_observed=shared / m if m else math.nan,
        strength_mre_in=mre_in,
        strength_mre_out=mre_out,
        reciprocity=_reciprocity(new) if graph.directed and m else math.nan,
    )


def null_rng(seed: int, replicate: int, density: float) -> np.random.Generator:
    """Return the random generator of one main null replicate at one density.

    Parameters
    ----------
    seed : int
        The ``seed`` of :func:`~dirconn.graph.graph_test`. An integer of 0 or more. No default.
    replicate : int
        The replicate index ``r``, from 0. No default.
    density : float
        The density, in (0, 1]. No default.

    Input constraints
    -----------------
    - ``seed`` and ``replicate`` are integers of 0 or more.
    - ``density`` is in (0, 1].

    Behavior
    --------
    - The generator is ``default_rng(SeedSequence(seed, spawn_key=(NULL_KEY, replicate,
      round(density * 10**6))))``. Every pair (replicate, density) has its own stream, so a
      replicate does not depend on the other densities of the grid or on ``n_null``.
    - ``graph_test`` uses this generator for the edge swaps of the replicate and then draws the
      Louvain seed of the replicate from it.

    Returns
    -------
    numpy.random.Generator
        A new generator.

    Raises
    ------
    GraphInputError
        If an argument is not valid.

    Examples
    --------
    >>> from dirconn.graph import null_rng
    >>> int(null_rng(7, 0, 0.1).integers(1000)) == int(null_rng(7, 0, 0.1).integers(1000))
    True
    """
    seed = check_seed(seed)
    if isinstance(replicate, bool) or not isinstance(replicate, (int, np.integer)) or replicate < 0:
        raise GraphInputError(f"replicate must be an integer of 0 or more, got {replicate!r}.")
    return _stream(seed, (NULL_KEY, int(replicate), density_key(density)))


def pilot_rng(seed: int, level: int, index: int, density: float) -> np.random.Generator:
    """Return the random generator of one pilot replicate at one swap level and one density.

    Parameters
    ----------
    seed : int
        The ``seed`` of :func:`~dirconn.graph.graph_test`. An integer of 0 or more. No default.
    level : int
        The swap level: the value of ``n_swaps_per_edge`` of the pilot replicate (for example
        10), not its position in the list of levels. No default.
    index : int
        The pilot replicate index ``q``, from 0 to 19. No default.
    density : float
        The density, in (0, 1]. No default.

    Input constraints
    -----------------
    - ``seed``, ``level`` and ``index`` are integers of 0 or more.
    - ``density`` is in (0, 1].

    Behavior
    --------
    - The generator is ``default_rng(SeedSequence(seed, spawn_key=(PILOT_KEY, level, index,
      round(density * 10**6))))``. The key uses the value of the level, not its position, so
      adding or removing a level does not change the other levels.
    - ``graph_test`` uses this generator for the edge swaps of the pilot replicate and then
      draws the Louvain seed of the replicate from it (``int(rng.integers(2**32))``).

    Returns
    -------
    numpy.random.Generator
        A new generator.

    Raises
    ------
    GraphInputError
        If an argument is not valid.

    Examples
    --------
    >>> from dirconn.graph import pilot_rng
    >>> int(pilot_rng(7, 10, 0, 0.1).integers(1000)) == int(pilot_rng(7, 10, 0, 0.1).integers(1000))
    True
    """
    seed = check_seed(seed)
    for name, value in (("level", level), ("index", index)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise GraphInputError(f"{name} must be an integer of 0 or more, got {value!r}.")
    return _stream(seed, (PILOT_KEY, int(level), int(index), density_key(density)))


def density_key(density: float) -> int:
    """Return the integer that represents a density in a spawn key."""
    if (
        isinstance(density, bool)
        or not isinstance(density, (int, float, np.floating, np.integer))
        or not 0 < float(density) <= 1
    ):
        raise GraphInputError(f"density must be in (0, 1], got {density!r}.")
    return int(round(float(density) * DENSITY_KEY_SCALE))


def check_null(null: str) -> str:
    """Return ``null`` if it is a supported null model; raise NullModelError if not."""
    if null in NULL_MODELS:
        return null
    if null in LATER_NULL_MODELS:
        raise NullModelError(
            f"The {null!r} null model is not available in this version: it comes in stage "
            f"{LATER_NULL_MODELS[null]} of the graph plan. Use null='degree'."
        )
    raise NullModelError(f"null must be one of {NULL_MODELS}, got {null!r}.")


def check_seed(seed: int) -> int:
    """Return ``seed`` as an int if it is an integer of 0 or more; raise GraphInputError if not."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise GraphInputError(
            f"seed must be an integer of 0 or more, got {seed!r}. Give a seed to make the result "
            "reproducible."
        )
    return int(seed)


def check_count(value: int, name: str) -> int:
    """Return ``value`` as an int if it is an integer of 1 or more; raise GraphInputError if not."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise GraphInputError(f"{name} must be an integer of 1 or more, got {value!r}.")
    return int(value)


# ---------------------------------------------------------------------- internals


def _stream(seed: int, key: tuple[int, ...]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _swap_undirected(
    n: int,
    us: list[int],
    vs: list[int],
    first: list[int],
    second: list[int],
    flips: list[int],
    original: bytearray,
) -> tuple[int, list[int], list[int]]:
    adj = bytearray(original)
    successful = 0
    for e1, e2, flip in zip(first, second, flips, strict=True):
        u, v = us[e1], vs[e1]
        if flip:
            x, y = vs[e2], us[e2]
        else:
            x, y = us[e2], vs[e2]
        if u == x or u == y or v == x or v == y:
            continue
        if adj[u * n + x] or adj[v * n + y]:
            continue
        adj[u * n + v] = adj[v * n + u] = 0
        adj[x * n + y] = adj[y * n + x] = 0
        adj[u * n + x] = adj[x * n + u] = 1
        adj[v * n + y] = adj[y * n + v] = 1
        us[e1], vs[e1] = u, x
        us[e2], vs[e2] = v, y
        successful += 1
    return successful, us, vs


def _swap_directed(
    n: int,
    src: list[int],
    dst: list[int],
    first: list[int],
    second: list[int],
    original: bytearray,
) -> tuple[int, list[int], list[int]]:
    adj = bytearray(original)
    successful = 0
    for e1, e2 in zip(first, second, strict=True):
        a, b = src[e1], dst[e1]
        c, d = src[e2], dst[e2]
        if a == c or b == d or a == d or c == b:
            continue
        if adj[a * n + d] or adj[c * n + b]:
            continue
        adj[a * n + b] = 0
        adj[c * n + d] = 0
        adj[a * n + d] = 1
        adj[c * n + b] = 1
        dst[e1] = d
        dst[e2] = b
        successful += 1
    return successful, src, dst


def _relative_error(observed: np.ndarray, replicate: np.ndarray) -> float:
    present = observed > 0
    if not np.any(present):
        return math.nan
    return float(np.mean(np.abs(replicate[present] - observed[present]) / observed[present]))


def _strength_errors(
    observed: np.ndarray, replicate: np.ndarray, directed: bool, binary: bool
) -> tuple[float, float]:
    if binary:
        return math.nan, math.nan
    error_in = _relative_error(observed.sum(axis=0), replicate.sum(axis=0))
    if not directed:
        return error_in, error_in
    return error_in, _relative_error(observed.sum(axis=1), replicate.sum(axis=1))


def _reciprocity(weights: np.ndarray) -> float:
    present = weights > 0
    edges = int(np.count_nonzero(present))
    return int(np.count_nonzero(present & present.T)) / edges
