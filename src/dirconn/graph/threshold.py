"""Thresholding: keep the strongest edges of a graph."""

from __future__ import annotations

import math
import warnings

import numpy as np

from dirconn.data.exceptions import DirconnWarning
from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError

DEFAULT_DENSITIES: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
"""The output of :func:`density_grid` with its default arguments."""


def threshold(
    graph: Graph,
    *,
    density: float | None = None,
    absolute: float | None = None,
    binarize: bool = True,
) -> Graph:
    """Keep the strongest edges of a graph and remove the other edges.

    Parameters
    ----------
    graph : Graph
        The graph to threshold. No default.
    density : float, optional
        Target density in (0, 1]. Default None. Give ``density`` or ``absolute``, not both.
    absolute : float, optional
        Keep the edges with a weight of ``absolute`` or more. Default None. Must be finite and
        more than 0. Give ``density`` or ``absolute``, not both.
    binarize : bool
        If True, every kept edge gets a weight of 1. If False, kept edges keep their weight.
        Default True.

    Input constraints
    -----------------
    - Exactly one of ``density`` and ``absolute`` is given.
    - ``density`` is in (0, 1].
    - ``absolute`` is finite and more than 0.

    Behavior
    --------
    - Candidate edges are the edges with a weight more than 0. In an undirected graph, the
      candidate edges are the pairs ``i < j``. In a directed graph, they are all pairs
      ``i != j``.
    - With ``density``, the function keeps ``k = floor(density * M + 0.5)`` edges, and at least
      1 edge. ``M`` is :attr:`Graph.possible_edges`.
    - The function sorts the candidate edges by weight, largest first. If two weights are
      equal, the edge with the smaller ``(i, j)`` in row-major order comes first. The function
      keeps the first ``k`` edges. Because the order does not depend on ``density``, the edge
      set at a lower density is a subset of the edge set at a higher density.
    - If there are fewer than ``k`` candidate edges, the function keeps all of them and issues
      a :class:`~dirconn.DirconnWarning`.
    - The function records the target density, the achieved density, ``absolute`` and
      ``binarize`` in the provenance (step ``"op": "threshold"``).
    - The function does not issue the entry warnings of :class:`Graph` again.
    - The result does not depend on a random seed. It supports all graph types.

    Returns
    -------
    Graph
        A new graph. ``graph`` is not modified.

    Raises
    ------
    GraphInputError
        If both or neither of ``density`` and ``absolute`` are given; if ``density`` is not in
        (0, 1]; if ``absolute`` is not finite or not more than 0.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, threshold
    >>> rng = np.random.default_rng(0)
    >>> w = rng.random((12, 12)); w = (w + w.T) / 2
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(12)], directed=False,
    ...                      kind="structural")  # doctest: +SKIP
    >>> threshold(g, density=0.2).n_edges  # doctest: +SKIP
    13
    """
    if (density is None) == (absolute is None):
        raise GraphInputError("Give density or absolute, not both and not neither.")
    rows, cols = _candidate_index(graph)
    values = graph.weights[rows, cols]
    present = values > 0
    rows, cols, values = rows[present], cols[present], values[present]
    if density is not None:
        if not (isinstance(density, (int, float)) and 0 < density <= 1):
            raise GraphInputError(f"density must be in (0, 1], got {density!r}.")
        k = max(1, math.floor(density * graph.possible_edges + 0.5))
        # stable sort on -weight keeps row-major order among equal weights
        order = np.argsort(-values, kind="stable")
        if values.size < k:
            warnings.warn(
                f"The graph has {values.size} edges with a weight more than 0, fewer than the "
                f"{k} edges that density {density} needs. The function keeps all of them.",
                DirconnWarning,
                stacklevel=2,
            )
        keep = order[:k]
    else:
        if not (isinstance(absolute, (int, float)) and math.isfinite(absolute) and absolute > 0):
            raise GraphInputError(f"absolute must be finite and more than 0, got {absolute!r}.")
        keep = np.flatnonzero(values >= absolute)
    weights = np.zeros_like(graph.weights)
    kept = 1.0 if binarize else values[keep]
    weights[rows[keep], cols[keep]] = kept
    if not graph.directed:
        weights[cols[keep], rows[keep]] = kept
    n_kept = int(keep.size)
    step = {
        "op": "threshold",
        "density": None if density is None else float(density),
        "absolute": None if absolute is None else float(absolute),
        "achieved_density": n_kept / graph.possible_edges,
        "binarize": bool(binarize),
    }
    return graph._derive(weights, step)


def density_grid(start: float = 0.05, stop: float = 0.30, step: float = 0.05) -> tuple[float, ...]:
    """Return an evenly spaced grid of densities from ``start`` to ``stop``, both included.

    Parameters
    ----------
    start : float
        First density. Default 0.05. Must be in (0, 1].
    stop : float
        Last density. Default 0.30. Must be in [``start``, 1].
    step : float
        Distance between two densities. Default 0.05. Must be more than 0, and
        ``(stop - start) / step`` must be an integer within 1e-9.

    Input constraints
    -----------------
    - ``0 < start <= stop <= 1`` and ``step > 0``.

    Behavior
    --------
    - The function rounds every density to 10 decimals, so that ``0.1 + 0.05`` gives ``0.15``.
    - The output is in ascending order. It does not depend on a random seed.

    Returns
    -------
    tuple of float
        The densities. With the defaults: ``(0.05, 0.1, 0.15, 0.2, 0.25, 0.3)``.

    Raises
    ------
    GraphInputError
        If a constraint in "Input constraints" is not met, or if ``step`` does not divide
        ``stop - start``.

    Examples
    --------
    >>> from dirconn.graph import density_grid
    >>> density_grid()
    (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
    """
    if not (0 < start <= stop <= 1) or not step > 0:
        raise GraphInputError(
            f"density_grid needs 0 < start <= stop <= 1 and step > 0, got start={start}, "
            f"stop={stop}, step={step}."
        )
    count = (stop - start) / step
    if abs(count - round(count)) > 1e-9:
        raise GraphInputError(
            f"step={step} does not divide stop - start = {stop - start:.10g}. Choose a step that "
            "gives an integer number of intervals."
        )
    return tuple(round(start + i * step, 10) for i in range(int(round(count)) + 1))


def _candidate_index(graph: Graph) -> tuple[np.ndarray, np.ndarray]:
    """Return the row and column of every candidate edge in row-major order."""
    n = graph.n_nodes
    if graph.directed:
        mask = ~np.eye(n, dtype=bool)
    else:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    rows, cols = np.nonzero(mask)
    return rows, cols
