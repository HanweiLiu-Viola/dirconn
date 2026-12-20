"""Node-level metrics on the thresholded graphs of a density grid."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError
from dirconn.graph.metrics import metric_definition, node_metrics
from dirconn.graph.testing import _check_grid
from dirconn.graph.threshold import threshold

NODE_COLUMNS: tuple[str, ...] = ("node", "metric", "definition", "density", "value", "status")
"""Columns of :func:`node_metrics_by_density` and of the ``nodes.tsv`` file."""


def node_metrics_by_density(
    graph: Graph,
    metrics: Sequence[str],
    *,
    densities: Sequence[float] | None = None,
    binarize: bool = True,
    normalize: str = "max",
    length: str = "inverse",
    seed: int | None = None,
    communities: Sequence[str | int | float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute node-level metrics on the thresholded graph at each density.

    The thresholded graphs are the observed graphs of :func:`graph_test` with the same
    ``densities`` and ``binarize``. Node-level metrics have no p-value.

    Parameters
    ----------
    graph : Graph
        The graph before thresholding. No default.
    metrics : sequence of str
        Names of node-level metrics, as in :func:`node_metrics`. No default.
    densities : sequence of float, optional
        Density grid. Default None: :func:`density_grid`. The same rules as in
        :func:`graph_test`: at least 2 values, strictly increasing, each in (0, 1].
    binarize : bool
        As in :func:`threshold`. Default True.
    normalize, length : str
        As in :func:`node_metrics`. Defaults ``"max"`` and ``"inverse"``.
    seed : int, optional
        Louvain seed for ``"modularity"``, as in :func:`node_metrics`. Default None. Give the
        ``seed`` of :func:`graph_test` to get the partition of its observed graphs.
    communities : sequence of str or int, optional
        Fixed community label of each node, as in :func:`node_metrics`. Default None. Required
        for ``"participation_coefficient"``; the same partition applies at every density.

    Input constraints
    -----------------
    - Every name in ``metrics`` must support the thresholded graph (see :func:`list_metrics`).
      With ``binarize=True`` the thresholded graph is binary, so ``"strength"`` raises an error.

    Behavior
    --------
    - The function does not modify ``graph``.
    - For each density ``d``, it calls :func:`node_metrics` on
      ``threshold(graph, density=d, binarize=binarize)``.
    - ``definition`` is :func:`metric_definition` of the output name on the thresholded graph.
      A directed graph gives ``in_degree`` and ``out_degree``, never ``degree``.
    - The rows are in the order of the densities, then in the order of :func:`node_metrics`.
    - A warning of :func:`threshold` (fewer edges than a density needs) is not suppressed.

    Returns
    -------
    pandas.DataFrame
        Columns of :data:`NODE_COLUMNS`: ``node`` (str), ``metric`` (str), ``definition``
        (str), ``density`` (float), ``value`` (float), ``status`` (str). ``DataFrame.attrs``
        holds ``densities``, ``binarize``, ``normalize``, ``length`` and ``seed``, and
        ``communities`` (as in :func:`node_metrics`) if ``communities`` is given.

    Raises
    ------
    GraphInputError
        If ``graph`` is not a :class:`Graph`, ``densities`` or ``binarize`` is not valid, or
        :func:`node_metrics` raises it.
    GraphMetricError
        If :func:`node_metrics` raises it.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, node_metrics_by_density
    >>> rng = np.random.default_rng(0)
    >>> w = rng.uniform(size=(12, 12))
    >>> w = np.triu(w, 1) + np.triu(w, 1).T
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(12)], directed=False, kind="structural")
    >>> table = node_metrics_by_density(g, ["degree"], densities=[0.2, 0.4])
    >>> table.groupby("density")["value"].sum().tolist()
    [26.0, 52.0]
    """
    if not isinstance(graph, Graph):
        raise GraphInputError(f"graph must be a Graph, got {type(graph).__name__}.")
    grid = _check_grid(densities)
    if not isinstance(binarize, (bool, np.bool_)):
        raise GraphInputError(f"binarize must be True or False, got {binarize!r}.")
    frames = []
    for d in grid:
        g = threshold(graph, density=d, binarize=bool(binarize))
        frame = node_metrics(
            g, metrics, normalize=normalize, length=length, seed=seed, communities=communities
        )
        frame["definition"] = [
            metric_definition(m, directed=g.directed, weighted=not g.is_binary)
            for m in frame["metric"]
        ]
        frame["density"] = d
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)[list(NODE_COLUMNS)]
    table.attrs.update(
        {
            "densities": list(grid),
            "binarize": bool(binarize),
            "normalize": normalize,
            "length": length,
            "seed": seed,
        }
    )
    if "communities" in frame.attrs:
        table.attrs["communities"] = frame.attrs["communities"]
    return table
