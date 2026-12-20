"""Graph metrics that depend on one graph only (no null model).

Every metric has a :class:`MetricSpec`. The definitions, the treatment of disconnected graphs
and the matching functions of the Brain Connectivity Toolbox (BCT) are listed in
``docs/decisions/0008-graph-analysis.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dirconn.graph._require import require_networkx
from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError, GraphMetricError

NORMALIZE: tuple[str, ...] = ("max", "none")
"""Allowed values of ``normalize``."""

LENGTHS: tuple[str, ...] = ("inverse", "neglog")
"""Allowed values of ``length``."""

OK = "ok"
"""Status of a valid metric value."""

_UNDIRECTED_ONLY = ("modularity", "community", "local_efficiency", "participation_coefficient")


@dataclass(frozen=True)
class MetricSpec:
    """Description of one graph metric.

    Parameters
    ----------
    name : str
        Metric name, used in the ``metrics`` argument and in the output tables.
    levels : tuple of str
        ``"graph"``, ``"node"`` or both: the levels at which the metric is available.
    supports_directed : bool
        If False, a directed graph raises :class:`GraphMetricError`.
    supports_weighted : bool
        If False, a weighted graph (a graph that is not binary) raises
        :class:`GraphMetricError`.
    requires_weighted : bool
        If True, a binary graph raises :class:`GraphMetricError`.
    requires_connected : bool
        If True, the value is invalid (``"invalid:disconnected"``) unless the graph is connected
        (undirected) or strongly connected (directed).
    uses_length : bool
        If True, the metric uses edge lengths, so ``normalize`` and ``length`` apply.
    bct_reference : str
        The matching function of the Brain Connectivity Toolbox.
    """

    name: str
    levels: tuple[str, ...]
    supports_directed: bool
    supports_weighted: bool
    requires_weighted: bool
    requires_connected: bool
    uses_length: bool
    bct_reference: str


METRICS: dict[str, MetricSpec] = {
    spec.name: spec
    for spec in (
        MetricSpec(
            "degree", ("node",), True, True, False, False, False, "degrees_und / degrees_dir"
        ),
        MetricSpec(
            "strength", ("node",), True, True, True, False, False, "strengths_und / strengths_dir"
        ),
        MetricSpec(
            "clustering",
            ("graph", "node"),
            True,
            True,
            False,
            False,
            False,
            "clustering_coef_bu / _wu / _bd / _wd",
        ),
        MetricSpec(
            "global_efficiency",
            ("graph",),
            True,
            True,
            False,
            False,
            True,
            "efficiency_bin / efficiency_wei (global)",
        ),
        MetricSpec("path_length", ("graph",), True, True, False, True, True, "charpath (lambda)"),
        MetricSpec(
            "betweenness",
            ("node",),
            True,
            True,
            False,
            False,
            True,
            "betweenness_bin / betweenness_wei",
        ),
        MetricSpec(
            "modularity",
            ("graph", "node"),
            False,
            True,
            False,
            False,
            False,
            "community_louvain (Q of the partition)",
        ),
        MetricSpec(
            "assortativity",
            ("graph",),
            True,
            False,
            False,
            False,
            False,
            "assortativity_bin (flag 0 undirected, flag 1 directed out-in)",
        ),
        MetricSpec(
            "local_efficiency",
            ("graph", "node"),
            False,
            True,
            False,
            False,
            True,
            "efficiency_bin / efficiency_wei (local=True)",
        ),
        MetricSpec(
            "participation_coefficient",
            ("node",),
            False,
            True,
            False,
            False,
            False,
            "participation_coef",
        ),
    )
}
"""Every metric, by name."""


def list_metrics() -> tuple[MetricSpec, ...]:
    """Return the :class:`MetricSpec` of every metric, in a fixed order.

    Returns
    -------
    tuple of MetricSpec
        One entry for each metric. The function has no input and modifies nothing.

    Examples
    --------
    >>> from dirconn.graph import list_metrics
    >>> [spec.name for spec in list_metrics()][:3]
    ['degree', 'strength', 'clustering']
    """
    return tuple(METRICS.values())


_SPLIT_OUTPUTS = ("in_degree", "out_degree", "in_strength", "out_strength")
"""Output names that exist in directed graphs only."""

_TYPED_OUTPUTS = (
    "clustering",
    "global_efficiency",
    "path_length",
    "betweenness",
    "modularity",
    "community",
    "local_efficiency",
    "participation_coefficient",
)
"""Output names whose formula depends on the direction and on the weights."""


def metric_definition(metric: str, *, directed: bool, weighted: bool) -> str:
    """Return the key of the formula that a metric output uses on a graph type.

    A metric name in an output of dirconn has one meaning only. The key names the formula of
    ``docs/decisions/0008-graph-analysis.md`` (rule G3-3). The function does not compute
    anything.

    Parameters
    ----------
    metric : str
        An output name of :func:`graph_metrics` or :func:`node_metrics`: ``"degree"``,
        ``"in_degree"``, ``"out_degree"``, ``"strength"``, ``"in_strength"``,
        ``"out_strength"``, ``"clustering"``, ``"global_efficiency"``, ``"path_length"``,
        ``"betweenness"``, ``"modularity"``, ``"community"``, ``"local_efficiency"``,
        ``"participation_coefficient"`` or ``"assortativity"``. No default.
    directed : bool
        True for a directed graph. No default.
    weighted : bool
        True for a weighted graph, False for a binary graph (``Graph.is_binary``). No default.

    Input constraints
    -----------------
    - ``degree`` and ``strength`` are outputs of undirected graphs; a directed graph has
      ``in_*`` and ``out_*`` instead.
    - ``strength``, ``in_strength`` and ``out_strength`` need a weighted graph.
    - ``modularity``, ``community``, ``local_efficiency`` and ``participation_coefficient``
      need an undirected graph.
    - ``assortativity`` needs a binary graph.

    Behavior
    --------
    - ``degree``, ``in_degree``, ``out_degree``, ``strength``, ``in_strength`` and
      ``out_strength``: the key is the name. Degree does not use the weights.
    - ``clustering``: ``clustering_und_bin`` (Watts and Strogatz), ``clustering_und_wei``
      (Onnela et al. 2005), ``clustering_dir_bin`` and ``clustering_dir_wei`` (Fagiolo 2007,
      "total"). Weighted formulas divide the weights by the largest weight.
    - ``assortativity``: ``assortativity_und`` (Newman 2003) or ``assortativity_dir_out_in``
      (out-degree of the source and in-degree of the target).
    - The other names: ``<name>_<und|dir>_<bin|wei>``. The settings ``normalize`` and
      ``length`` of a weighted graph are recorded next to the key, not in it.

    Returns
    -------
    str
        The key. The function modifies nothing.

    Raises
    ------
    GraphMetricError
        If ``metric`` is not an output name, or if it does not exist for the graph type.

    Examples
    --------
    >>> from dirconn.graph import metric_definition
    >>> metric_definition("clustering", directed=True, weighted=False)
    'clustering_dir_bin'
    >>> metric_definition("out_degree", directed=True, weighted=True)
    'out_degree'
    """
    directed, weighted = bool(directed), bool(weighted)
    if metric in _SPLIT_OUTPUTS:
        if not directed:
            base = metric.split("_", 1)[1]
            raise GraphMetricError(
                f"{metric!r} is an output of directed graphs only. An undirected graph has "
                f"the output {base!r}."
            )
    elif metric in ("degree", "strength"):
        if directed:
            raise GraphMetricError(
                f"A directed graph has no output {metric!r}. Use 'in_{metric}' and 'out_{metric}'."
            )
    elif metric == "assortativity":
        if weighted:
            raise GraphMetricError(
                "assortativity is defined for binary graphs only. Threshold with binarize=True."
            )
        return "assortativity_dir_out_in" if directed else "assortativity_und"
    elif metric in _TYPED_OUTPUTS:
        if directed and metric in _UNDIRECTED_ONLY:
            raise GraphMetricError(
                f"{metric!r} is defined for undirected graphs only, got a directed graph."
            )
        return f"{metric}_{'dir' if directed else 'und'}_{'wei' if weighted else 'bin'}"
    else:
        names = sorted({*_SPLIT_OUTPUTS, "degree", "strength", "assortativity", *_TYPED_OUTPUTS})
        raise GraphMetricError(f"{metric!r} is not a metric output. Use one of {names}.")
    if "strength" in metric and not weighted:
        raise GraphMetricError(
            f"{metric!r} needs a weighted graph, got a binary graph. On a binary graph, "
            "strength equals degree."
        )
    return metric


def graph_metrics(
    graph: Graph,
    metrics: Sequence[str],
    *,
    normalize: str = "max",
    length: str = "inverse",
    seed: int | None = None,
) -> pd.DataFrame:
    """Compute graph-level metrics: one value for each metric.

    Parameters
    ----------
    graph : Graph
        The graph. No default.
    metrics : sequence of str
        Names of graph-level metrics: ``"clustering"``, ``"global_efficiency"``,
        ``"local_efficiency"``, ``"path_length"``, ``"modularity"``, ``"assortativity"``.
        No default. Each name occurs once.
    normalize : {"max", "none"}
        Weight normalization before the conversion to edge lengths. Default ``"max"``: divide
        the weights by the largest weight. ``"none"``: use the weights as they are. Applies to
        ``global_efficiency``, ``local_efficiency`` and ``path_length`` of a weighted graph only.
    length : {"inverse", "neglog"}
        Conversion from weight ``w`` to edge length. Default ``"inverse"``: ``1 / w``.
        ``"neglog"``: ``-log(w)``; every weight must then be in (0, 1) after ``normalize``.
        Applies to ``global_efficiency`` and ``path_length`` of a weighted graph only. In a
        binary graph, every edge has a length of 1. ``local_efficiency`` requires ``"inverse"``
        and uses lengths ``1 / cbrt(w)`` in each neighbourhood.
    seed : int, optional
        Seed of the Louvain algorithm. Default None. Required if ``metrics`` contains
        ``"modularity"``; must then be an integer of 0 or more.

    Input constraints
    -----------------
    - Every name in ``metrics`` is a graph-level metric (see :func:`list_metrics`).
    - The graph type is supported by every requested metric.

    Behavior
    --------
    - The function does not modify ``graph``.
    - ``clustering``: the mean of the node clustering coefficients. Undirected graphs use the
      Onnela definition, directed graphs the Fagiolo "total" definition. The weights are
      divided by the largest weight first, independent of ``normalize``. A node with fewer
      than 2 neighbours has a coefficient of 0.
    - ``global_efficiency``: the mean of ``1 / d_ij`` over all ordered pairs ``i != j``, where
      ``d_ij`` is the length of the shortest path. An unreachable pair adds 0. A directed graph
      uses directed paths.
    - ``local_efficiency``: the mean over nodes of the undirected Wang et al. (2017) local
      efficiency computed by :func:`node_metrics`. Nodes with fewer than two neighbours and
      disconnected pairs within a neighbourhood contribute 0.
    - ``path_length``: the mean of ``d_ij`` over all ordered pairs ``i != j``. If the graph is
      not connected (undirected) or not strongly connected (directed), the value is NaN with
      status ``"invalid:disconnected"``. The function never uses the largest component
      instead.
    - ``modularity``: the modularity Q (resolution 1) of the partition that the Louvain
      algorithm of networkx finds with ``seed``. Same ``seed``, same result.
    - ``assortativity``: the Pearson correlation of the degrees at the two ends of the edges.
      A directed graph uses the out-degree of the source and the in-degree of the target. If a
      degree sequence has a variance of 0, the value is NaN with status
      ``"invalid:constant_degree"``.
    - If the graph has no edges, ``modularity`` and ``assortativity`` are NaN with status
      ``"invalid:no_edges"``.
    - The rows are in the order of ``metrics``.

    Returns
    -------
    pandas.DataFrame
        Columns ``metric`` (str), ``value`` (float) and ``status`` (str: ``"ok"`` or
        ``"invalid:<reason>"``). ``DataFrame.attrs`` holds ``normalize``, ``length`` and
        ``seed``. ``graph`` is not modified.

    Raises
    ------
    GraphMetricError
        If a name is not a graph-level metric; if a metric does not support the graph type
        (for example ``modularity`` on a directed graph or ``assortativity`` on a weighted
        graph); if ``length="neglog"`` and a weight is not in (0, 1) after ``normalize``.
    GraphInputError
        If ``normalize``, ``length`` or ``seed`` is not valid, or a name occurs twice.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, graph_metrics
    >>> w = np.ones((10, 10)) - np.eye(10)
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(10)], directed=False, kind="structural")
    >>> graph_metrics(g, ["clustering", "path_length"])["value"].tolist()
    [1.0, 1.0]
    """
    names = _check_request(graph, metrics, "graph", normalize, length, seed)
    cache = _Cache(graph, normalize, length)
    rows: list[dict[str, Any]] = []
    for name in names:
        value, status = _GRAPH_FUNCTIONS[name](cache, seed)
        rows.append({"metric": name, "value": float(value), "status": status})
    frame = pd.DataFrame(rows, columns=["metric", "value", "status"])
    frame.attrs.update({"normalize": normalize, "length": length, "seed": seed})
    return frame


def node_metrics(
    graph: Graph,
    metrics: Sequence[str],
    *,
    normalize: str = "max",
    length: str = "inverse",
    seed: int | None = None,
    communities: Sequence[str | int | float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute node-level metrics: one value for each node and metric.

    Parameters
    ----------
    graph : Graph
        The graph. No default.
    metrics : sequence of str
        Names of node-level metrics: ``"degree"``, ``"strength"``, ``"clustering"``,
        ``"betweenness"``, ``"modularity"``, ``"local_efficiency"`` and
        ``"participation_coefficient"``. No default. Each name occurs once.
    normalize : {"max", "none"}
        As in :func:`graph_metrics`. Default ``"max"``. Applies to ``betweenness`` and
        ``local_efficiency`` of a weighted graph only.
    length : {"inverse", "neglog"}
        As in :func:`graph_metrics`. Default ``"inverse"``. ``betweenness`` supports both
        choices on weighted graphs. ``local_efficiency`` requires ``"inverse"``.
    seed : int, optional
        As in :func:`graph_metrics`. Required if ``metrics`` contains ``"modularity"``.
    communities : sequence of str or int, optional
        Fixed community assignment in :attr:`Graph.nodes` order. Required for
        ``"participation_coefficient"`` and allowed only with that metric. Labels are integers
        (including integer-valued floats) or nonempty strings. Default None.

    Input constraints
    -----------------
    - Every name in ``metrics`` is a node-level metric (see :func:`list_metrics`).
    - ``strength`` needs a weighted graph. On a binary graph, strength equals degree.

    Behavior
    --------
    - The function does not modify ``graph``.
    - In a directed graph, ``degree`` gives the rows ``in_degree`` and ``out_degree``, and
      ``strength`` gives ``in_strength`` and ``out_strength``.
    - ``clustering`` uses the definitions of :func:`graph_metrics`.
    - ``betweenness`` uses the networkx convention ``normalized=True``: the raw count divided
      by ``(n-1)(n-2)`` (directed) or ``(n-1)(n-2)/2`` (undirected). Unreachable pairs add 0.
    - ``modularity`` gives the row ``community``: the community label of each node. Labels
      are 0, 1, 2, ... in the order of the smallest node index of each community.
    - ``local_efficiency`` uses the undirected Wang et al. (2017) definition. For each node,
      take the induced graph on its neighbours with edge lengths ``1 / cbrt(w)``. Over all
      distinct ordered neighbour pairs, average the inverse shortest-path length times the
      geometric factor ``cbrt(w_ij) * cbrt(w_ik)`` from edges to the focal node ``i``. Each
      unreachable pair contributes 0. Nodes with fewer than two neighbours have value 0.
      ``normalize="max"`` divides all weights by the graph maximum and is invariant to uniform
      scaling. ``normalize="none"`` keeps the input weight scale.
    - ``participation_coefficient`` is ``1 - sum_m (s_im / s_i)**2`` on an undirected graph,
      where ``s_im`` is the strength of the edges from node ``i`` to community ``m`` and
      ``s_i`` is its total strength. Isolates have value 0. On binary graphs strengths are
      edge counts. The partition is provided by the caller and is not fitted to the graph.
    - The rows are in the order of ``metrics``, then in the order of :attr:`Graph.nodes`.
    - All node-level values are valid (status ``"ok"``).

    Returns
    -------
    pandas.DataFrame
        Columns ``node`` (str), ``metric`` (str), ``value`` (float) and ``status`` (str).
        ``DataFrame.attrs`` holds ``normalize``, ``length`` and ``seed``. ``graph`` is not
        modified. For participation it also holds ``communities``, with labels encoded as
        integers in order of first appearance.

    Raises
    ------
    GraphMetricError
        If a name is not a node-level metric; if a metric does not support the graph type; if
        ``length="neglog"`` and a weight is not in (0, 1) after ``normalize``.
    GraphInputError
        If ``normalize``, ``length``, ``seed`` or ``communities`` is not valid, or if a name
        occurs twice.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph, node_metrics
    >>> w = np.ones((10, 10)) - np.eye(10)
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(10)], directed=False, kind="structural")
    >>> node_metrics(g, ["degree"])["value"].unique().tolist()
    [9.0]
    """
    names = _check_request(graph, metrics, "node", normalize, length, seed)
    partition = _check_communities(graph, names, communities)
    cache = _Cache(graph, normalize, length, partition)
    rows: list[dict[str, Any]] = []
    for name in names:
        for metric, values in _NODE_FUNCTIONS[name](cache, seed):
            for node, value in zip(graph.names, values, strict=True):
                rows.append({"node": node, "metric": metric, "value": float(value), "status": OK})
    frame = pd.DataFrame(rows, columns=["node", "metric", "value", "status"])
    frame.attrs.update({"normalize": normalize, "length": length, "seed": seed})
    if partition is not None:
        frame.attrs["communities"] = partition.tolist()
    return frame


# ---------------------------------------------------------------------- request checks


def _check_request(
    graph: Graph,
    metrics: Sequence[str],
    level: str,
    normalize: str,
    length: str,
    seed: int | None,
) -> tuple[str, ...]:
    if normalize not in NORMALIZE:
        raise GraphInputError(f"normalize must be one of {NORMALIZE}, got {normalize!r}.")
    if length not in LENGTHS:
        raise GraphInputError(f"length must be one of {LENGTHS}, got {length!r}.")
    if isinstance(metrics, str):
        raise GraphInputError("metrics must be a sequence of names, not one string.")
    names = tuple(metrics)
    if len(set(names)) != len(names):
        raise GraphInputError(f"Each metric name must occur once, got {list(names)}.")
    available = [spec.name for spec in METRICS.values() if level in spec.levels]
    for name in names:
        spec = METRICS.get(name)
        if spec is None or level not in spec.levels:
            raise GraphMetricError(
                f"{name!r} is not a {level}-level metric. Available {level}-level metrics: "
                f"{available}."
            )
        if graph.directed and not spec.supports_directed:
            raise GraphMetricError(
                f"{name} does not support directed graphs. Make an undirected graph (for "
                "example with a symmetric measure) to compute it."
            )
        binary = graph.is_binary
        if not binary and not spec.supports_weighted:
            raise GraphMetricError(
                f"{name} does not support weighted graphs. Use threshold(..., binarize=True) first."
            )
        if binary and spec.requires_weighted:
            raise GraphMetricError(
                f"{name} needs a weighted graph. On a binary graph, {name} equals degree; use "
                "'degree' instead."
            )
    if "local_efficiency" in names and length != "inverse":
        raise GraphMetricError("local_efficiency requires length='inverse'.")
    if "modularity" in names:
        if seed is None or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise GraphInputError(f"modularity needs seed, an integer of 0 or more, got {seed!r}.")
        if seed < 0:
            raise GraphInputError(f"seed must be 0 or more, got {seed}.")
    elif seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise GraphInputError(f"seed must be None or an integer of 0 or more, got {seed!r}.")
    return names


def _check_communities(
    graph: Graph,
    names: Sequence[str],
    communities: Sequence[str | int | float] | np.ndarray | None,
) -> np.ndarray | None:
    if "participation_coefficient" not in names:
        if communities is not None:
            raise GraphInputError(
                "Give communities only when requesting participation_coefficient."
            )
        return None
    if communities is None or isinstance(communities, str | bytes | Mapping | Set):
        raise GraphInputError("participation_coefficient needs one community label per node.")
    try:
        labels = tuple(communities)
    except TypeError:
        raise GraphInputError("communities must be a sequence of labels in node order.") from None
    if len(labels) != graph.n_nodes:
        raise GraphInputError(f"communities must have length {graph.n_nodes}, got {len(labels)}.")
    codes: dict[str | int, int] = {}
    indices = []
    for label in labels:
        if isinstance(label, str) and label.strip():
            key: str | int = label
        elif isinstance(label, int | np.integer) and not isinstance(label, bool | np.bool_):
            key = int(label)
        elif isinstance(label, float | np.floating) and label.is_integer():
            key = int(label)
        else:
            raise GraphInputError("Each community label must be an integer or nonempty string.")
        indices.append(codes.setdefault(key, len(codes)))
    return np.asarray(indices, dtype=np.intp)


# ---------------------------------------------------------------------- shared computations


class _Cache:
    """Values that several metrics share, computed once per call."""

    def __init__(
        self, graph: Graph, normalize: str, length: str, communities: np.ndarray | None = None
    ) -> None:
        self.graph = graph
        self.normalize = normalize
        self.length = length
        self.communities = communities
        self.adjacency = graph.weights > 0
        self._distances: np.ndarray | None = None
        self._lengths: np.ndarray | None = None

    @property
    def lengths(self) -> np.ndarray:
        """Edge lengths; ``inf`` where no edge is present."""
        if self._lengths is None:
            self._lengths = edge_lengths(self.graph, self.normalize, self.length)
        return self._lengths

    @property
    def distances(self) -> np.ndarray:
        """Shortest-path lengths between all ordered pairs; ``inf`` if unreachable."""
        if self._distances is None:
            from scipy.sparse.csgraph import csgraph_from_dense, shortest_path

            sparse = csgraph_from_dense(self.lengths, null_value=np.inf)
            self._distances = shortest_path(
                sparse, method="D", directed=self.graph.directed, unweighted=False
            )
        return self._distances


def edge_lengths(graph: Graph, normalize: str = "max", length: str = "inverse") -> np.ndarray:
    """Convert edge weights to edge lengths.

    Parameters
    ----------
    graph : Graph
        The graph. No default.
    normalize : {"max", "none"}
        Default ``"max"``: divide the weights by the largest weight first. ``"none"``: use the
        weights as they are.
    length : {"inverse", "neglog"}
        Default ``"inverse"``: length ``1 / w``. ``"neglog"``: length ``-log(w)``.

    Input constraints
    -----------------
    - If ``length="neglog"``, every weight is in (0, 1) after ``normalize``. With
      ``normalize="max"``, the largest weight becomes 1 and gives a length of 0, so
      ``"neglog"`` needs ``normalize="none"`` and weights less than 1.

    Behavior
    --------
    - In a binary graph, every edge has a length of 1; ``normalize`` and ``length`` have no
      effect.
    - An absent edge has a length of ``inf``. The diagonal is ``inf``.
    - The function does not modify ``graph`` and does not use a random seed.

    Returns
    -------
    ndarray of float, shape (n, n)
        A new array of edge lengths, all more than 0 or ``inf``.

    Raises
    ------
    GraphMetricError
        If ``length="neglog"`` and a weight is not in (0, 1) after ``normalize``.
    GraphInputError
        If ``normalize`` or ``length`` is not an allowed value.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph
    >>> from dirconn.graph.metrics import edge_lengths
    >>> w = np.array([[0, 2, 0], [2, 0, 4], [0, 4, 0]], dtype=float)
    >>> g = Graph.from_array(w, ["a", "b", "c"], directed=False,
    ...                      kind="structural")  # doctest: +SKIP
    >>> edge_lengths(g)[0, 1]  # doctest: +SKIP
    2.0
    """
    if normalize not in NORMALIZE:
        raise GraphInputError(f"normalize must be one of {NORMALIZE}, got {normalize!r}.")
    if length not in LENGTHS:
        raise GraphInputError(f"length must be one of {LENGTHS}, got {length!r}.")
    weights = graph.weights
    present = weights > 0
    lengths = np.full(weights.shape, np.inf)
    if not present.any():
        return lengths
    if graph.is_binary:
        lengths[present] = 1.0
        return lengths
    scaled = weights / weights.max() if normalize == "max" else weights
    values = scaled[present]
    if length == "inverse":
        lengths[present] = 1.0 / values
    else:
        if np.any(values >= 1):
            raise GraphMetricError(
                "length='neglog' needs every weight in (0, 1) after normalization, but the "
                f"largest is {float(values.max()):.3g}; -log(w) is 0 or negative there. Use "
                "normalize='none' with weights less than 1, or length='inverse'."
            )
        lengths[present] = -np.log(values)
    return lengths


# ---------------------------------------------------------------------- metric functions


def _clustering_nodes(cache: _Cache) -> np.ndarray:
    weights = cache.graph.weights
    adjacency = cache.adjacency.astype(np.float64)
    if not adjacency.any():
        return np.zeros(cache.graph.n_nodes)
    scaled = adjacency if cache.graph.is_binary else weights / weights.max()
    root = np.cbrt(scaled)
    if cache.graph.directed:
        # Fagiolo (2007) "total" clustering, as BCT clustering_coef_wd and networkx
        both = root + root.T
        cycles = np.diag(both @ both @ both) / 2.0
        degree = (adjacency + adjacency.T).sum(axis=1)
        possible = degree * (degree - 1) - 2.0 * np.diag(adjacency @ adjacency)
    else:
        # Onnela et al. (2005), as BCT clustering_coef_wu and networkx
        cycles = np.diag(root @ root @ root)
        degree = adjacency.sum(axis=1)
        possible = degree * (degree - 1)
    out = np.zeros(cache.graph.n_nodes)
    valid = possible > 0
    out[valid] = cycles[valid] / possible[valid]
    return out


def _graph_clustering(cache: _Cache, seed: int | None) -> tuple[float, str]:
    return float(np.mean(_clustering_nodes(cache))), OK


def _graph_efficiency(cache: _Cache, seed: int | None) -> tuple[float, str]:
    n = cache.graph.n_nodes
    distances = cache.distances
    off = ~np.eye(n, dtype=bool)
    reach = distances[off]
    inverse = np.zeros_like(reach)
    finite = np.isfinite(reach)
    inverse[finite] = 1.0 / reach[finite]
    return float(inverse.sum() / (n * (n - 1))), OK


def _local_efficiency_nodes(cache: _Cache) -> np.ndarray:
    from scipy.sparse.csgraph import floyd_warshall

    result = np.zeros(cache.graph.n_nodes)
    if not cache.adjacency.any():
        return result
    root = np.cbrt(cache.graph.weights)
    if cache.normalize == "max":
        root /= root.max()
    lengths = np.divide(1.0, root, out=np.zeros_like(root), where=cache.adjacency)
    for node, adjacent in enumerate(cache.adjacency):
        neighbours = np.flatnonzero(adjacent)
        k = len(neighbours)
        if k < 2:
            continue
        distances = floyd_warshall(lengths[np.ix_(neighbours, neighbours)], directed=False)
        np.fill_diagonal(distances, np.inf)
        incident = root[node, neighbours]
        result[node] = incident @ (1.0 / distances / (k * (k - 1))) @ incident
    return result


def _graph_local_efficiency(cache: _Cache, seed: int | None) -> tuple[float, str]:
    return float(_local_efficiency_nodes(cache).mean()), OK


def _node_local_efficiency(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    return [("local_efficiency", _local_efficiency_nodes(cache))]


def _node_participation(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    labels = cache.communities
    assert labels is not None  # validated in node_metrics
    weights = cache.graph.weights
    # Scaling by each node's maximum preserves its strength shares and avoids overflow.
    largest = weights.max(axis=1, keepdims=True)
    scaled = np.divide(weights, largest, out=np.zeros_like(weights), where=largest > 0)
    strength = scaled.sum(axis=1, keepdims=True)
    membership = labels[:, None] == np.arange(labels.max() + 1)
    shares = np.divide(scaled, strength, out=np.zeros_like(weights), where=strength > 0)
    value = np.clip(1.0 - np.sum((shares @ membership) ** 2, axis=1), 0.0, 1.0)
    value[strength[:, 0] == 0] = 0.0
    return [("participation_coefficient", value)]


def _graph_path_length(cache: _Cache, seed: int | None) -> tuple[float, str]:
    n = cache.graph.n_nodes
    reach = cache.distances[~np.eye(n, dtype=bool)]
    if not np.all(np.isfinite(reach)):
        return float("nan"), "invalid:disconnected"
    return float(reach.mean()), OK


def _louvain(cache: _Cache, seed: int | None) -> tuple[list[set[int]], Any, Any]:
    nx = require_networkx()
    graph = nx.Graph()
    graph.add_nodes_from(range(cache.graph.n_nodes))
    rows, cols = np.nonzero(np.triu(cache.adjacency, k=1))
    weights = cache.graph.weights
    graph.add_weighted_edges_from(
        (int(i), int(j), float(weights[i, j])) for i, j in zip(rows, cols, strict=True)
    )
    communities = nx.community.louvain_communities(graph, weight="weight", resolution=1, seed=seed)
    ordered = sorted((set(c) for c in communities), key=min)
    return ordered, graph, nx


def _graph_modularity(cache: _Cache, seed: int | None) -> tuple[float, str]:
    if not cache.adjacency.any():
        return float("nan"), "invalid:no_edges"
    communities, graph, nx = _louvain(cache, seed)
    q = nx.community.modularity(graph, communities, weight="weight", resolution=1)
    return float(q), OK


def _graph_assortativity(cache: _Cache, seed: int | None) -> tuple[float, str]:
    adjacency = cache.adjacency
    if not adjacency.any():
        return float("nan"), "invalid:no_edges"
    if cache.graph.directed:
        rows, cols = np.nonzero(adjacency)
        x = adjacency.sum(axis=1)[rows].astype(np.float64)  # out-degree of the source
        y = adjacency.sum(axis=0)[cols].astype(np.float64)  # in-degree of the target
    else:
        rows, cols = np.nonzero(np.triu(adjacency, k=1))
        degree = adjacency.sum(axis=1).astype(np.float64)
        x = np.concatenate([degree[rows], degree[cols]])
        y = np.concatenate([degree[cols], degree[rows]])
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), "invalid:constant_degree"
    return float(np.corrcoef(x, y)[0, 1]), OK


def _node_degree(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    adjacency = cache.adjacency.astype(np.float64)
    if cache.graph.directed:
        return [("in_degree", adjacency.sum(axis=0)), ("out_degree", adjacency.sum(axis=1))]
    return [("degree", adjacency.sum(axis=1))]


def _node_strength(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    weights = cache.graph.weights
    if cache.graph.directed:
        return [("in_strength", weights.sum(axis=0)), ("out_strength", weights.sum(axis=1))]
    return [("strength", weights.sum(axis=1))]


def _node_clustering(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    return [("clustering", _clustering_nodes(cache))]


def _node_betweenness(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    nx = require_networkx()
    n = cache.graph.n_nodes
    graph = nx.DiGraph() if cache.graph.directed else nx.Graph()
    graph.add_nodes_from(range(n))
    lengths = cache.lengths
    source = cache.adjacency if cache.graph.directed else np.triu(cache.adjacency, k=1)
    rows, cols = np.nonzero(source)
    graph.add_weighted_edges_from(
        ((int(i), int(j), float(lengths[i, j])) for i, j in zip(rows, cols, strict=True)),
        weight="length",
    )
    values = nx.betweenness_centrality(graph, normalized=True, weight="length")
    return [("betweenness", np.array([values[i] for i in range(n)], dtype=np.float64))]


def _node_modularity(cache: _Cache, seed: int | None) -> list[tuple[str, np.ndarray]]:
    labels = np.zeros(cache.graph.n_nodes)
    if cache.adjacency.any():
        communities, _, _ = _louvain(cache, seed)
        for label, members in enumerate(communities):
            labels[sorted(members)] = label
    else:
        labels = np.arange(cache.graph.n_nodes, dtype=np.float64)
    return [("community", labels)]


_GRAPH_FUNCTIONS: dict[str, Callable[[_Cache, int | None], tuple[float, str]]] = {
    "clustering": _graph_clustering,
    "global_efficiency": _graph_efficiency,
    "local_efficiency": _graph_local_efficiency,
    "path_length": _graph_path_length,
    "modularity": _graph_modularity,
    "assortativity": _graph_assortativity,
}

_NODE_FUNCTIONS: dict[str, Callable[[_Cache, int | None], list[tuple[str, np.ndarray]]]] = {
    "degree": _node_degree,
    "strength": _node_strength,
    "clustering": _node_clustering,
    "local_efficiency": _node_local_efficiency,
    "participation_coefficient": _node_participation,
    "betweenness": _node_betweenness,
    "modularity": _node_modularity,
}
