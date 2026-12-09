"""The :class:`Graph` data class: one weighted graph with node metadata and provenance."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dirconn.data.channels import ChannelMeta
from dirconn.data.exceptions import DirconnWarning
from dirconn.data.provenance import Provenance, array_hash
from dirconn.graph.exceptions import GraphInputError

if TYPE_CHECKING:
    from dirconn.data.result import Connectivity

KINDS: tuple[str, ...] = ("structural", "functional")
"""Allowed values of :attr:`Graph.kind`."""

COORD_UNITS: dict[str, float] = {"mm": 1e-3, "m": 1.0}
"""Allowed coordinate units and their factor to metres."""

MIN_NODES = 3
"""A graph must have at least this number of nodes."""

FEW_NODES = 10
"""Below this number of nodes, the constructor warns that graph metrics have little meaning."""

EXTERNAL_METHOD = "external"
"""``Provenance.method`` of a graph that comes from a matrix that dirconn did not estimate."""

EXTERNAL_CLAIM = "graph built from a user-supplied matrix"
"""``Provenance.claim`` of a graph that comes from an external matrix."""


@dataclass(frozen=True)
class Graph:
    """One graph: non-negative edge weights, node metadata and provenance.

    A ``Graph`` is the single input type of :mod:`dirconn.graph`. Functional connectivity
    (:meth:`from_connectivity`) and structural connectivity (:meth:`from_array`,
    :func:`dirconn.io.connectome.read_connectome`) use the same class.

    Parameters
    ----------
    weights : ndarray of float, shape (n, n)
        Edge weights. ``weights[i, j]`` is the weight of the edge from node ``i`` to node ``j``.
        A weight of 0 means that the edge is not present. No default.
    nodes : tuple of ChannelMeta, length n
        Node metadata in the order of the rows of ``weights``. No default.
    directed : bool
        If True, the edge ``i -> j`` and the edge ``j -> i`` are different edges. If False,
        ``weights`` must be symmetric. No default.
    kind : {"structural", "functional"}
        The type of connectivity that the weights describe. No default.
    provenance : Provenance
        The origin of the graph and every transformation applied to it. No default.
    distance : ndarray of float, shape (n, n), optional
        Spatial distance between nodes in metres. Default None (no distance).

    Input constraints
    -----------------
    - ``n`` is 3 or more.
    - ``weights`` is finite and 0 or more, with a diagonal of 0.
    - If ``directed`` is False, ``weights`` is exactly symmetric.
    - Node names are unique.
    - If ``distance`` is given, it is finite and symmetric, its diagonal is 0 and every other
      entry is more than 0.

    Behavior
    --------
    - The constructor copies ``weights`` and ``distance`` as float64 and makes the copies
      read-only. It does not modify the input arrays.
    - The constructor does not change invalid values. It raises an error instead.
    - If ``n`` is less than 10, the constructor issues a :class:`~dirconn.DirconnWarning`.
    - If ``kind`` is ``"functional"`` and a node has ``node_kind == "sensor"``, the constructor
      issues a :class:`~dirconn.DirconnWarning` about volume conduction.
    - Functions that derive a graph from another graph (for example
      :func:`dirconn.graph.threshold`) do not repeat these two warnings.
    - The class supports directed, undirected, binary and weighted graphs. It does not support
      negative weights.

    Raises
    ------
    GraphInputError
        If a constraint in "Input constraints" is not met.

    Examples
    --------
    >>> import numpy as np
    >>> from dirconn.graph import Graph
    >>> w = np.ones((10, 10)) - np.eye(10)
    >>> g = Graph.from_array(w, [f"n{i}" for i in range(10)], directed=False, kind="structural")
    >>> g.n_nodes, g.n_edges
    (10, 45)
    """

    weights: np.ndarray
    nodes: tuple[ChannelMeta, ...]
    directed: bool
    kind: str
    provenance: Provenance
    distance: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the fields, copy the arrays and issue the entry warnings."""
        _validate(self)
        _warn_entry(self)

    # ------------------------------------------------------------------ properties

    @property
    def n_nodes(self) -> int:
        """Number of nodes ``n``."""
        return int(self.weights.shape[0])

    @property
    def names(self) -> tuple[str, ...]:
        """Node names in the order of the rows of :attr:`weights`."""
        return tuple(node.name for node in self.nodes)

    @property
    def possible_edges(self) -> int:
        """Number of possible edges: ``n(n-1)`` if directed, ``n(n-1)/2`` if undirected."""
        n = self.n_nodes
        return n * (n - 1) if self.directed else n * (n - 1) // 2

    @property
    def n_edges(self) -> int:
        """Number of present edges (weight more than 0). An undirected edge counts once."""
        present = int(np.count_nonzero(self.weights > 0))
        return present if self.directed else present // 2

    @property
    def density(self) -> float:
        """Number of present edges divided by :attr:`possible_edges`."""
        return self.n_edges / self.possible_edges

    @property
    def is_binary(self) -> bool:
        """True if every present edge has a weight of exactly 1."""
        present = self.weights[self.weights > 0]
        return bool(np.all(present == 1.0))

    # ------------------------------------------------------------------ constructors

    @classmethod
    def from_array(
        cls,
        weights: Any,
        names: Sequence[str],
        *,
        directed: bool,
        kind: str,
        coords: Any = None,
        coord_units: str | None = None,
        nodes: Sequence[ChannelMeta] | None = None,
    ) -> Graph:
        """Make a graph from a weight matrix that dirconn did not estimate.

        Use this function for a structural connectivity matrix or for any other external
        matrix. To read a matrix from a file, use :func:`dirconn.io.connectome.read_connectome`.

        Parameters
        ----------
        weights : array_like of float, shape (n, n)
            Edge weights. ``weights[i, j]`` is the weight of the edge from node ``i`` to node
            ``j``. No default.
        names : sequence of str, length n
            Node names in the order of the rows. No default. The names must be unique and not
            empty.
        directed : bool
            If True, the graph is directed. If False, ``weights`` must be exactly symmetric.
            No default: you must state it.
        kind : {"structural", "functional"}
            The type of connectivity. No default.
        coords : array_like of float, shape (n, 3), optional
            Node coordinates. Default None. If you give ``coords``, you must also give
            ``coord_units``. If you give ``coords``, the nodes in ``nodes`` must not have a
            position.
        coord_units : {"mm", "m"}, optional
            Unit of ``coords``. Default None. Required if ``coords`` is given. Not allowed if
            ``coords`` is None.
        nodes : sequence of ChannelMeta, length n, optional
            Node metadata. Default None. If given, ``nodes[i].name`` must equal ``names[i]``.
            If None, every node is ``ChannelMeta(name, node_kind="cortical")``.

        Input constraints
        -----------------
        - ``weights`` is a square 2-D array with ``n`` of 3 or more.
        - ``weights`` is finite and 0 or more.
        - If ``directed`` is False, ``np.array_equal(weights, weights.T)`` is True.
        - The coordinates of two different nodes are not the same.

        Behavior
        --------
        - The function copies ``weights``. It does not modify the input.
        - If the diagonal of ``weights`` has values that are not 0, the function sets them to
          0, issues a :class:`~dirconn.DirconnWarning` and records their number in the
          provenance (``"diagonal_zeroed"``).
        - The function converts ``coords`` to metres and stores them as ``ChannelMeta.pos``.
        - If every node has a position, the function computes the Euclidean distance matrix
          and stores it as :attr:`Graph.distance`. If only some nodes have a position, it
          raises an error.
        - ``provenance.method`` is ``"external"`` and ``provenance.input_hash`` is the
          :func:`~dirconn.data.provenance.array_hash` of ``weights`` as given.
        - The output does not depend on a random seed.

        Returns
        -------
        Graph
            A new graph. The input objects are not modified.

        Raises
        ------
        GraphInputError
            If ``weights`` is not square, not finite or has a negative value; if ``directed``
            is False and ``weights`` is not symmetric; if the names are not valid; if
            ``coords`` and ``coord_units`` are not given together; if ``coord_units`` is not
            allowed; if two nodes have the same position; if only some nodes have a position.

        Examples
        --------
        >>> import numpy as np
        >>> from dirconn.graph import Graph
        >>> w = np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=float)
        >>> coords = [[0, 0, 0], [10, 0, 0], [20, 0, 0]]
        >>> g = Graph.from_array(w, ["a", "b", "c"], directed=False, kind="structural",
        ...                      coords=coords, coord_units="mm")  # doctest: +SKIP
        >>> g.distance[0, 2]  # doctest: +SKIP
        0.02
        """
        raw = _as_matrix(weights, "weights")
        matrix = raw.copy()
        diagonal = np.diag(matrix)
        n_diagonal = int(np.count_nonzero(diagonal != 0))
        if n_diagonal and np.all(np.isfinite(diagonal)):
            warnings.warn(
                f"The diagonal of the weight matrix has {n_diagonal} values that are not 0. "
                "The function sets them to 0 because a graph has no self-loops.",
                DirconnWarning,
                stacklevel=2,
            )
        np.fill_diagonal(matrix, 0.0)
        names = _as_names(names, matrix.shape[0])
        node_meta = _as_nodes(names, nodes)
        node_meta = _attach_coords(node_meta, coords, coord_units)
        distance = _distance_from_nodes(node_meta)
        provenance = Provenance(
            method=EXTERNAL_METHOD,
            parameters={"directed": bool(directed), "kind": kind},
            input_hash=array_hash(raw),
            claim=EXTERNAL_CLAIM,
            details={"diagonal_zeroed": n_diagonal},
        )
        if not isinstance(directed, (bool, np.bool_)):
            raise GraphInputError(
                f"directed must be True or False, got {directed!r}. State whether the matrix "
                "describes a directed graph."
            )
        return cls(
            weights=matrix,
            nodes=node_meta,
            directed=bool(directed),
            kind=kind,
            provenance=provenance,
            distance=distance,
        )

    @classmethod
    def from_connectivity(
        cls,
        conn: Connectivity,
        *,
        freq: float | None = None,
        band: str | Sequence[float] | None = None,
        time: float | None = None,
        policy: str | None = None,
        imag_policy: str | None = None,
        negative: str = "error",
        nodes: Sequence[ChannelMeta] | None = None,
    ) -> Graph:
        """Make a functional graph from a :class:`~dirconn.Connectivity` result.

        The conversion follows the rules R1 to R7 in
        ``docs/decisions/0008-graph-analysis.md``. The rule depends on the
        :class:`~dirconn.methods.base.MethodInfo` of the method that made the result. The
        function never applies ``abs()`` unless you ask for it with ``policy``.

        Parameters
        ----------
        conn : Connectivity
            A square result: ``conn.source`` equals ``conn.target``. No default.
        freq : float, optional
            Select this frequency in Hz. Default None. The value must equal a coordinate of
            ``conn.freqs`` within 1e-9 Hz. Not allowed together with ``band``.
        band : str or (float, float), optional
            Average the frequency axis over this band with
            :meth:`~dirconn.Connectivity.reduce_freq` (``how="mean"``). Default None. Not
            allowed together with ``freq``.
        time : float, optional
            Select this time in seconds. Default None. The value must equal a coordinate of
            ``conn.times`` within 1e-9 s. To average over a time segment, call
            :meth:`~dirconn.Connectivity.reduce_time` first.
        policy : {"magnitude", "positive", "negative", "abs", "imag"}, optional
            Conversion of values whose sign or phase is not a weight. Default None. Rule R3
            allows ``"magnitude"``. Rule R4 allows ``"positive"``, ``"negative"`` and
            ``"magnitude"``. Rule R6 allows ``"abs"`` and ``"imag"``. Rules R1, R2 and R5
            require None.
        imag_policy : {"magnitude"}, optional
            Conversion of the imaginary part. Default None. Required if ``policy="imag"``.
            Not allowed for any other ``policy``.
        negative : {"error", "zero"}
            Treatment of negative values under rule R1. Default ``"error"``. If ``"error"``,
            a negative value raises an error. If ``"zero"``, negative values become 0 and the
            provenance records their number.
        nodes : sequence of ChannelMeta, optional
            Node metadata, for example ``TimeSeries.channels``. Default None. If given,
            ``nodes[i].name`` must equal ``conn.source[i]``. If None, every node is
            ``ChannelMeta(name, node_kind="cortical")`` and the sensor-space warning cannot
            occur.

        Input constraints
        -----------------
        - ``conn.provenance.method`` is the name of a registered method.
        - After the selection of frequency and time, one frequency and one time remain.
        - Off-diagonal values are finite.

        Behavior
        --------
        - The function does not modify ``conn``.
        - NaN values on the diagonal become 0. NaN or infinite values off the diagonal raise
          an error.
        - If the history of ``conn`` contains a ``net_direction`` step, the values are
          antisymmetric and the function applies rule R2.
        - The function records the rule number, ``policy``, ``imag_policy`` and ``negative``
          in the provenance (step ``"op": "graph_from_connectivity"``).
        - The output does not depend on a random seed.

        Returns
        -------
        Graph
            A new graph with ``kind="functional"``. ``conn`` is not modified.

        Raises
        ------
        GraphInputError
            If a rule requires a ``policy`` and none is given; if ``policy`` or
            ``imag_policy`` is not allowed for the rule; if the method is not registered
            (rule R7); if the result is not square; if the frequency or time axis has more than
            one value after the selection; if a selected frequency or time does not exist; if
            rule R1 finds a negative value and ``negative="error"``; if rule R5 finds values
            that are not symmetric; if an off-diagonal value is NaN or infinite.

        Examples
        --------
        >>> from dirconn.graph import Graph
        >>> g = Graph.from_connectivity(conn, band="beta")  # doctest: +SKIP
        """
        from dirconn.graph.convert import graph_from_connectivity

        return graph_from_connectivity(
            cls,
            conn,
            freq=freq,
            band=band,
            time=time,
            policy=policy,
            imag_policy=imag_policy,
            negative=negative,
            nodes=nodes,
        )

    # ------------------------------------------------------------------ derivation

    def _derive(self, weights: np.ndarray, step: dict[str, Any]) -> Graph:
        """Return a graph with new weights and one more provenance step, without warnings."""
        new = object.__new__(type(self))
        set_ = object.__setattr__
        set_(new, "weights", weights)
        set_(new, "nodes", self.nodes)
        set_(new, "directed", self.directed)
        set_(new, "kind", self.kind)
        set_(new, "provenance", self.provenance.with_step(step))
        set_(new, "distance", self.distance)
        _validate(new)
        return new


# ---------------------------------------------------------------------- validation helpers


def _validate(graph: Graph) -> None:
    set_ = object.__setattr__
    if not isinstance(graph.directed, (bool, np.bool_)):
        raise GraphInputError(f"directed must be True or False, got {graph.directed!r}.")
    set_(graph, "directed", bool(graph.directed))
    if graph.kind not in KINDS:
        raise GraphInputError(
            f"kind must be one of {KINDS}, got {graph.kind!r}. Use 'structural' for anatomical "
            "connectivity and 'functional' for connectivity estimated from time series."
        )
    if not isinstance(graph.provenance, Provenance):
        raise GraphInputError(
            f"provenance must be a Provenance, got {type(graph.provenance).__name__}."
        )
    weights = _as_matrix(graph.weights, "weights").copy()
    n = weights.shape[0]
    diagonal = np.diag(weights)
    if np.any(diagonal != 0):
        raise GraphInputError(
            f"The diagonal of weights must be 0, found {int(np.count_nonzero(diagonal))} values "
            "that are not 0. Use Graph.from_array, which sets the diagonal to 0."
        )
    if not graph.directed and not np.array_equal(weights, weights.T):
        raise GraphInputError(
            "weights is not symmetric "
            f"(max |W - W.T| = {float(np.max(np.abs(weights - weights.T))):.3g}) but directed is "
            "False. Set directed=True or make the matrix symmetric."
        )
    weights.flags.writeable = False
    set_(graph, "weights", weights)
    nodes = tuple(graph.nodes)
    if len(nodes) != n or not all(isinstance(node, ChannelMeta) for node in nodes):
        raise GraphInputError(
            f"nodes must be {n} ChannelMeta objects (one for each row of weights), got "
            f"{len(nodes)} items."
        )
    _as_names([node.name for node in nodes], n)
    set_(graph, "nodes", nodes)
    if graph.distance is not None:
        distance = _as_matrix(graph.distance, "distance").copy()
        if distance.shape != weights.shape:
            raise GraphInputError(
                f"distance must have the shape of weights {weights.shape}, got {distance.shape}."
            )
        off = ~np.eye(n, dtype=bool)
        if np.any(np.diag(distance) != 0) or np.any(distance[off] <= 0):
            raise GraphInputError(
                "distance must have a diagonal of 0 and values more than 0 elsewhere. Two "
                "nodes with the same position give a distance of 0."
            )
        if not np.allclose(distance, distance.T, rtol=1e-12, atol=0.0):
            raise GraphInputError("distance must be symmetric.")
        distance.flags.writeable = False
        set_(graph, "distance", distance)


def _warn_entry(graph: Graph) -> None:
    if graph.n_nodes < FEW_NODES:
        warnings.warn(
            f"The graph has {graph.n_nodes} nodes. With fewer than {FEW_NODES} nodes, graph "
            "metrics such as clustering and path length have little meaning.",
            DirconnWarning,
            stacklevel=4,
        )
    if graph.kind == "functional" and any(node.node_kind == "sensor" for node in graph.nodes):
        warnings.warn(
            "The functional graph has sensor nodes. Volume conduction adds spurious edges "
            "between sensors. Use source-space data or the leakage controls of dirconn.",
            DirconnWarning,
            stacklevel=4,
        )


def _as_matrix(value: Any, what: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise GraphInputError(f"{what} must be a numeric array.") from None
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise GraphInputError(f"{what} must be a square 2-D array, got shape {matrix.shape}.")
    if matrix.shape[0] < MIN_NODES:
        raise GraphInputError(f"{what} must have {MIN_NODES} or more nodes, got {matrix.shape[0]}.")
    if not np.all(np.isfinite(matrix)):
        raise GraphInputError(
            f"{what} has {int(np.count_nonzero(~np.isfinite(matrix)))} values that are NaN or "
            "infinite. Remove or replace them before you make a graph."
        )
    if np.any(matrix < 0):
        raise GraphInputError(
            f"{what} has negative values (minimum {float(matrix.min()):.3g}). A graph weight must "
            "be 0 or more."
        )
    return matrix


def _as_names(names: Sequence[str], n: int) -> tuple[str, ...]:
    if isinstance(names, str):
        raise GraphInputError("names must be a sequence of strings, not one string.")
    names = tuple(names)
    if len(names) != n:
        raise GraphInputError(f"There are {len(names)} names for {n} nodes. Give one name per row.")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise GraphInputError(f"Every node name must be a non-empty string, got {name!r}.")
    if len(set(names)) != n:
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise GraphInputError(f"Node names must be unique. Duplicates: {duplicates}.")
    return names


def _as_nodes(
    names: tuple[str, ...], nodes: Sequence[ChannelMeta] | None
) -> tuple[ChannelMeta, ...]:
    if nodes is None:
        return tuple(ChannelMeta(name, node_kind="cortical") for name in names)
    nodes = tuple(nodes)
    if len(nodes) != len(names) or not all(isinstance(node, ChannelMeta) for node in nodes):
        raise GraphInputError(
            f"nodes must be {len(names)} ChannelMeta objects, got {len(nodes)} items."
        )
    mismatch = [(n.name, name) for n, name in zip(nodes, names, strict=True) if n.name != name]
    if mismatch:
        raise GraphInputError(
            f"nodes[i].name must equal names[i]. First mismatch: {mismatch[0][0]!r} and "
            f"{mismatch[0][1]!r}."
        )
    return nodes


def _attach_coords(
    nodes: tuple[ChannelMeta, ...], coords: Any, coord_units: str | None
) -> tuple[ChannelMeta, ...]:
    if coords is None:
        if coord_units is not None:
            raise GraphInputError("coord_units is given but coords is None. Give both or neither.")
        return nodes
    if coord_units is None:
        raise GraphInputError(
            "coords is given without coord_units. Set coord_units='mm' or coord_units='m'."
        )
    if coord_units not in COORD_UNITS:
        raise GraphInputError(
            f"coord_units must be one of {tuple(COORD_UNITS)}, got {coord_units!r}."
        )
    try:
        xyz = np.asarray(coords, dtype=np.float64)
    except (TypeError, ValueError):
        raise GraphInputError("coords must be a numeric array of shape (n, 3).") from None
    if xyz.shape != (len(nodes), 3) or not np.all(np.isfinite(xyz)):
        raise GraphInputError(
            f"coords must be a finite array of shape ({len(nodes)}, 3), got shape {xyz.shape}."
        )
    if any(node.pos is not None for node in nodes):
        raise GraphInputError(
            "coords is given and some nodes already have a position. Give positions in one "
            "place only."
        )
    xyz = xyz * COORD_UNITS[coord_units]
    return tuple(
        ChannelMeta(
            node.name,
            type=node.type,
            node_kind=node.node_kind,
            region=node.region,
            hemisphere=node.hemisphere,
            atlas=node.atlas,
            pos=(float(p[0]), float(p[1]), float(p[2])),
        )
        for node, p in zip(nodes, xyz, strict=True)
    )


def _distance_from_nodes(nodes: tuple[ChannelMeta, ...]) -> np.ndarray | None:
    with_pos = [node.pos is not None for node in nodes]
    if not any(with_pos):
        return None
    if not all(with_pos):
        missing = [node.name for node in nodes if node.pos is None]
        raise GraphInputError(
            f"Only some nodes have a position; {len(missing)} do not (first: {missing[0]!r}). "
            "Give a position for every node or for none."
        )
    xyz = np.array([node.pos for node in nodes], dtype=np.float64)
    distance: np.ndarray = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(axis=-1))
    off = ~np.eye(len(nodes), dtype=bool)
    if np.any(distance[off] == 0):
        i, j = np.argwhere((distance == 0) & off)[0]
        raise GraphInputError(
            f"Nodes {nodes[i].name!r} and {nodes[j].name!r} have the same position. Every node "
            "must have a different position."
        )
    return distance
