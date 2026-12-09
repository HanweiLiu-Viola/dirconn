"""Conversion of a :class:`~dirconn.Connectivity` result to a :class:`~dirconn.graph.Graph`.

The rules R1 to R7 are documented in ``docs/decisions/0008-graph-analysis.md`` and in
:meth:`dirconn.graph.Graph.from_connectivity`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from dirconn.data.channels import ChannelMeta
from dirconn.graph.exceptions import GraphInputError

if TYPE_CHECKING:
    from dirconn.data.result import Connectivity
    from dirconn.graph.core import Graph

NEGATIVE_MODES: tuple[str, ...] = ("error", "zero")
"""Allowed values of ``negative``."""

POLICIES: dict[str, tuple[str, ...]] = {
    "R3": ("magnitude",),
    "R4": ("positive", "negative", "magnitude"),
    "R6": ("abs", "imag"),
}
"""Allowed ``policy`` values of the rules that need one."""

IMAG_POLICIES: tuple[str, ...] = ("magnitude",)
"""Allowed values of ``imag_policy``."""

SYMMETRY_RTOL = 1e-8
SYMMETRY_ATOL = 1e-12
"""Tolerances of the symmetry check of rule R5."""

SELECT_TOLERANCE = 1e-9
"""Tolerance of the frequency (Hz) and time (s) selection."""


def graph_from_connectivity(
    cls: type[Graph],
    conn: Connectivity,
    *,
    freq: float | None,
    band: str | Sequence[float] | None,
    time: float | None,
    policy: str | None,
    imag_policy: str | None,
    negative: str,
    nodes: Sequence[ChannelMeta] | None,
) -> Graph:
    """Apply the conversion rules; see :meth:`dirconn.graph.Graph.from_connectivity`."""
    import dirconn.methods.registry  # noqa: F401  (loads every estimator class for method_info)
    from dirconn.graph.core import _as_names, _as_nodes
    from dirconn.methods.base import method_info

    if negative not in NEGATIVE_MODES:
        raise GraphInputError(f"negative must be one of {NEGATIVE_MODES}, got {negative!r}.")
    if tuple(conn.source) != tuple(conn.target):
        raise GraphInputError(
            "The result is not square: conn.source differs from conn.target. A graph needs the "
            "same nodes as sources and targets."
        )
    info = method_info(conn.provenance.method)
    if info is None:
        raise GraphInputError(
            f"The method {conn.provenance.method!r} is not registered, so the conversion rule "
            "is not known (rule R7). Use Graph.from_array(conn values, names, directed=...) and "
            "state whether the graph is directed."
        )
    values = _select(conn, freq=freq, band=band, time=time)
    net_direction = any(step.get("op") == "net_direction" for step in conn.provenance.history)
    antisymmetric = bool(info.antisymmetric or net_direction)
    complex_valued = bool(np.iscomplexobj(values))

    rule = _rule(info.directed, antisymmetric, info.signed, complex_valued)
    _check_policy(rule, policy, imag_policy, conn.provenance.method)

    matrix = np.array(values, copy=True)
    n = matrix.shape[0]
    diagonal = np.arange(n)
    matrix[diagonal, diagonal] = 0
    off = ~np.eye(n, dtype=bool)
    if not np.all(np.isfinite(matrix[off])):
        bad = int(np.count_nonzero(~np.isfinite(matrix[off])))
        raise GraphInputError(
            f"The result has {bad} off-diagonal values that are NaN or infinite. Select a "
            "frequency and time where every pair is defined."
        )

    details: dict[str, Any] = {"rule": rule, "policy": policy, "imag_policy": imag_policy}
    directed: bool
    if rule == "R6":
        if policy == "abs":
            matrix = np.abs(matrix)
            rule_after = "R5"
        else:
            matrix = matrix.imag
            rule_after = "R3"
        details["rule_after_complex"] = rule_after
        weights, directed = _real_rule(
            rule_after,
            matrix.real,
            "magnitude" if rule_after == "R3" else None,
            negative,
            details,
            directed=bool(info.directed),
        )
    else:
        weights, directed = _real_rule(
            rule, matrix.real, policy, negative, details, directed=bool(info.directed)
        )

    names = _as_names(tuple(conn.source), n)
    node_meta = _as_nodes(names, nodes)
    provenance = conn.provenance.with_step(
        {"op": "graph_from_connectivity", "negative": negative, **details}
    )
    return cls(
        weights=weights,
        nodes=node_meta,
        directed=directed,
        kind="functional",
        provenance=provenance,
        distance=_distance(node_meta),
    )


def _rule(directed: bool, antisymmetric: bool, signed: bool, complex_valued: bool) -> str:
    if complex_valued:
        return "R6"
    if antisymmetric:
        return "R2" if directed else "R3"
    if signed:
        return "R4"
    return "R1" if directed else "R5"


def _check_policy(rule: str, policy: str | None, imag_policy: str | None, method: str) -> None:
    allowed = POLICIES.get(rule)
    if allowed is None:
        if policy is not None:
            raise GraphInputError(
                f"Rule {rule} applies to method {method!r} and takes no policy, got "
                f"policy={policy!r}. Remove the policy argument."
            )
    else:
        if policy is None:
            raise GraphInputError(
                f"Rule {rule} applies to method {method!r}: the sign or phase of its values is "
                f"not a weight. Set policy to one of {allowed}."
            )
        if policy not in allowed:
            raise GraphInputError(f"Rule {rule} allows policy in {allowed}, got {policy!r}.")
    if policy == "imag":
        if imag_policy is None:
            raise GraphInputError(
                "policy='imag' gives an antisymmetric imaginary part whose sign is not a "
                f"direction. Set imag_policy to one of {IMAG_POLICIES}."
            )
        if imag_policy not in IMAG_POLICIES:
            raise GraphInputError(
                f"imag_policy must be one of {IMAG_POLICIES}, got {imag_policy!r}."
            )
    elif imag_policy is not None:
        raise GraphInputError(
            f"imag_policy is only allowed with policy='imag', got policy={policy!r}."
        )


def _real_rule(
    rule: str,
    matrix: np.ndarray,
    policy: str | None,
    negative: str,
    details: dict[str, Any],
    *,
    directed: bool,
) -> tuple[np.ndarray, bool]:
    if rule == "R1":
        negatives = matrix < 0
        count = int(np.count_nonzero(negatives))
        if count and negative == "error":
            raise GraphInputError(
                f"The result has {count} negative values (minimum {float(matrix.min()):.3g}) "
                "under rule R1, where a value is a weight. Set negative='zero' to set them to 0."
            )
        details["negative_zeroed"] = count if negative == "zero" else 0
        return np.where(negatives, 0.0, matrix), True
    if rule == "R2":
        # A[i, j] > 0 means i leads j (psi) or net flow i -> j (trgc, net_direction)
        return np.where(matrix > 0, matrix, 0.0), True
    if rule == "R3":
        weights = np.abs(matrix)
        return _symmetric(weights), False
    if rule == "R4":
        if policy == "positive":
            weights = np.where(matrix > 0, matrix, 0.0)
        elif policy == "negative":
            weights = np.where(matrix < 0, -matrix, 0.0)
        else:
            weights = np.abs(matrix)
        return (weights, True) if directed else (_symmetric(weights), False)
    # R5
    if not np.allclose(matrix, matrix.T, rtol=SYMMETRY_RTOL, atol=SYMMETRY_ATOL):
        raise GraphInputError(
            "Rule R5 expects symmetric values, but max |A - A.T| = "
            f"{float(np.max(np.abs(matrix - matrix.T))):.3g}. Check the method of the result."
        )
    if np.any(matrix < 0):
        raise GraphInputError(
            f"Rule R5 found negative values (minimum {float(matrix.min()):.3g}) in a measure "
            "that is not signed. Check the method of the result."
        )
    return _symmetric(matrix), False


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2.0


def _select(
    conn: Connectivity,
    *,
    freq: float | None,
    band: str | Sequence[float] | None,
    time: float | None,
) -> np.ndarray:
    if freq is not None and band is not None:
        raise GraphInputError("Give freq or band, not both.")
    if band is not None:
        conn = conn.reduce_freq(band, how="mean")
    values = conn.values
    freqs = conn.freqs
    times = conn.times
    if freq is not None:
        index = _index(freqs, freq, "freq", "Hz")
        values = values[:, :, index : index + 1, :]
    elif values.shape[2] != 1:
        raise GraphInputError(
            f"The result has {values.shape[2]} frequencies. Select one with freq= or average a "
            "band with band=."
        )
    if time is not None:
        index = _index(times, time, "time", "s")
        values = values[:, :, :, index : index + 1]
    elif values.shape[3] != 1:
        raise GraphInputError(
            f"The result has {values.shape[3]} time points. Select one with time= or call "
            "conn.reduce_time() first."
        )
    return np.asarray(values[:, :, 0, 0])


def _index(axis: np.ndarray, value: float, what: str, unit: str) -> int:
    matches = np.flatnonzero(np.abs(axis - float(value)) <= SELECT_TOLERANCE)
    if matches.size == 0:
        raise GraphInputError(
            f"{what}={value} {unit} is not a coordinate of the result. Available values: "
            f"{axis[:10].tolist()}{' ...' if axis.size > 10 else ''}."
        )
    return int(matches[0])


def _distance(nodes: tuple[ChannelMeta, ...]) -> np.ndarray | None:
    from dirconn.graph.core import _distance_from_nodes

    return _distance_from_nodes(nodes)
