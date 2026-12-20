"""Figures of connectivity results.

matplotlib is an optional dependency (extra ``plot``). It is imported when a figure is drawn, never
when :mod:`dirconn` is imported. The plot code only reads the result: choosing a frequency, a band
or a time point is the only selection it does, and it says which one it took: the connectivity grid
names the slice on its colour bar (it has no title unless one is asked for), the other figures in
the title.

:func:`plot` draws a :class:`~dirconn.Connectivity` as one of :data:`PLOT_KINDS`; the figure
functions are in :mod:`dirconn.viz.matrices`, :mod:`dirconn.viz.spectra` and
:mod:`dirconn.viz.graphs`, which also has :func:`plot_null` for the result of a graph test. The
figures that need more than a result (a grouping of the nodes, the cortical surface) are in
:mod:`dirconn.viz.brain`. Structural matrices and coordinate projections are in
:mod:`dirconn.viz.structural`. All of them are re-exported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dirconn.data.result import Connectivity
from dirconn.viz.brain import (
    GUARD_CAPTION,
    MIN_DOMINANT_SHARE,
    YEO_NETWORKS,
    chord_diagram,
    degree_imbalance_map,
    dominant_networks,
    group_matrix,
    region_values,
    yeo_groups,
    yeo_networks,
)
from dirconn.viz.graphs import network_graph, plot_null
from dirconn.viz.matrices import (
    connectivity_grid,
    connectivity_grids,
    time_frequency,
    truth_comparison,
)
from dirconn.viz.spectra import directed_spectrum
from dirconn.viz.structural import structural_connectome, structural_matrix, structural_node_map

__all__ = [
    "GUARD_CAPTION",
    "MIN_DOMINANT_SHARE",
    "PLOT_KINDS",
    "YEO_NETWORKS",
    "chord_diagram",
    "connectivity_grid",
    "connectivity_grids",
    "degree_imbalance_map",
    "directed_spectrum",
    "dominant_networks",
    "group_matrix",
    "network_graph",
    "plot",
    "plot_null",
    "region_values",
    "structural_connectome",
    "structural_matrix",
    "structural_node_map",
    "time_frequency",
    "truth_comparison",
    "yeo_groups",
    "yeo_networks",
]


def plot(conn: Connectivity, kind: str = "connectivity_grid", **kwargs: Any) -> Any:
    """Draw ``conn`` as ``kind`` and return the matplotlib axes (see :meth:`Connectivity.plot`)."""
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown plot kind {kind!r}; known kinds: {', '.join(PLOT_KINDS)}.")
    return _KINDS[kind](conn, **kwargs)


_KINDS: dict[str, Callable[..., Any]] = {
    "connectivity_grid": connectivity_grid,
    "directed_spectrum": directed_spectrum,
    "truth_comparison": truth_comparison,
    "time_frequency": time_frequency,
    "network_graph": network_graph,
}
PLOT_KINDS: tuple[str, ...] = tuple(_KINDS)
