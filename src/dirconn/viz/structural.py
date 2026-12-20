"""Matrices and coordinate projections of structural connectivity.

The colour scales follow the heatmap rules (``docs/decisions/0005-heatmap-rules.md``): ``Reds``
from 0 when no value is negative, ``RdBu_r`` centred on 0 otherwise, a colour bar with an arrow on
each side where values fall outside the limits, a light-grey diagonal and no title by default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from dirconn.graph.core import COORD_UNITS, Graph
from dirconn.viz._backend import _pyplot
from dirconn.viz._scale import grid_scale
from dirconn.viz.matrices import _DIAGONAL_GREY

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

_COLOR = "#245c86"
_MISSING_COLOR = "#7a858a"
_AXES = ("x (mm)", "y (mm)", "z (mm)")


def _real_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numbers.")
    return array.astype(float, copy=False)


def _projection(graph: Graph, projection: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    if not isinstance(graph, Graph) or graph.kind != "structural":
        raise ValueError("A structural Graph is required.")
    if (
        not isinstance(projection, list | tuple)
        or len(projection) != 2
        or any(
            not isinstance(axis, int | np.integer)
            or isinstance(axis, bool | np.bool_)
            or axis not in (0, 1, 2)
            for axis in projection
        )
        or projection[0] == projection[1]
    ):
        raise ValueError("projection requires two distinct spatial axes chosen from 0, 1, and 2.")
    positions = [node.pos for node in graph.nodes]
    if any(pos is None for pos in positions):
        raise ValueError("The structural Graph must give coordinates for every node.")
    axes = (projection[0], projection[1])
    return np.asarray(positions, dtype=float)[:, axes] / COORD_UNITS["mm"], axes


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = _pyplot().subplots(layout="constrained")
    return ax


def _label_projection(ax: Axes, projection: tuple[int, int]) -> None:
    ax.set(aspect="equal", xlabel=_AXES[projection[0]], ylabel=_AXES[projection[1]])


def structural_matrix(
    weights: Any,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    vmax: float | str | None = None,
    cmap: str | Colormap | None = None,
    label: str = "weight",
) -> Axes:
    """Draw a structural matrix in its input ROI order and return the axes.

    The input must be a nonempty square, finite, symmetric, non-negative array. The diagonal is
    light grey and outside the colour scale. The scale is ``Reds`` from 0 to the highest
    off-diagonal weight, or to ``vmax`` (a positive number, or ``"p95"`` for the 95th percentile);
    the colour bar, labelled ``label``, has an arrow when weights exceed it. There is no title
    unless ``title`` is given. The matrix is the last image on the returned axes.
    """
    matrix = _real_array(weights, "weights")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("weights must be a nonempty square matrix.")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("weights must be finite and non-negative.")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("weights must be symmetric.")
    off_diagonal = ~np.eye(len(matrix), dtype=bool)
    scale = grid_scale(matrix[off_diagonal], None, vmax=vmax)
    display = np.where(off_diagonal, matrix, np.nan)

    colors = (
        _pyplot()
        .get_cmap(scale.cmap if cmap is None else cmap)
        .with_extremes(bad=str(_DIAGONAL_GREY))
    )
    ax = _axes(ax)
    image = ax.imshow(display, cmap=colors, interpolation="none", vmin=scale.vmin, vmax=scale.vmax)
    ticks = np.linspace(0, len(display) - 1, min(len(display), 6), dtype=int)
    ax.set(
        xticks=ticks,
        xticklabels=ticks + 1,
        yticks=ticks,
        yticklabels=ticks + 1,
        xlabel="ROI index",
        ylabel="ROI index",
    )
    ax.figure.colorbar(image, ax=ax, extend=scale.extend, label=label)
    if title is not None:
        ax.set_title(title)
    return ax


def structural_connectome(
    graph: Graph,
    *,
    max_edges: int,
    projection: tuple[int, int] = (0, 1),
    ax: Axes | None = None,
) -> Axes:
    """Draw a coordinate projection of an undirected structural graph and return the axes.

    All nodes are plotted at their stored coordinates in millimetres. Choose the
    horizontal and vertical coordinate axes with projection (0=x, 1=y, 2=z).
    Draw up to max_edges positive edges as straight segments, strongest first.
    Ties are resolved by ascending matrix row and column in the strict upper
    triangle. Line widths scale with log(1 + weight) among the displayed edges.
    """
    coords, dims = _projection(graph, projection)
    if graph.directed:
        raise ValueError("A connectome projection requires an undirected structural Graph.")
    if (
        not isinstance(max_edges, int | np.integer)
        or isinstance(max_edges, bool | np.bool_)
        or max_edges < 1
    ):
        raise ValueError("max_edges must be a positive integer.")
    i, j = np.triu_indices(graph.n_nodes, k=1)
    weights = graph.weights[i, j]
    present = np.flatnonzero(weights > 0)
    selected = present[np.argsort(-weights[present], kind="stable")[:max_edges]]

    ax = _axes(ax)
    if selected.size:
        from matplotlib.collections import LineCollection

        ends = np.stack((coords[i[selected]], coords[j[selected]]), axis=1)
        scaled = np.log1p(weights[selected])
        widths = 0.25 + 2.0 * (scaled - scaled.min()) / (np.ptp(scaled) or 1.0)
        ax.add_collection(LineCollection(list(ends), colors=_COLOR, linewidths=widths, alpha=0.25))
    ax.scatter(coords[:, 0], coords[:, 1], s=12, c=_COLOR, edgecolors="white", linewidths=0.35)
    _label_projection(ax, dims)
    return ax


def structural_node_map(
    values: Any,
    graph: Graph,
    *,
    projection: tuple[int, int] = (0, 1),
    ax: Axes | None = None,
    vmin: float | None = None,
    vmax: float | str | None = None,
    cmap: str | Colormap | None = None,
    label: str = "value",
) -> Axes:
    """Color each node by its value in graph order and return the axes.

    Supply one real value for each node. A NaN marks a missing measurement
    and appears as a gray cross. Coordinates and projection axes follow
    structural_connectome. The scale is ``Reds`` from 0 to the highest value
    when no value is negative, else ``RdBu_r`` centred on 0, where ``vmax`` is
    the half range and ``vmin``, if given, must be minus it. ``vmax="p95"``
    takes the 95th percentile. The colour bar, labelled ``label``, has an arrow
    where values fall outside the limits. The colored scatter is the last
    collection on the returned axes.
    """
    coords, dims = _projection(graph, projection)
    data = _real_array(values, "values")
    if data.shape != (graph.n_nodes,) or np.isinf(data).any():
        raise ValueError("Give one real value per node; use NaN to mark missing values.")
    valid = np.isfinite(data)
    scale = grid_scale(data[valid], None, vmin=vmin, vmax=vmax)

    ax = _axes(ax)
    if not valid.all():
        ax.scatter(
            coords[~valid, 0],
            coords[~valid, 1],
            s=16,
            marker="x",
            c=_MISSING_COLOR,
            linewidths=0.8,
        )
    points = ax.scatter(
        coords[valid, 0],
        coords[valid, 1],
        c=data[valid],
        cmap=scale.cmap if cmap is None else cmap,
        vmin=scale.vmin,
        vmax=scale.vmax,
        s=32,
        edgecolors="white",
        linewidths=0.55,
    )
    ax.figure.colorbar(points, ax=ax, extend=scale.extend, label=label)
    _label_projection(ax, dims)
    return ax
