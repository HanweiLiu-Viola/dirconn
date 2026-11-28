"""User-given node groups on a connectivity heatmap: order, boundaries, colour strips, legend.

Groups only ever come from the user (a mapping from node to group name); nothing here infers them.
The pure helpers (:func:`group_order`, :func:`group_spans`, :func:`group_colours`) need no
matplotlib; :func:`draw_groups` and :func:`group_handles` import it when called.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: Canonical colours of the seven networks of Yeo et al. (2011), as 0-1 RGB, keyed by the names in
#: :data:`dirconn.viz.brain.YEO_NETWORKS`. Source: the colour table of FreeSurfer's
#: ``lh.Yeo2011_7Networks_N1000.annot`` on ``fsaverage``.
YEO7_COLOURS: dict[str, tuple[float, float, float]] = {
    name: (r / 255, g / 255, b / 255)
    for name, (r, g, b) in {
        "Visual": (120, 18, 134),
        "Somatomotor": (70, 130, 180),
        "Dorsal Attention": (0, 118, 14),
        "Ventral Attention": (196, 58, 250),
        "Limbic": (220, 248, 164),
        "Frontoparietal": (230, 148, 34),
        "Default": (205, 62, 78),
    }.items()
}

#: The Okabe-Ito colour-blind safe palette, used in this order for groups that are not Yeo-7.
OKABE_ITO: tuple[str, ...] = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#000000",
)

#: Boundary lines between consecutive groups.
_BOUNDARY_COLOUR = "0.3"
_BOUNDARY_WIDTH = 0.8
_BOUNDARY_GID = "group-boundary"
#: Colour strips: width and gap to the axes in points, so that they do not depend on the
#: figure size or the number of nodes.
STRIP_WIDTH_PT = 4.0
STRIP_GAP_PT = 1.5
_STRIP_GID = "group-strip"
#: Space between a strip and the y tick labels, in points.
_LABEL_CLEARANCE_PT = 2.0


def _unique(names: Sequence[str]) -> list[str]:
    """Return ``names`` without repeats, in order of first appearance."""
    return list(dict.fromkeys(names))


def group_order(nodes: Sequence[str], groups: Mapping[str, str]) -> tuple[list[int], list[str]]:
    """Order the nodes so that each group is contiguous.

    Groups appear in the order of their first node in ``nodes``; inside a group the input order is
    kept.

    Parameters
    ----------
    nodes : sequence of str
        The node names in input order.
    groups : mapping of str to str
        Group name of each node. Keys that are not in ``nodes`` are ignored.

    Returns
    -------
    order : list of int
        Indices into ``nodes``: position ``k`` of the reordered matrix is node ``order[k]``.
    ordered_groups : list of str
        The group of each position after reordering.

    Raises
    ------
    ValueError
        If a node has no group.
    """
    missing = [node for node in nodes if node not in groups]
    if missing:
        raise ValueError(
            f"Every node needs a group; these have none: {', '.join(map(repr, missing))}."
        )
    names = _unique([groups[node] for node in nodes])
    rank = {name: k for k, name in enumerate(names)}
    order = sorted(range(len(nodes)), key=lambda i: rank[groups[nodes[i]]])  # sorted is stable
    return order, [groups[nodes[i]] for i in order]


def group_spans(ordered_groups: Sequence[str]) -> list[tuple[str, int, int]]:
    """Return ``(group, first index, last index + 1)`` for each contiguous run of a group.

    Parameters
    ----------
    ordered_groups : sequence of str
        The group of each position, as returned by :func:`group_order`.

    Returns
    -------
    list of tuple
        One ``(group, start, stop)`` per run, in order.
    """
    spans: list[tuple[str, int, int]] = []
    for index, name in enumerate(ordered_groups):
        if spans and spans[-1][0] == name:
            spans[-1] = (name, spans[-1][1], index + 1)
        else:
            spans.append((name, index, index + 1))
    return spans


def group_colours(names: Sequence[str], colours: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Choose a colour for each group.

    Parameters
    ----------
    names : sequence of str
        The group names; repeats count once.
    colours : mapping of str to colour, optional
        Explicit colours. When given, they are used as they are and must name every group.

    Returns
    -------
    dict
        Colour of each group, in order of first appearance in ``names``. Without ``colours``: the
        canonical Yeo colours (:data:`YEO7_COLOURS`) when every name is a Yeo-7 network, otherwise
        the Okabe-Ito palette (:data:`OKABE_ITO`) in order.

    Raises
    ------
    ValueError
        If ``colours`` misses a group, or if there are more than eight groups and no ``colours``.
    """
    unique = _unique(names)
    if colours is not None:
        missing = [name for name in unique if name not in colours]
        if missing:
            raise ValueError(
                f"colours= gives no colour for these groups: {', '.join(map(repr, missing))}."
            )
        return {name: colours[name] for name in unique}
    if all(name in YEO7_COLOURS for name in unique):
        return {name: YEO7_COLOURS[name] for name in unique}
    if len(unique) > len(OKABE_ITO):
        raise ValueError(
            f"{len(unique)} groups is more than the {len(OKABE_ITO)} colours of the Okabe-Ito "
            "palette; use fewer groups or give a colour for every group with colours=."
        )
    return dict(zip(unique, OKABE_ITO, strict=False))


def strip_extent_pt(strip_width: float = STRIP_WIDTH_PT, strip_gap: float = STRIP_GAP_PT) -> float:
    """Return how far a colour strip reaches out from the edge of the axes, in points.

    Use it to keep other things clear of the strips, for example
    ``ax.set_title(..., pad=rcParams["axes.titlepad"] + strip_extent_pt())`` for the top strip.

    Parameters
    ----------
    strip_width : float
        Width of a strip in points.
    strip_gap : float
        Gap between the axes and a strip in points.

    Returns
    -------
    float
        ``strip_gap + strip_width``.
    """
    return strip_gap + strip_width


def _visible(low: float, high: float, limits: tuple[float, float]) -> tuple[float, float] | None:
    """Return the part of ``[low, high]`` inside the axis ``limits``, or None if there is none."""
    low, high = max(low, min(limits)), min(high, max(limits))
    return (low, high) if high > low else None


def draw_groups(
    ax: Any,
    ordered_groups: Sequence[str],
    colours: Mapping[str, Any],
    *,
    strip_width: float = STRIP_WIDTH_PT,
    strip_gap: float = STRIP_GAP_PT,
) -> None:
    """Draw group boundaries and colour strips on a square matrix drawn with ``imshow``.

    Cell ``(i, j)`` is centred at ``x=j``, ``y=i``. A thin line separates consecutive groups across
    the whole matrix, horizontally and vertically. A strip outside the axes along the left (rows)
    and along the top (columns) is coloured by group; with ``origin="lower"`` the top strip is
    still drawn along the top edge. The strips have a fixed width and gap in points, so they look
    the same at any figure size and number of nodes. Only the rows and columns inside the axis
    limits at the time of the call get a strip segment.

    The y tick marks are removed (the strip marks the rows) and the y tick labels are padded by a
    constant, so they sit left of the strip at any figure size; the x tick labels stay below the
    matrix. The view limits are not changed. A title above the matrix needs extra room for the
    top strip: see :func:`strip_extent_pt`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes holding the matrix.
    ordered_groups : sequence of str
        The group of each row (and column), as returned by :func:`group_order`.
    colours : mapping of str to colour
        Colour of each group, for example from :func:`group_colours`.
    strip_width : float
        Width of a strip in points.
    strip_gap : float
        Gap between the axes and a strip in points.

    Raises
    ------
    ValueError
        If a group has no colour.
    """
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory, offset_copy

    missing = [name for name in _unique(ordered_groups) if name not in colours]
    if missing:
        raise ValueError(f"No colour for these groups: {', '.join(map(repr, missing))}.")

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    n = len(ordered_groups)
    low, high = -0.5, n - 0.5
    spans = group_spans(ordered_groups)

    for _, start, _ in spans[1:]:
        edge = start - 0.5
        for xdata, ydata in (([low, high], [edge, edge]), ([edge, edge], [low, high])):
            line = Line2D(xdata, ydata, color=_BOUNDARY_COLOUR, linewidth=_BOUNDARY_WIDTH)
            line.set_gid(_BOUNDARY_GID)
            ax.add_line(line)

    # Each segment is a line as thick as the strip, centred a fixed number of points outside the
    # left (x = 0) or top (y = 1) edge of the axes; along the strip it follows the data.
    centre = strip_gap + strip_width / 2
    figure = ax.figure
    left = offset_copy(
        blended_transform_factory(ax.transAxes, ax.transData), figure, x=-centre, units="points"
    )
    top = offset_copy(
        blended_transform_factory(ax.transData, ax.transAxes), figure, y=centre, units="points"
    )
    for name, start, stop in spans:
        segments = (
            (left, [0, 0], _visible(start - 0.5, stop - 0.5, ylim)),
            (top, [1, 1], _visible(start - 0.5, stop - 0.5, xlim)),
        )
        for transform, across, along in segments:
            if along is None:
                continue
            xdata, ydata = (across, list(along)) if transform is left else (list(along), across)
            line = Line2D(
                xdata,
                ydata,
                transform=transform,
                color=colours[name],
                linewidth=strip_width,
                solid_capstyle="butt",
                clip_on=False,
            )
            line.set_gid(_STRIP_GID)
            ax.add_line(line)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    pad = strip_extent_pt(strip_width, strip_gap) + _LABEL_CLEARANCE_PT
    ax.tick_params(axis="y", which="both", length=0, pad=pad)


def group_handles(colours: Mapping[str, Any]) -> list[Any]:
    """Return legend handles for the groups, in the order of ``colours``.

    Parameters
    ----------
    colours : mapping of str to colour
        Colour of each group.

    Returns
    -------
    list of matplotlib.patches.Patch
        One patch per group, labelled with the group name.
    """
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=colour, edgecolor=_BOUNDARY_COLOUR, linewidth=0.5, label=name)
        for name, colour in colours.items()
    ]
