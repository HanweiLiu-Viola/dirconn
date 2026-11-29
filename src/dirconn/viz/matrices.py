"""Matrix figures: the connectivity grid (one or several), truth against estimate, time-frequency.

The connectivity grid follows fixed rules. The colour scale comes from the value type of the
measure (:mod:`dirconn.viz._scale`): ``Reds`` from 0 for a non-negative measure, ``RdBu_r``
centred on 0 for a signed one, and the theoretical range when it is finite. Numbers, significance
marks and tick labels depend on the number of nodes only (:mod:`dirconn.viz._cells`). Node groups
come from the user (:mod:`dirconn.viz._groups`). The diagonal of a result whose sources and
targets are the same nodes is light grey; cells that are not defined are hatched. There is no
title unless one is asked for: the colour bar names the measure, how it was derived (a net
direction, a peak frequency, ...) and the selected slice.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from dirconn.data.result import Connectivity
from dirconn.viz._backend import _pyplot
from dirconn.viz._cells import FADE_ALPHA, FADE_LEGEND, draw_cells, resolve_significance, tier
from dirconn.viz._groups import (
    draw_groups,
    group_handles,
    group_order,
    group_spans,
    strip_extent_pt,
)
from dirconn.viz._groups import group_colours as _choose_group_colours
from dirconn.viz._scale import (
    Scale,
    _keeps_range,
    _step_name,
    grid_scale,
    magnitude_range,
    scale_range,
)
from dirconn.viz._scale import value_range as _method_range

#: How the shipped measures are written in the documentation; other names are shown as recorded
#: in ``provenance.method``.
DISPLAY_NAMES: dict[str, str] = {
    "adtf": "ADTF",
    "dtf": "DTF",
    "gc": "GC",
    "gpdc": "gPDC",
    "imcoh": "imcoh",
    "mtgc": "MTGC",
    "pcmci": "PCMCI",
    "pdc": "PDC",
    "psi": "PSI",
    "rpdc": "rPDC",
    "ssgc": "SSGC",
    "te": "TE",
    "tpdc": "TPDC",
    "trgc": "TRGC",
    "wdtf": "WDTF",
}

#: How a provenance step that changes the value range is named on the colour bar; any other such
#: step is named by its recorded name with "_" replaced by a space.
_STEP_LABELS: dict[str, str] = {
    "net_direction": "net direction",
    "baseline_normalise": "baseline-normalised",
    "time_reversal_asymmetry": "time-reversal asymmetry",
}
_PEAK_LABELS: dict[tuple[str, str], str] = {
    ("reduce_freq", "peak_freq"): "peak frequency",
    ("reduce_time", "peak_time"): "peak time",
}

_DIAGONAL_GREY = 0.88
_DIAGONAL_GID = "grid-diagonal"
_DIAGONAL_ZORDER = 0.5  # above the matrix image (0), below the fade overlay (1) and the marks
_MISSING_HATCH = "////"
_MISSING_INK = "0.6"
_MISSING_GID = "grid-missing"
_MISSING_ZORDER = 0.6
_MISSING_LEGEND = "hatched: not defined"
_TRUTH_COLOURS = ("white", "0.3")
_TRUTH_LEGEND = ("no connection", "true connection")
_STYLES = ("auto", "star", "dot", "fade", "none")
_TIER_MARKS = {"star_number": "star", "star_centre": "star", "dot": "dot", "none": "none"}
_SHORT_LABEL = 4  # characters; longer x labels of a small matrix are rotated
_LEGEND_PAD_PT = 6.0
_LEGEND_FONTSIZE = "small"
_SWATCH_LEVEL = 0.85  # the fade swatch shows a strong value (the upper end of a diverging map)
_MAGNITUDE_LABEL = "magnitude"  # an abs of values that could be negative
# a figure the grid makes with groups is wider: the group legend sits right of the colour bar,
# and every panel has a strip and a gap left of it
_GROUPS_FIGSIZE = (8.0, 4.8)
_GROUPS_EXTRA_PER_COLUMN = 0.8  # inches, connectivity_grids with groups
_GROUPS_EXTRA = 1.0  # inches, connectivity_grids with groups (the group legend)


def display_name(method: str) -> str:
    """Return the name of a measure as the documentation writes it (``"gpdc"`` -> ``"gPDC"``).

    Parameters
    ----------
    method : str
        The ``provenance.method`` of a result.

    Returns
    -------
    str
        The entry of :data:`DISPLAY_NAMES`, or ``method`` itself for any other name.
    """
    return DISPLAY_NAMES.get(method, method)


def _derivation(conn: Connectivity) -> tuple[str, ...]:
    """Name the provenance steps that change the value range, in history order.

    These are the steps :func:`dirconn.viz._scale.scale_range` does not keep (a net direction,
    a peak frequency, a baseline normalisation, ...), and an ``abs`` of values that could be
    negative ("magnitude"): a signed theoretical range, or a range that comes from the data (after
    a step of the first kind, or for a measure without a known range). An ``abs`` of a known
    non-negative range, or a second ``abs``, adds nothing and is not named.
    """
    method = conn.provenance.method
    current = _method_range(method) if isinstance(method, str) and method else None
    non_negative = current is not None and current[0] >= 0
    labels: list[str] = []
    for step in getattr(conn.provenance, "history", ()):
        if _keeps_range(step):
            if _step_name(step) == "abs" and not non_negative:
                labels.append(_MAGNITUDE_LABEL)
                current = None if current is None else magnitude_range(current)
                non_negative = True
            continue
        current, non_negative = None, False  # the range now comes from the data
        name = _step_name(step) if isinstance(step, Mapping) else None
        how = step.get("how") if isinstance(step, Mapping) else None
        peak = _PEAK_LABELS.get((str(name), str(how)))
        if peak is not None:
            labels.append(peak)
        elif name in _STEP_LABELS:
            labels.append(_STEP_LABELS[name])
        elif isinstance(name, str) and name:
            labels.append(name.replace("_", " "))
        else:
            labels.append("unnamed step")
    return tuple(labels)


def _measure(conn: Connectivity) -> str:
    """Name the measure and its derivation: ``"DTF"``, ``"DTF (net direction)"``."""
    derivation = _derivation(conn)
    name = display_name(conn.provenance.method)
    return f"{name} ({', '.join(derivation)})" if derivation else name


def _reduced_band_note(conn: Connectivity) -> str | None:
    """Name the band a one-frequency result was reduced over (``"8-30 Hz"``, ``"alpha band"``).

    ``None`` unless the frequency axis has length 1 and is the centre of the band of the last
    ``reduce_freq`` step in the provenance.
    """
    if conn.freqs is None or len(conn.freqs) != 1:
        return None
    for step in reversed(getattr(conn.provenance, "history", ())):
        if not isinstance(step, Mapping) or _step_name(step) != "reduce_freq":
            continue
        try:
            low, high = (float(edge) for edge in step["band"])
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isclose((low + high) / 2.0, float(conn.freqs[0])):
            return None
        name = step.get("band_name")
        return f"{name} band" if isinstance(name, str) and name else f"{low:g}-{high:g} Hz"
    return None


def _reduced_span_note(conn: Connectivity) -> str | None:
    """Name the time span a one-time-point result was reduced over (``"0-32.5 s"``).

    ``None`` unless the time axis has length 1 and is the centre of the one segment of the last
    ``reduce_time`` step in the provenance.
    """
    if not conn.is_time_resolved or len(conn.times) != 1:
        return None
    for step in reversed(getattr(conn.provenance, "history", ())):
        if not isinstance(step, Mapping) or _step_name(step) != "reduce_time":
            continue
        try:
            ((start, stop),) = [(float(a), float(b)) for a, b in step["segments"]]
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isclose((start + stop) / 2.0, float(conn.times[0])):
            return None
        return f"{start:g}-{stop:g} s"
    return None


def _nearest(axis: np.ndarray, value: float, name: str, unit: str) -> int:
    """Return the index of the ``axis`` point nearest to ``value``; refuse values off the axis."""
    if not np.isfinite(value) or value < axis[0] or value > axis[-1]:
        raise ValueError(
            f"{name}={value:g} {unit} is outside the {name} axis of the result "
            f"({axis[0]:g} to {axis[-1]:g} {unit})."
        )
    return int(np.argmin(np.abs(axis - value)))


def _time_index(conn: Connectivity, time: float | None) -> tuple[int, list[str]]:
    """Return the time index to draw (0 without a time axis) and how it was chosen."""
    if time is not None and not conn.is_time_resolved:
        raise ValueError("The result has no time axis, so time does not apply.")
    if not conn.is_time_resolved:
        return 0, []
    if time is None:
        raise ValueError("The result is time-resolved: choose one time point with time=.")
    index = _nearest(conn.times, float(time), "time", "s")
    # a result already reduced over a time span has one time, the span centre: name the span
    span_note = _reduced_span_note(conn)
    return index, [f"{conn.times[index]:g} s" if span_note is None else span_note]


class _Picked(NamedTuple):
    """The ``(source, target)`` matrix chosen from a result and how it was chosen."""

    matrix: np.ndarray
    notes: list[str]
    freq_index: int | None  # None when ``band=`` averaged the frequency axis
    time_index: int


def _select(
    conn: Connectivity,
    freq: float | None,
    band: str | Sequence[float] | None,
    time: float | None,
) -> tuple[np.ndarray, list[str]]:
    """Return the ``(source, target)`` matrix to draw and a description of how it was chosen."""
    picked = _pick(conn, freq, band, time)
    return picked.matrix, picked.notes


def _pick(
    conn: Connectivity,
    freq: float | None,
    band: str | Sequence[float] | None,
    time: float | None,
) -> _Picked:
    """Return the ``(source, target)`` matrix to draw, a description and the indices taken."""
    if freq is not None and band is not None:
        raise ValueError("Give freq or band, not both.")
    if (freq is not None or band is not None) and not conn.is_frequency_resolved:
        raise ValueError("The result has no frequency axis, so freq and band do not apply.")
    notes: list[str] = []
    values = conn.values
    freq_index: int | None = 0
    if conn.is_frequency_resolved:
        if band is not None:
            values = conn.reduce_freq(band).values
            freq_index = None
            notes.append(f"{band} band" if isinstance(band, str) else f"{band[0]:g}-{band[1]:g} Hz")
        elif freq is not None:
            freq_index = _nearest(conn.freqs, float(freq), "freq", "Hz")
            values = values[:, :, freq_index : freq_index + 1, :]
            # a result already reduced over a band has one frequency, the band centre: name the band
            band_note = _reduced_band_note(conn)
            notes.append(f"{conn.freqs[freq_index]:g} Hz" if band_note is None else band_note)
        else:
            raise ValueError(
                "The result is frequency-resolved: choose one frequency with freq= "
                "or a band with band=."
            )
    index, time_note = _time_index(conn, time)
    return _Picked(values[:, :, 0, index], notes + time_note, freq_index, index)


def _colour_scale(
    defined: np.ndarray, vmin: float | None, vmax: float | None
) -> tuple[float, float, str]:
    """Return the colour limits and the default colour map for the defined values.

    All values non-negative: a sequential scale from 0 (``Blues``). Any negative value: a diverging
    scale centred on 0 (``RdBu_r``), where ``vmax`` is the half range.
    """
    if defined.min() < 0:
        half = float(np.abs(defined).max()) if vmax is None else float(vmax)
        if vmin is not None and float(vmin) != -half:
            raise ValueError(
                "A diverging scale is centred on zero: give vmax alone (the half range), "
                "or vmin equal to -vmax."
            )
        low, high, default_cmap = -half, half, "RdBu_r"
    else:
        low = 0.0 if vmin is None else float(vmin)
        high = float(defined.max()) if vmax is None else float(vmax)
        default_cmap = "Blues"
    if high <= low:
        high = low + 1.0
    return low, high, default_cmap


def _empty_cells_transparent(plt: Any, cmap: Any, default: str) -> Any:
    """Return the colour map with a transparent "bad" colour, so undefined cells stay empty."""
    return plt.get_cmap(default if cmap is None else cmap).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))


def _pair(conn: Connectivity, source: str, target: str) -> tuple[int, int, int, int]:
    """Return the indices of ``source -> target`` and of the reverse direction in the values."""
    if source == target:
        raise ValueError(f"A node cannot be paired with itself ({source!r}).")
    for name in (source, target):
        if name not in conn.source or name not in conn.target:
            raise ValueError(
                f"{name!r} is not a node of the result (sources: {', '.join(conn.source)}; "
                f"targets: {', '.join(conn.target)})."
            )
    return (
        conn.source.index(source),
        conn.target.index(target),
        conn.source.index(target),
        conn.target.index(source),
    )


# --- one panel: what to draw ------------------------------------------------------------------


@dataclass
class _Panel:
    """One matrix ready to draw: sliced, diagonal removed, significance sliced, groups ordered."""

    matrix: np.ndarray
    sources: list[str]
    targets: list[str]
    notes: list[str]
    significant: np.ndarray | None
    legend: str | None
    ordered_groups: list[str] | None
    square: bool

    @property
    def defined(self) -> np.ndarray:
        """The values that take part in the colour scale."""
        return self.matrix[np.isfinite(self.matrix)]


def _slice_significance(mask: np.ndarray, conn: Connectivity, picked: _Picked) -> np.ndarray:
    """Return the ``(source, target)`` part of a significance mask for the slice drawn."""
    n_src, n_tgt = len(conn.source), len(conn.target)
    shape = tuple(conn.values.shape)
    if mask.shape == (n_src, n_tgt):
        return mask
    band_shape = (n_src, n_tgt, 1, shape[3])
    if picked.freq_index is None:
        if mask.shape == band_shape:
            return mask[:, :, 0, picked.time_index]
        if mask.shape == shape:
            raise ValueError(
                f"significance has the shape of the whole spectrum {shape}, but band= draws the "
                "mean over the band, and a band mean is not significant because one frequency in "
                "the band is. Test the band-reduced result (conn.reduce_freq(band)) and pass that "
                f"test result, or a mask of shape {band_shape}."
            )
        expected = f"{(n_src, n_tgt)} or {band_shape} (a test of conn.reduce_freq(band))"
    else:
        if mask.shape == shape:
            return mask[:, :, picked.freq_index, picked.time_index]
        expected = f"{(n_src, n_tgt)} or the shape of the result {shape}"
    raise ValueError(f"significance has shape {mask.shape}; it must be {expected}.")


def _prepare(
    conn: Connectivity,
    freq: float | None,
    band: str | Sequence[float] | None,
    time: float | None,
    significance: Any,
    groups: Mapping[str, str] | None,
) -> _Panel:
    """Select the slice of ``conn`` to draw and put it, its marks and its labels in order."""
    if conn.is_complex:
        raise ValueError("Complex values cannot be drawn as one matrix; take abs() or real first.")
    picked = _pick(conn, freq, band, time)
    matrix = np.array(picked.matrix, dtype=float)
    square = conn.source == conn.target
    if square:
        # a node's relation to itself is not a connection (the spectral measures define it as a
        # share of the node's own activity); grey it out and keep it out of the colour scale
        np.fill_diagonal(matrix, np.nan)
    if not np.isfinite(matrix).any():
        raise ValueError("The selected slice has no defined value, so there is nothing to draw.")
    significant = legend = None
    if significance is not None:
        mask, legend = resolve_significance(significance)
        significant = np.array(_slice_significance(mask, conn, picked), dtype=bool)
        if square:
            np.fill_diagonal(significant, False)
    sources, targets = list(conn.source), list(conn.target)
    ordered: list[str] | None = None
    if groups is not None:
        if not square:
            raise ValueError(
                "groups= needs a result whose sources and targets are the same nodes in the same "
                f"order (sources: {', '.join(sources)}; targets: {', '.join(targets)})."
            )
        order, ordered = group_order(sources, groups)
        matrix = matrix[np.ix_(order, order)]
        if significant is not None:
            significant = significant[np.ix_(order, order)]
        sources = targets = [sources[i] for i in order]
    return _Panel(matrix, sources, targets, picked.notes, significant, legend, ordered, square)


def _check_options(annotate: Any, significance_style: Any) -> None:
    """Refuse an ``annotate`` or ``significance_style`` value that has no meaning."""
    if not (isinstance(annotate, bool) or (isinstance(annotate, str) and annotate == "auto")):
        raise ValueError(f"annotate must be 'auto', True or False, got {annotate!r}.")
    if not isinstance(significance_style, str) or significance_style not in _STYLES:
        raise ValueError(
            f"significance_style must be one of {_STYLES}, got {significance_style!r}."
        )


def _bar_label(results: Sequence[Connectivity], panels: Sequence[_Panel]) -> str:
    """Name the measure(s), the derivation and the slice: ``"DTF (net direction), 8-12 Hz"``."""
    names = list(dict.fromkeys(_measure(conn) for conn in results))
    notes = [
        " / ".join(dict.fromkeys(position))
        for position in zip(*(panel.notes for panel in panels), strict=True)
    ]
    return ", ".join([" / ".join(names), *notes])


# --- one panel: drawing ---------------------------------------------------------------------


class _Drawn(NamedTuple):
    """What :func:`_draw_grid` drew that the caller still needs."""

    image: Any
    handles: list[Any]  # legend entries: hatched cells, significance


def _draw_frame(ax: Any, panel: _Panel) -> list[Any]:
    """Draw the grey diagonal, hatch undefined cells, set ticks and axis labels.

    Returns the legend entries this added (the hatched cells, if any).
    """
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Patch, Rectangle

    n_rows, n_cols = panel.matrix.shape
    ax.set_facecolor("white")
    handles: list[Any] = []
    missing = ~np.isfinite(panel.matrix)
    if panel.square:
        diagonal = np.eye(n_rows, dtype=bool)
        missing &= ~diagonal
        overlay = np.zeros((n_rows, n_cols, 4))
        overlay[diagonal] = (_DIAGONAL_GREY, _DIAGONAL_GREY, _DIAGONAL_GREY, 1.0)
        grey = ax.imshow(
            overlay,
            interpolation="nearest",
            extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5),
            aspect=ax.get_aspect(),
            zorder=_DIAGONAL_ZORDER,
        )
        grey.set_gid(_DIAGONAL_GID)
    if missing.any():
        rows, cols = np.nonzero(missing)
        hatched = PatchCollection(
            [Rectangle((j - 0.5, i - 0.5), 1.0, 1.0) for i, j in zip(rows, cols, strict=True)],
            facecolor="white",
            edgecolor=_MISSING_INK,
            linewidth=0.0,
            hatch=_MISSING_HATCH,
            zorder=_MISSING_ZORDER,
        )
        hatched.set_gid(_MISSING_GID)
        ax.add_collection(hatched, autolim=False)
        handles.append(
            Patch(
                facecolor="white",
                edgecolor=_MISSING_INK,
                linewidth=0.5,
                hatch=_MISSING_HATCH,
                label=_MISSING_LEGEND,
            )
        )
    _set_ticks(ax, panel)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    return handles


def _set_ticks(ax: Any, panel: _Panel) -> None:
    """Tick labels by node count: node names up to 60 nodes, group names above, else none."""
    n_rows, n_cols = panel.matrix.shape
    n = max(n_rows, n_cols)
    rules = tier(n)
    if rules.tick_labels:
        if n <= 6:
            longest = max(len(name) for name in panel.targets)
            rotation = 90 if longest > _SHORT_LABEL else 0
        else:
            rotation = rules.rotate_x
        size = {} if rules.tick_fontsize is None else {"fontsize": rules.tick_fontsize}
        ax.set_xticks(range(n_cols), panel.targets, rotation=rotation, **size)
        ax.set_yticks(range(n_rows), panel.sources, **size)
    elif panel.ordered_groups is not None:
        spans = group_spans(panel.ordered_groups)
        centres = [(start + stop - 1) / 2 for _, start, stop in spans]
        names = [name for name, _, _ in spans]
        ax.set_xticks(centres, names, rotation=90)
        ax.set_yticks(centres, names)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def _significance_handle(style: str, text: str, faded_colour: Any) -> Any:
    """Return the legend entry that explains the significance marks.

    The test detail, ``"(FDR-BH, α = 0.05)"``, goes on a second line, so the legend stays narrow
    and a constrained layout does not shrink the matrix to make room for it.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    head, bracket, rest = text.partition(" (")
    detail = f"\n({rest}" if bracket else ""
    if style == "fade":
        return Patch(
            facecolor=faded_colour,
            edgecolor=_MISSING_INK,
            linewidth=0.5,
            label=FADE_LEGEND + detail,
        )
    if style == "dot":
        return Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=3.0,
            color="0.1",
            label=head.removeprefix("* ") + detail,
        )
    return Line2D([], [], linestyle="none", label=head + detail)  # the text starts with the "*"


def _draw_grid(
    ax: Any,
    panel: _Panel,
    scale: Scale,
    *,
    cmap: Any,
    annotate: Any,
    significance_style: str,
    colours: Mapping[str, Any] | None,
) -> _Drawn:
    """Draw one panel under the grid rules; no colour bar, title or legend."""
    plt = _pyplot()
    n = max(panel.matrix.shape)
    rules = tier(n)
    numbers = rules.numbers if isinstance(annotate, str) else bool(annotate)
    style = _TIER_MARKS[rules.mark] if significance_style == "auto" else significance_style
    marks = None if style == "none" else panel.significant

    image = ax.imshow(
        np.ma.masked_invalid(panel.matrix),
        cmap=_empty_cells_transparent(plt, cmap, scale.cmap),
        vmin=scale.vmin,
        vmax=scale.vmax,
        interpolation="nearest",
    )
    handles = _draw_frame(ax, panel)
    draw_cells(
        ax,
        np.ma.masked_invalid(panel.matrix),
        cmap=image.get_cmap(),
        norm=image.norm,
        numbers=numbers,
        significant=marks,
        mark=style if marks is not None else "none",
    )
    if marks is not None and panel.legend is not None:
        # a strong value faded as the overlay fades it, so the swatch is coloured on every map
        strong = np.asarray(image.get_cmap()(_SWATCH_LEVEL)[:3])
        faded = (1.0 - FADE_ALPHA) * strong + FADE_ALPHA
        handles.append(_significance_handle(style, panel.legend, tuple(faded)))
    if panel.ordered_groups is not None and colours is not None:
        draw_groups(ax, panel.ordered_groups, colours)
    return _Drawn(image, handles)


# --- legends --------------------------------------------------------------------------------


def _legend_below(ax: Any, handles: Sequence[Any]) -> Any:
    """Put a legend under the x tick labels and the x axis label of ``ax``.

    The offset is measured in points, so it stays right when the figure is resized or the layout
    moves the axes. The legend is centred under the matrix; when it is wider than the matrix it
    is aligned with the right edge of the matrix and reaches out to the left, under the y tick
    labels, so it never runs into a colour bar or a legend on the right. In a figure with a
    layout engine (the user's constrained figure) the matrix is sized only when the figure is
    drawn, so the width cannot be compared here: the legend is then always aligned right, and a
    constrained layout never has to shrink the matrix or push the colour bar to make room for it.
    """
    from matplotlib.transforms import ScaledTranslation

    figure = ax.figure
    axis = ax.xaxis.get_tightbbox()
    depth = 0.0 if axis is None else max(0.0, ax.bbox.y0 - axis.y0)
    offset = depth * 72.0 / figure.dpi + _LEGEND_PAD_PT
    transform = ax.transAxes + ScaledTranslation(0.0, -offset / 72.0, figure.dpi_scale_trans)

    def place(loc: str, x: float) -> Any:
        return ax.legend(
            handles=list(handles),
            loc=loc,
            bbox_to_anchor=(x, 0.0),
            bbox_transform=transform,
            frameon=False,
            fontsize=_LEGEND_FONTSIZE,
            borderaxespad=0.0,
        )

    if figure.get_layout_engine() is not None:
        return place("upper right", 1.0)
    legend = place("upper center", 0.5)
    ax.apply_aspect()  # the matrix keeps its aspect: measure the box it is drawn in
    if legend.get_window_extent().width > ax.get_position().width * figure.bbox.width:
        legend = place("upper right", 1.0)
    return legend


def _legend_outside(figure: Any, handles: Sequence[Any], ncols: int = 1) -> Any:
    """Put a legend at the bottom of a figure with a constrained layout, which makes room for it.

    Used when the function made the figure: the legend then spans the figure, below the matrix,
    its labels and the colour bar, whatever the figure size.
    """
    return figure.legend(
        handles=list(handles),
        loc="outside lower center",
        ncols=ncols,
        frameon=False,
        fontsize=_LEGEND_FONTSIZE,
    )


def _legend_right(anchor: Any, handles: Sequence[Any], title: str | None) -> Any:
    """Put a legend right of ``anchor`` (a colour bar or the matrix), clear of its labels.

    The legend belongs to ``anchor``, so a constrained layout makes room for it.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.legend import Legend
    from matplotlib.transforms import ScaledTranslation

    plt = _pyplot()
    figure = anchor.figure
    reach = max(0.0, anchor.get_tightbbox().x1 - anchor.bbox.x1) * 72.0 / figure.dpi
    # room for one more character per tick label, in case the layout picks other colour-bar ticks
    spare = FontProperties(size=plt.rcParams["ytick.labelsize"]).get_size_in_points()
    offset = reach + spare + _LEGEND_PAD_PT
    transform = anchor.transAxes + ScaledTranslation(offset / 72.0, 0.0, figure.dpi_scale_trans)
    legend = Legend(
        anchor,
        list(handles),
        [handle.get_label() for handle in handles],
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        bbox_transform=transform,
        title=title,
        frameon=False,
        fontsize=_LEGEND_FONTSIZE,
        title_fontproperties={"size": _LEGEND_FONTSIZE},
        borderaxespad=0.0,
    )
    anchor.add_artist(legend)
    # add_artist clips the legend to the axes, which keeps it out of the constrained layout
    legend.set_clip_on(False)
    return legend


def _title(ax: Any, text: str, panel: _Panel) -> None:
    """Set a title that clears the top group strip."""
    pad = _pyplot().rcParams["axes.titlepad"]
    if panel.ordered_groups is not None:
        pad += strip_extent_pt()
    ax.set_title(text, pad=pad)


# --- public figures -------------------------------------------------------------------------


def connectivity_grid(
    conn: Connectivity,
    *,
    freq: float | None = None,
    band: str | Sequence[float] | None = None,
    time: float | None = None,
    ax: Any = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | str | None = None,
    colorbar: bool = True,
    label: str | None = None,
    title: str | None = None,
    annotate: bool | str = "auto",
    significance: Any = None,
    significance_style: str = "auto",
    groups: Mapping[str, str] | None = None,
    groups_title: str | None = None,
    group_colours: Mapping[str, Any] | None = None,
) -> Any:
    """Draw one ``(source, target)`` matrix: row ``i`` is source ``i``, column ``j`` target ``j``.

    Parameters
    ----------
    conn : Connectivity
        The result. Complex values are refused.
    freq : float, optional
        Frequency in Hz (the nearest bin); a frequency-resolved result needs ``freq`` or ``band``.
    band : str or (float, float), optional
        A name from ``BANDS`` or ``(fmin, fmax)``: the mean over the band.
    time : float, optional
        Time in s (the nearest point); a time-resolved result needs it.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; by default a new figure with a constrained layout (8 x 4.8 in with
        ``groups``, which adds a group legend on the right).
    cmap : str or Colormap, optional
        Replaces the default colour map (``Reds`` for a non-negative measure, ``RdBu_r`` for a
        signed one).
    vmin : float, optional
        Lower colour limit. By default the lower end of the theoretical range of the measure
        when it is finite (DTF, PDC: 0; imcoh: -1), else 0 (or minus the largest magnitude). On
        a signed scale it must be minus ``vmax``.
    vmax : float or "p95", optional
        Upper colour limit. By default the upper end of the theoretical range when it is finite
        (DTF, PDC, imcoh: 1), else the data maximum (the largest magnitude on a signed scale).
        ``"p95"`` takes the 95th percentile of the drawn values. On a signed scale ``vmax`` is
        the half range. The colour bar has an arrow where drawn values fall outside the limits.
    colorbar : bool
        Add a colour bar.
    label : str, optional
        Colour-bar label; by default the measure, the steps of its provenance that change the
        value range, and the slice, for example ``"PDC, 13-20 Hz"`` or ``"DTF (net direction),
        8-12 Hz"``. A result already reduced over a band (one frequency, the band centre) is
        named by that band, and one reduced over a time span (one time, the span centre) by that
        span: ``"ADTF, 8-30 Hz, 0-32.5 s"``. An ``abs`` of values that could be negative (a
        signed measure, or a range from the data) is named ``"magnitude"``: ``"imcoh (magnitude),
        alpha band"``, ``"DTF (net direction, magnitude), 8-12 Hz"``.
    title : str, optional
        Title above the matrix; none by default.
    annotate : {"auto", True, False}
        Write the value in each cell. ``"auto"``: up to 6 nodes.
    significance : ndarray of bool or test result, optional
        Cells to mark. A mask of shape ``(source, target)``, or of the shape of ``conn.values``,
        sliced at the frequency and time drawn. A test result (anything with ``alpha`` and
        ``significant()``) gives its FDR-BH mask at its own ``alpha``. The correction family is
        the whole tested result (every frequency and time), and the slice is taken from that
        mask, never corrected again. With ``band=``, test the band-reduced result
        (``conn.reduce_freq(band)``); a mask over the whole spectrum is refused. The diagonal is
        never marked.
    significance_style : {"auto", "star", "dot", "fade", "none"}
        ``"auto"``: a ``*`` up to 20 nodes (next to the number up to 6), a dot up to 60, nothing
        above. ``"fade"`` pales the cells that are not significant.
    groups : mapping of str to str, optional
        Group of every node; needs the same sources and targets. Rows and columns are reordered
        so each group is contiguous, with boundary lines and colour strips; above 60 nodes the
        ticks name the groups.
    groups_title : str, optional
        Title of the group legend.
    group_colours : mapping of str to colour, optional
        Colour of every group; by default the Yeo-7 colours when every group is a Yeo-7 network,
        else the Okabe-Ito palette.

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the matrix.

    Notes
    -----
    The diagonal of a result whose sources and targets are the same nodes is light grey and out
    of the colour scale, also where the estimator defines it; other undefined cells are hatched.
    Numbers, marks and tick labels depend on the number of nodes only, never on the figure size.
    The legends (significance, hatched cells) go under the matrix (at the bottom of the figure
    when the function makes it), the group legend right of the colour bar.
    """
    _check_options(annotate, significance_style)
    panel = _prepare(conn, freq, band, time, significance, groups)
    scale = grid_scale(panel.defined, scale_range(conn), vmin=vmin, vmax=vmax)
    colours = (
        None
        if panel.ordered_groups is None
        else _choose_group_colours(panel.ordered_groups, group_colours)
    )

    made = ax is None
    if made:
        size = {} if colours is None else {"figsize": _GROUPS_FIGSIZE}
        _, ax = _pyplot().subplots(layout="constrained", **size)
    drawn = _draw_grid(
        ax,
        panel,
        scale,
        cmap=cmap,
        annotate=annotate,
        significance_style=significance_style,
        colours=colours,
    )
    if title is not None:
        _title(ax, title, panel)
    anchor = ax
    if colorbar:
        bar = ax.figure.colorbar(
            drawn.image,
            ax=ax,
            extend=scale.extend,
            label=_bar_label([conn], [panel]) if label is None else label,
        )
        anchor = bar.ax
    if colours is not None:
        _legend_right(anchor, group_handles(colours), groups_title)
    if drawn.handles:
        if made:
            _legend_outside(ax.figure, drawn.handles)
        else:
            _legend_below(ax, drawn.handles)
    return ax


def _range_text(value_range: tuple[float, float] | None) -> str:
    """Write a theoretical range for an error message."""
    return "range unknown" if value_range is None else f"({value_range[0]:g}, {value_range[1]:g})"


def _check_shared_range(results: Sequence[Connectivity]) -> tuple[float, float] | None:
    """Return the theoretical range all results share; refuse results that cannot share a bar.

    Results share a colour bar when their theoretical ranges are the same and finite at both
    ends (DTF and PDC: 0 to 1), or when they are the same measure with the same derivation (the
    key ``(method, derivation)`` the bar label names) and the same range. An unbounded range is
    no fixed scale: GC and rPDC, both 0 to inf, do not share a bar.
    """
    ranges = [scale_range(conn) for conn in results]
    keys = [(conn.provenance.method, _derivation(conn)) for conn in results]
    first_range, first_key = ranges[0], keys[0]

    def fixed(value_range: tuple[float, float] | None) -> bool:
        return value_range is not None and all(math.isfinite(edge) for edge in value_range)

    shared = all(
        value_range == first_range and (fixed(value_range) or key == first_key)
        for value_range, key in zip(ranges, keys, strict=True)
    )
    if not shared:
        listed = "; ".join(
            dict.fromkeys(
                f"{_measure(conn)}: {_range_text(value_range)}"
                for conn, value_range in zip(results, ranges, strict=True)
            )
        )
        raise ValueError(
            f"These results cannot share one colour bar ({listed}). Results share a bar only "
            "when their theoretical ranges are the same and finite (DTF and PDC: 0 to 1), or when "
            "they are the same measure with the same derivation. Draw them separately."
        )
    return first_range


def _panel_titles(results: Sequence[Connectivity], panels: Sequence[_Panel]) -> list[str]:
    """Default panel titles: the display names, made distinct where two or more are the same.

    Panels that share a display name are named by their measure (with its derivation) and the
    slice notes that differ between them; when nothing differs, the plain name stays.
    """
    titles = [display_name(conn.provenance.method) for conn in results]
    for title in dict.fromkeys(titles):
        group = [index for index, text in enumerate(titles) if text == title]
        if len(group) < 2:
            continue
        notes = [panels[index].notes for index in group]
        differing = [
            k
            for k in range(max(len(entry) for entry in notes))
            if len({tuple(entry[k : k + 1]) for entry in notes}) > 1
        ]
        named = [
            ", ".join([_measure(results[index]), *(entry[k] for k in differing if k < len(entry))])
            for index, entry in zip(group, notes, strict=True)
        ]
        if len(set(named)) > 1:
            for index, text in zip(group, named, strict=True):
                titles[index] = text
    return titles


def connectivity_grids(
    results: Sequence[Connectivity],
    names: Sequence[str] | None = None,
    *,
    ncols: int | None = None,
    freq: float | None = None,
    band: str | Sequence[float] | None = None,
    time: float | None = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | str | None = None,
    label: str | None = None,
    annotate: bool | str = "auto",
    significance: Sequence[Any] | None = None,
    significance_style: str = "auto",
    groups: Mapping[str, str] | None = None,
    groups_title: str | None = None,
    group_colours: Mapping[str, Any] | None = None,
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw several results side by side, one panel each, on one shared colour scale.

    Every panel follows the rules of :func:`connectivity_grid`; the slice options apply to all.

    Parameters
    ----------
    results : sequence of Connectivity
        The results. They share the colour bar only when their measures have the same finite
        theoretical range (DTF and PDC: 0 to 1), or when they are the same measure with the same
        derivation (two DTF net directions; not GC and rPDC, whose ranges are unbounded, nor a
        net direction and a peak frequency).
    names : sequence of str, optional
        One short title per panel; by default the name of each measure. When several panels
        would get the same name, each also names what sets it apart from the others: its
        derivation or its slice (``"DTF, 22 Hz"`` and ``"DTF, beta band"``).
    ncols : int, optional
        Panels per row; by default up to three.
    freq, band, time, cmap, vmin, label, annotate, significance_style, groups, groups_title, \
group_colours
        As in :func:`connectivity_grid`. The colour scale is computed from the values of all
        panels together.
    vmax : float or "p95", optional
        As in :func:`connectivity_grid`, over the values of all panels.
    significance : sequence, optional
        One entry per result: a mask, a test result or None.
    figsize : (float, float), optional
        Width and height of the figure in inches; by default 3.4 in per column plus 1.6 in (with
        ``groups``: 4.2 in per column plus 2.6 in, for the strips and the group legend), and
        3.2 in per row plus 0.8 in. Give a larger figure when long node names or the numbers in
        the cells need more room; the numbers, marks and tick labels keep their sizes.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        One axes per result, in order.

    Raises
    ------
    ValueError
        If the results do not share a theoretical range, or ``names`` or ``significance`` do not
        have one entry per result.
    """
    results = list(results)
    if not results:
        raise ValueError("Give at least one result.")
    count = len(results)
    titles: list[str] | None = None
    if names is not None:
        titles = [str(name) for name in names]
        if len(titles) != count:
            raise ValueError(f"names: give one name per result ({count}), got {len(titles)}.")
    tests = [None] * count if significance is None else list(significance)
    if len(tests) != count:
        raise ValueError(
            f"significance: give one per result ({count}; a mask, a test result or None), "
            f"got {len(tests)}."
        )
    if ncols is not None and (isinstance(ncols, bool) or int(ncols) != ncols or ncols < 1):
        raise ValueError(f"ncols must be a positive integer, got {ncols!r}.")
    _check_options(annotate, significance_style)
    shared_range = _check_shared_range(results)
    panels = [
        _prepare(conn, freq, band, time, test, groups)
        for conn, test in zip(results, tests, strict=True)
    ]
    if titles is None:
        titles = _panel_titles(results, panels)
    scale = grid_scale(
        np.concatenate([panel.defined for panel in panels]), shared_range, vmin=vmin, vmax=vmax
    )
    colours = None
    if groups is not None:
        every = [name for panel in panels for name in panel.ordered_groups or ()]
        colours = _choose_group_colours(every, group_colours)

    columns = min(count, 3) if ncols is None else int(ncols)
    rows = math.ceil(count / columns)
    if figsize is None:
        width = 3.4 * columns + 1.6
        if groups is not None:
            width += _GROUPS_EXTRA_PER_COLUMN * columns + _GROUPS_EXTRA
        figsize = (width, 3.2 * rows + 0.8)
    figure, grid = _pyplot().subplots(
        rows,
        columns,
        figsize=figsize,
        layout="constrained",
        squeeze=False,
    )
    cells = list(grid.ravel())
    for unused in cells[count:]:
        unused.remove()
    axes = cells[:count]
    handles: dict[str, Any] = {}
    images = []
    for ax, panel, text in zip(axes, panels, titles, strict=True):
        drawn = _draw_grid(
            ax,
            panel,
            scale,
            cmap=cmap,
            annotate=annotate,
            significance_style=significance_style,
            colours=colours,
        )
        _title(ax, text, panel)
        images.append(drawn.image)
        for handle in drawn.handles:
            handles.setdefault(handle.get_label(), handle)
    bar = figure.colorbar(
        images[0],
        ax=axes,
        extend=scale.extend,
        label=_bar_label(results, panels) if label is None else label,
    )
    if colours is not None:
        _legend_right(bar.ax, group_handles(colours), groups_title)
    if handles:
        _legend_outside(figure, list(handles.values()), ncols=len(handles))
    out = np.empty(count, dtype=object)
    out[:] = axes
    return out


def _draw_truth(ax: Any, panel: _Panel, colours: Mapping[str, Any] | None) -> None:
    """Draw the truth in two colours (no connection, true connection), with its legend."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    matrix = panel.matrix
    present = np.where(np.isfinite(matrix), (matrix != 0).astype(float), np.nan)
    ax.imshow(
        np.ma.masked_invalid(present),
        cmap=ListedColormap(list(_TRUTH_COLOURS)).with_extremes(bad=(0.0, 0.0, 0.0, 0.0)),
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    handles = [
        Patch(facecolor=colour, edgecolor=_MISSING_INK, linewidth=0.5, label=text)
        for colour, text in zip(_TRUTH_COLOURS, _TRUTH_LEGEND, strict=True)
    ]
    handles += _draw_frame(ax, panel)
    if panel.ordered_groups is not None and colours is not None:
        draw_groups(ax, panel.ordered_groups, colours)
    _legend_below(ax, handles)


def truth_comparison(
    conn: Connectivity,
    *,
    truth: Connectivity,
    freq: float | None = None,
    band: str | Sequence[float] | None = None,
    time: float | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Draw the truth (left) and the estimate (right) as two matrices of the same nodes.

    Parameters
    ----------
    conn : Connectivity
        The estimate. It is drawn by :func:`connectivity_grid` under the grid rules.
    truth : Connectivity
        The true connections, on the nodes and the frequency and time axes of ``conn``: take it
        from ``SimulatedData.truth_at(freqs=conn.freqs, times=conn.times)``. It is drawn in two
        colours: white where there is no connection, dark grey where there is one (any non-zero
        value of the slice, so with ``band=`` an edge present at any frequency of the band),
        with a two-entry legend, no colour bar and no numbers.
    freq : float, optional
        Frequency in Hz (the nearest bin), for both panels.
    band : str or (float, float), optional
        A name from ``BANDS`` or ``(fmin, fmax)``, for both panels.
    time : float, optional
        Time in s (the nearest point), for both panels.
    ax : pair of matplotlib.axes.Axes, optional
        The axes of the truth and of the estimate; by default a new figure with a constrained
        layout.
    **kwargs
        Passed to :func:`connectivity_grid` for the estimate: ``annotate``, ``significance``,
        ``significance_style``, ``vmin``, ``vmax``, ``cmap``, ``label``, ``groups``, ... With
        ``groups`` both panels are reordered and marked, in the same group colours.

    Returns
    -------
    (matplotlib.axes.Axes, matplotlib.axes.Axes)
        The axes of the truth and of the estimate. Neither has a title.

    Raises
    ------
    ValueError
        If the truth is not on the nodes or the axes of ``conn``, or ``ax`` is not two axes.
    """
    if truth.source != conn.source or truth.target != conn.target:
        raise ValueError(
            "The truth and the estimate must have the same nodes in the same order "
            f"(truth: {', '.join(truth.source)}; estimate: {', '.join(conn.source)})."
        )
    same_freqs = truth.is_frequency_resolved == conn.is_frequency_resolved and (
        not conn.is_frequency_resolved or np.array_equal(truth.freqs, conn.freqs)
    )
    same_times = truth.is_time_resolved == conn.is_time_resolved and (
        not conn.is_time_resolved or np.array_equal(truth.times, conn.times)
    )
    if not (same_freqs and same_times):
        raise ValueError(
            "The truth is not on the frequency and time axes of the estimate; "
            "use SimulatedData.truth_at(freqs=estimate.freqs, times=estimate.times)."
        )
    if ax is None:
        _, axes = _pyplot().subplots(1, 2, figsize=(10.0, 4.5), layout="constrained")
    else:
        try:
            axes = list(ax)
        except TypeError:
            axes = []
        if len(axes) != 2:
            raise ValueError("Give two axes (truth, estimate) or none.")
    groups = kwargs.get("groups")
    panel = _prepare(truth, freq, band, time, None, groups)
    colours = None
    if panel.ordered_groups is not None:
        colours = _choose_group_colours(panel.ordered_groups, kwargs.get("group_colours"))
        kwargs["group_colours"] = colours
    right = connectivity_grid(conn, freq=freq, band=band, time=time, ax=axes[1], **kwargs)
    _draw_truth(axes[0], panel, colours)
    return axes[0], right


def time_frequency(
    conn: Connectivity,
    *,
    source: str,
    target: str,
    ax: Any = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
) -> Any:
    """Draw one pair as a panel: frequency on the vertical axis, time on the horizontal axis."""
    if conn.is_complex:
        raise ValueError("Complex values cannot be drawn as a panel; take abs() or real first.")
    if not conn.is_frequency_resolved:
        raise ValueError("The result has no frequency axis, so there is no time-frequency panel.")
    if not conn.is_time_resolved:
        raise ValueError("The result has no time axis, so there is no time-frequency panel.")
    if conn.freqs.shape[0] < 2 or conn.times.shape[0] < 2:
        raise ValueError("A time-frequency panel needs at least two frequencies and two times.")
    i, j, _, _ = _pair(conn, source, target)
    panel = conn.values[i, j]  # (frequency, time)
    defined = panel[np.isfinite(panel)]
    if defined.size == 0:
        raise ValueError("The pair has no defined value, so there is nothing to draw.")
    low, high, default_cmap = _colour_scale(defined, vmin, vmax)

    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    colours = _empty_cells_transparent(plt, cmap, default_cmap)
    mesh = ax.pcolormesh(
        conn.times,
        conn.freqs,
        np.ma.masked_invalid(panel),
        cmap=colours,
        vmin=low,
        vmax=high,
        shading="nearest",
    )
    ax.set_facecolor("0.85")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(f"{conn.provenance.method}, {source} → {target}")
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax)
    return ax
