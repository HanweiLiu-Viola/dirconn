"""Numbers and significance marks in the cells of a connectivity heatmap.

The defaults depend on the number of nodes only, never on the rendered size of the figure:

========  ===============  ==========================  ==========================
nodes     numbers          significance mark            tick labels
========  ===============  ==========================  ==========================
<= 6      yes              ``*`` at the number's        all, x not rotated
                           upper right
7 - 20    no               ``*`` in the cell centre     all, x rotated 90 degrees
21 - 60   no               small dot in the centre      all, smaller font
> 60      no               none ("dot", "fade" on       none
                           request)
========  ===============  ==========================  ==========================

Negative numbers are written with the minus sign U+2212, never the ASCII hyphen. Undefined (NaN)
cells never get a number or a mark. Only the helpers that draw need matplotlib, and they receive
the axes, colour map and norm from the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

FADE_LEGEND: str = "faded: not significant"

MINUS = "−"
NUMBER_FONTSIZE = 7.5
STAR_FONTSIZE = 10.0
STAR_DROP = 0.12  # a centred "*" sits high in its line box; lower it so it looks centred
DOT_SIZE = 6.0  # points squared
FADE_ALPHA = 0.6
FADE_ZORDER = 1.0  # above the matrix image (zorder 0), below text and marks
TEXT_ZORDER = 3.0
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # luminance weights, applied to the RGB
MARKS: tuple[str, ...] = ("star", "dot", "fade", "none")


def format_value(x: float) -> str:
    """Write a cell value with two significant digits and at least two decimals.

    Parameters
    ----------
    x : float
        A finite value.

    Returns
    -------
    str
        For example ``"0.66"``, ``"0.40"``, ``"0.0048"``, ``"12.35"``. Values smaller than 0.001
        in size are ``"<0.001"`` or ``">−0.001"``, exactly zero is ``"0"``; negative values use
        the minus sign U+2212, and ``"-0.00"`` never appears.
    """
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f"Only finite values can be written in a cell, got {value}.")
    size = abs(value)
    if size == 0.0:
        return "0"
    if size < 0.001:
        return "<0.001" if value > 0 else f">{MINUS}0.001"
    # the magnitude after rounding to two significant digits, so 0.0995 gives "0.10", not "0.100"
    rounded = float(f"{size:.1e}")
    places = max(2, 1 - math.floor(math.log10(rounded)))
    text = f"{size:.{places}f}"
    return text if value > 0 else MINUS + text


@dataclass(frozen=True)
class Tier:
    """Default cell annotations and tick labels for a heatmap of a given number of nodes.

    Attributes
    ----------
    numbers : bool
        Write the value in each defined cell.
    mark : str
        ``"star_number"`` (a ``*`` at the number's upper right), ``"star_centre"``, ``"dot"`` or
        ``"none"``. Both star tiers are ``mark="star"`` in :func:`draw_cells`.
    rotate_x : int
        Rotation of the x tick labels in degrees, 0 or 90.
    tick_fontsize : float or None
        Tick label size in points; None keeps the matplotlib default.
    tick_labels : bool
        Whether the node names are written as tick labels at all.
    """

    numbers: bool
    mark: str
    rotate_x: int
    tick_fontsize: float | None
    tick_labels: bool


def tier(n: int) -> Tier:
    """Return the default annotations for a heatmap of ``n`` nodes.

    Parameters
    ----------
    n : int
        Number of nodes (the larger side of the matrix), at least 1.

    Returns
    -------
    Tier
        Up to 6 nodes numbers and a ``*`` next to them, up to 20 a centred ``*``, up to 60 a dot
        and tick labels of ``max(4, 9 - n / 10)`` points, above 60 no marks and no tick labels.
        The x labels are rotated from 7 nodes on; whether long labels of a small matrix need
        rotating is the caller's decision.
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"A heatmap needs at least one node, got {n}.")
    if n <= 6:
        return Tier(True, "star_number", 0, None, True)
    if n <= 20:
        return Tier(False, "star_centre", 90, None, True)
    if n <= 60:
        return Tier(False, "dot", 90, max(4.0, 9.0 - n / 10), True)
    return Tier(False, "none", 90, None, False)


def ink(rgba: Any) -> str:
    """Return the colour for text or marks on a cell of colour ``rgba``.

    Parameters
    ----------
    rgba : sequence of float
        RGB or RGBA in ``[0, 1]``.

    Returns
    -------
    str
        ``"white"`` when the relative luminance ``0.2126 R + 0.7152 G + 0.0722 B`` is below 0.5,
        otherwise the near-black ``"0.1"``.
    """
    rgb = np.asarray(tuple(rgba)[:3], dtype=float)
    return "white" if float(rgb @ LUMINANCE) < 0.5 else "0.1"


def resolve_significance(significance: Any) -> tuple[np.ndarray, str]:
    """Return a boolean significance mask and the legend text that explains it.

    Parameters
    ----------
    significance : ndarray of bool or test result
        A boolean mask, returned as given, or a dirconn test result (any object with ``alpha``
        and ``significant()``, such as the ``Correctable`` results), whose
        ``significant(method="fdr_bh")`` at its own ``alpha`` is returned. Slicing a frequency or
        time out of the mask is the caller's job.

    Returns
    -------
    mask : ndarray of bool
    legend : str
        ``"* significant (FDR-BH, α = 0.05)"`` for a test result, ``"* significant"`` for a mask.
    """
    if callable(getattr(significance, "significant", None)) and hasattr(significance, "alpha"):
        mask = np.asarray(significance.significant(method="fdr_bh"))
        if mask.dtype != bool:
            raise TypeError(f"significant() returned {mask.dtype}, not a boolean mask.")
        return mask, f"* significant (FDR-BH, α = {float(significance.alpha):g})"
    if isinstance(significance, np.ndarray | list | tuple):
        mask = np.asarray(significance)
        if mask.dtype == bool:
            return mask, "* significant"
    raise TypeError(
        "significance must be a boolean mask or a test result with .significant(), "
        f"got {type(significance).__name__}"
        + (f" of {np.asarray(significance).dtype}" if isinstance(significance, np.ndarray) else "")
        + "."
    )


def draw_cells(
    ax: Any,
    matrix: np.ndarray,
    *,
    cmap: Any,
    norm: Any,
    numbers: bool,
    significant: np.ndarray | None,
    mark: str,
) -> None:
    """Write numbers and significance marks on a matrix drawn with ``imshow``.

    Cell ``(i, j)`` is centred at ``x = j``, ``y = i`` (the default extent of ``imshow``). Each
    number and mark takes the colour :func:`ink` chooses for its cell; undefined cells
    (non-finite or masked) get neither.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes holding the image.
    matrix : ndarray or masked array
        The values shown, shape ``(n_rows, n_cols)``; NaN, ±inf and masked entries are undefined.
    cmap, norm : matplotlib colormap and normalisation
        The ones the image was drawn with, so the ink matches the cell colour.
    numbers : bool
        Write :func:`format_value` of each defined cell.
    significant : ndarray of bool or None
        Same shape as ``matrix``. None draws no marks, whatever ``mark`` is.
    mark : {"star", "dot", "fade", "none"}
        ``"star"`` puts one ``*`` at the upper right of the number (anchored to the number, so
        it never overlaps however long the number is) or, without numbers, in the cell centre.
        ``"dot"`` puts a small dot in the centre. ``"fade"`` lays one image over the matrix
        that is white at alpha 0.6 on the non-significant defined cells and transparent
        elsewhere (see :data:`FADE_LEGEND`); numbers stay above it, and a number in a faded cell
        takes the ink of the faded colour. The view limits of the axes are kept.
    """
    if mark not in MARKS:
        raise ValueError(f"mark must be one of {MARKS}, got {mark!r}.")
    values = np.asarray(np.ma.filled(np.ma.asarray(matrix, dtype=float), np.nan), dtype=float)
    if values.ndim != 2:
        raise ValueError(f"matrix must be two-dimensional, got shape {values.shape}.")
    defined = np.isfinite(values)
    if significant is None:
        mark = "none"
        hit = np.zeros(values.shape, dtype=bool)
    else:
        hit = np.asarray(significant)
        if hit.dtype != bool:
            raise TypeError(f"significant must be a boolean mask, got {hit.dtype}.")
        if hit.shape != values.shape:
            raise ValueError(
                f"significant has shape {hit.shape}, the matrix has shape {values.shape}."
            )
        hit = hit & defined
    if not numbers and mark == "none":
        return

    colours = np.asarray(cmap(norm(values)), dtype=float).reshape(*values.shape, 4)
    if mark == "fade":
        faded = defined & ~hit
        overlay = np.ones((*values.shape, 4))
        overlay[..., 3] = np.where(faded, FADE_ALPHA, 0.0)
        n_rows, n_cols = values.shape
        # the overlay's extent would flip an autoscaled view of a matrix drawn with
        # origin="lower"; keep the limits the axes had (and their autoscale setting)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.imshow(
            overlay,
            interpolation="nearest",
            extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5),
            aspect=ax.get_aspect(),
            zorder=FADE_ZORDER,
        )
        ax.set_xlim(xlim, auto=None)
        ax.set_ylim(ylim, auto=None)
        colours[faded, :3] = (1.0 - FADE_ALPHA) * colours[faded, :3] + FADE_ALPHA
    luminance = colours[..., :3] @ LUMINANCE
    inks = np.where(luminance < 0.5, "white", "0.1")

    if mark == "dot":
        rows, cols = np.nonzero(hit)
        if rows.size:
            size = DOT_SIZE * min(1.0, 30.0 / max(values.shape))
            ax.scatter(
                cols,
                rows,
                s=size,
                marker="o",
                color=list(inks[rows, cols]),
                linewidths=0.0,
                zorder=TEXT_ZORDER,
            )
    cells = defined if numbers else (hit if mark == "star" else np.zeros_like(hit))
    for i, j in zip(*np.nonzero(cells), strict=True):
        colour_ink = str(inks[i, j])
        label = None
        if numbers:
            label = ax.text(
                j,
                i,
                format_value(values[i, j]),
                ha="center",
                va="center",
                fontsize=NUMBER_FONTSIZE,
                color=colour_ink,
                zorder=TEXT_ZORDER,
            )
        if mark != "star" or not hit[i, j]:
            continue
        star = {
            "fontsize": STAR_FONTSIZE,
            "fontweight": "bold",
            "color": colour_ink,
            "va": "center",
            "zorder": TEXT_ZORDER,
        }
        if label is not None:
            ax.annotate(
                "*",
                xy=(1, 1),
                xycoords=label,
                xytext=(0.5, -1),
                textcoords="offset points",
                ha="left",
                **star,
            )
        else:
            ax.text(j, i + STAR_DROP, "*", ha="center", **star)
