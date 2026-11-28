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
    r, g, b = (float(c) for c in tuple(rgba)[:3])
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "0.1"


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

    Cell ``(i, j)`` is centred at ``x = j``, ``y = i``. Each number and mark takes the colour
    :func:`ink` chooses for its cell; undefined (NaN) cells get neither.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes holding the image.
    matrix : ndarray
        The values shown, shape ``(n_rows, n_cols)``; NaN marks undefined cells.
    cmap, norm : matplotlib colormap and normalisation
        The ones the image was drawn with, so the ink matches the cell colour.
    numbers : bool
        Write :func:`format_value` of each defined cell.
    significant : ndarray of bool or None
        Same shape as ``matrix``. None draws no marks, whatever ``mark`` is.
    mark : {"star", "dot", "fade", "none"}
        ``"star"`` puts one ``*`` at the upper right of the number (anchored to the number, so
        it never overlaps however long the number is) or, without numbers, in the cell centre.
        ``"dot"`` puts a small dot in the centre. ``"fade"`` covers the non-significant defined
        cells with white at alpha 0.6 (see :data:`FADE_LEGEND`); a number in a faded cell takes
        the ink of the faded colour.
    """
    if mark not in MARKS:
        raise ValueError(f"mark must be one of {MARKS}, got {mark!r}.")
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"matrix must be two-dimensional, got shape {values.shape}.")
    defined = ~np.isnan(values)
    if significant is None:
        mark = "none"
        hit = np.zeros(values.shape, dtype=bool)
    else:
        hit = np.asarray(significant, dtype=bool)
        if hit.shape != values.shape:
            raise ValueError(
                f"significant has shape {hit.shape}, the matrix has shape {values.shape}."
            )
        hit = hit & defined

    from matplotlib.patches import Rectangle

    dots: list[tuple[int, int, str]] = []
    for i, j in zip(*np.nonzero(defined), strict=True):
        colour = np.asarray(cmap(norm(values[i, j])), dtype=float)
        faded = mark == "fade" and not hit[i, j]
        if faded:
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    facecolor="white",
                    edgecolor="none",
                    linewidth=0.0,
                    alpha=FADE_ALPHA,
                )
            )
            colour[:3] = (1.0 - FADE_ALPHA) * colour[:3] + FADE_ALPHA
        colour_ink = ink(colour)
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
            )
        if not hit[i, j]:
            continue
        if mark == "star":
            star = {
                "fontsize": STAR_FONTSIZE,
                "fontweight": "bold",
                "color": colour_ink,
                "va": "center",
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
        elif mark == "dot":
            dots.append((j, i, colour_ink))
    if dots:
        size = DOT_SIZE * min(1.0, 30.0 / max(values.shape))
        xs, ys, colours = zip(*dots, strict=True)
        ax.scatter(xs, ys, s=size, marker="o", color=list(colours), linewidths=0.0, zorder=3)
