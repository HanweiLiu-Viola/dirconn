"""Colour map and colour range of a connectivity heatmap, chosen by the value type of the measure.

A measure whose theoretical lower bound is negative is drawn on a diverging map centred on zero
(``RdBu_r``, symmetric limits); any other measure on a sequential map from zero (``Reds``). Finite
theoretical bounds give a fixed range, so two results of the same measure share one scale;
unbounded measures take their range from the data. Pure functions, numpy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["Scale", "grid_scale", "value_range"]

_SEQUENTIAL = "Reds"
_DIVERGING = "RdBu_r"
_PERCENTILE_KEYWORD = "p95"


@dataclass(frozen=True)
class Scale:
    """Colour limits and colour map of a heatmap.

    Parameters
    ----------
    vmin, vmax : float
        Lower and upper colour limits.
    cmap : str
        Name of the matplotlib colour map: ``"Reds"`` (non-negative) or ``"RdBu_r"`` (signed).
    extend : str
        Colour-bar extension, ``"neither"``, ``"min"``, ``"max"`` or ``"both"``: an arrow on every
        side where drawn values fall outside the limits.
    signed : bool
        Whether the scale is diverging and centred on zero.
    """

    vmin: float
    vmax: float
    cmap: str
    extend: str
    signed: bool


def value_range(method: str) -> tuple[float, float] | None:
    """Return the theoretical value range of a registered method.

    Parameters
    ----------
    method : str
        Method name as registered in :mod:`dirconn.methods.registry` (for example ``"dtf"``).

    Returns
    -------
    (float, float) or None
        ``MethodInfo.value_range`` of the method (``inf`` allowed); ``None`` for a name that is
        not registered (a simulated truth, a hand-made result) or a method without a range.
    """
    from dirconn.methods.registry import get_estimator

    try:
        estimator = get_estimator(method)
    except (KeyError, TypeError):
        return None
    return estimator.info.value_range


def grid_scale(
    defined: np.ndarray,
    value_range: tuple[float, float] | None,
    *,
    vmin: float | None = None,
    vmax: float | str | None = None,
) -> Scale:
    """Return the colour scale of a heatmap from the value type of the measure.

    Parameters
    ----------
    defined : numpy.ndarray
        The finite values that will be drawn (the caller removes the diagonal and undefined
        cells); non-finite entries are ignored.
    value_range : (float, float) or None
        Theoretical range of the measure (:func:`value_range`). ``None`` for an unknown measure:
        it is signed when any defined value is negative, and its limits come from the data.
    vmin : float, optional
        Lower colour limit. On a diverging scale it must equal ``-vmax``.
    vmax : float or "p95", optional
        Upper colour limit; on a diverging scale the half range. ``"p95"`` takes the 95th
        percentile of the defined values (of their magnitudes on a diverging scale).

    Returns
    -------
    Scale
        Colour limits, colour map, colour-bar extension and whether the scale is signed.

    Raises
    ------
    ValueError
        If ``vmax`` is a string other than ``"p95"``, or ``vmin`` differs from ``-vmax`` on a
        diverging scale.
    """
    values = np.asarray(defined, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if isinstance(vmax, str) and vmax != _PERCENTILE_KEYWORD:
        raise ValueError(f"vmax must be a number or {_PERCENTILE_KEYWORD!r}, got {vmax!r}.")

    if value_range is None:
        signed = values.size > 0 and bool(values.min() < 0)
        theory_low, theory_high = (-math.inf, math.inf) if signed else (0.0, math.inf)
    else:
        theory_low, theory_high = (float(v) for v in value_range)
        signed = theory_low < 0
    fixed = math.isfinite(theory_low) and math.isfinite(theory_high)

    if signed:
        low, high = _signed_limits(values, theory_low, theory_high, fixed, vmin, vmax)
    else:
        low, high = _non_negative_limits(values, theory_low, theory_high, fixed, vmin, vmax)

    below = values.size > 0 and bool(values.min() < low)
    above = values.size > 0 and bool(values.max() > high)
    extend = {
        (False, False): "neither",
        (True, False): "min",
        (False, True): "max",
        (True, True): "both",
    }[(below, above)]
    return Scale(
        vmin=low,
        vmax=high,
        cmap=_DIVERGING if signed else _SEQUENTIAL,
        extend=extend,
        signed=signed,
    )


def _signed_limits(
    values: np.ndarray,
    theory_low: float,
    theory_high: float,
    fixed: bool,
    vmin: float | None,
    vmax: float | str | None,
) -> tuple[float, float]:
    """Return symmetric limits ``(-half, half)`` of a diverging scale."""
    magnitudes = np.abs(values)
    if vmax == _PERCENTILE_KEYWORD:
        half = float(np.percentile(magnitudes, 95)) if values.size else 0.0
    elif vmax is not None:
        half = float(vmax)
    elif fixed:
        half = max(abs(theory_low), abs(theory_high))
    else:
        half = float(magnitudes.max()) if values.size else 0.0
    if vmin is not None and float(vmin) != -half:
        raise ValueError(
            "A diverging scale is centred on zero: give vmax alone (the half range), "
            "or vmin equal to -vmax."
        )
    if half <= 0:
        half = 1.0
    return -half, half


def _non_negative_limits(
    values: np.ndarray,
    theory_low: float,
    theory_high: float,
    fixed: bool,
    vmin: float | None,
    vmax: float | str | None,
) -> tuple[float, float]:
    """Return the limits of a sequential scale, from zero unless overridden."""
    low = float(vmin) if vmin is not None else (theory_low if fixed else 0.0)
    if vmax == _PERCENTILE_KEYWORD:
        high = float(np.percentile(values, 95)) if values.size else low
    elif vmax is not None:
        high = float(vmax)
    elif fixed:
        high = theory_high
    else:
        high = float(values.max()) if values.size else low
    if high <= low:
        high = low + 1.0
    return low, high
