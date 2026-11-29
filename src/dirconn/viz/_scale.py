"""Colour map and colour range of a connectivity heatmap, chosen by the value type of the measure.

A measure whose theoretical lower bound is negative is drawn on a diverging map centred on zero
(``RdBu_r``, symmetric limits); any other measure on a sequential map from zero (``Reds``). Finite
theoretical bounds give a fixed range, so two results of the same measure share one scale;
unbounded measures take their range from the data. A result whose provenance records a step that
changes the value range (a net direction, a peak frequency, ...) has no theoretical range and is
treated like an unknown measure. Pure functions, numpy only.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Scale", "grid_scale", "magnitude_range", "scale_range", "value_range"]

_SEQUENTIAL = "Reds"
_DIVERGING = "RdBu_r"
_PERCENTILE_KEYWORD = "p95"
# Values within this fraction of max |value| beyond a limit (or below zero) count as on it.
_RELATIVE_TOLERANCE = 1e-9
# Where a limit comes from when the data has no defined value (named in error messages).
_NO_VALUES = "no defined values"
# Provenance steps after the fit that keep the value range of the measure.
_RANGE_KEEPING_STEPS = frozenset({"abs", "prepare", "exclude_freqs", "shared_order_selection"})
_RANGE_KEEPING_REDUCTIONS = frozenset({"reduce_freq", "reduce_time"})
_RANGE_KEEPING_HOWS = frozenset({"mean", "median", "max", "min"})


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
    """Return the theoretical value range of an estimator.

    Parameters
    ----------
    method : str
        Method name, the ``info.name`` of a shipped or user-defined estimator class (for example
        ``"dtf"``).

    Returns
    -------
    (float, float) or None
        ``MethodInfo.value_range`` of the method (``inf`` allowed); ``None`` for a name that no
        loaded estimator has (a simulated truth, a hand-made result) or a method without a range.
    """
    import dirconn.methods.registry  # noqa: F401  (loads the shipped estimator classes)
    from dirconn.methods.base import method_info

    info = method_info(method)
    return None if info is None else info.value_range


def scale_range(conn: Any) -> tuple[float, float] | None:
    """Return the theoretical range of the values of a result, if they still have it.

    Parameters
    ----------
    conn : Connectivity
        The result. Only ``conn.provenance.method`` and ``conn.provenance.history`` are read.

    Returns
    -------
    (float, float) or None
        :func:`value_range` of the method when every provenance step after the fit keeps the
        value range: a ``reduce_freq`` / ``reduce_time`` with ``how`` in mean, median, max or
        min, ``abs``, ``prepare``, ``exclude_freqs`` or ``shared_order_selection``. ``abs`` maps
        a signed range ``(lo, hi)`` to ``(0, max(|lo|, |hi|))`` (``|imcoh|`` -> ``(0, 1)``,
        ``|te|`` -> ``(0, inf)``) and leaves a non-negative range unchanged; later steps apply to
        the mapped range. ``None`` after any other step (a net direction, a peak frequency, a
        baseline normalisation, ...), and for a result without provenance or method; then sign
        and limits come from the data.
    """
    provenance = getattr(conn, "provenance", None)
    method = getattr(provenance, "method", None)
    if not isinstance(method, str) or not method:
        return None
    steps = tuple(getattr(provenance, "history", ()))
    if not all(_keeps_range(step) for step in steps):
        return None
    current = value_range(method)
    if current is None:
        return None
    for step in steps:
        if _step_name(step) == "abs":
            current = magnitude_range(current)
    return current


def magnitude_range(value_range: tuple[float, float]) -> tuple[float, float]:
    """Return the range of the magnitude of values in ``value_range``.

    Parameters
    ----------
    value_range : (float, float)
        A theoretical range ``(lo, hi)``.

    Returns
    -------
    (float, float)
        ``(0, max(|lo|, |hi|))`` for a signed range (``lo < 0``), else ``value_range`` unchanged.
    """
    low, high = value_range
    return (0.0, max(abs(low), abs(high))) if low < 0 else value_range


def _step_name(step: Mapping[str, Any]) -> Any:
    """Name of a provenance step, recorded under ``"op"`` or ``"step"``."""
    return step.get("op", step.get("step"))


def _keeps_range(step: Any) -> bool:
    """Whether one provenance step keeps the value range (``abs`` maps it to non-negative)."""
    if not isinstance(step, Mapping):
        return False
    name = _step_name(step)
    if name in _RANGE_KEEPING_REDUCTIONS:
        return step.get("how") in _RANGE_KEEPING_HOWS
    return name in _RANGE_KEEPING_STEPS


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
        The values that will be drawn (the caller removes the diagonal and undefined cells).
        Non-finite entries (NaN, ``inf``) are ignored. Values within ``1e-9 * max|value|`` beyond
        a limit, or below zero, count as on it: no extend arrow, and no diverging scale for an
        unknown measure.
    value_range : (float, float) or None
        Theoretical range of the measure (:func:`scale_range`). ``None`` for an unknown measure:
        it is signed when any defined value is negative, and its limits come from the data.
    vmin : float, optional
        Lower colour limit. On a diverging scale it must equal minus the half range (up to a
        relative difference of ``1e-9``). A 0-d numeric array counts as a number.
    vmax : float or "p95", optional
        Upper colour limit; on a diverging scale the half range, which must be positive.
        ``"p95"`` takes the 95th percentile of the defined values (of their magnitudes on a
        diverging scale). A 0-d numeric array counts as a number.

    Returns
    -------
    Scale
        Colour limits, colour map, colour-bar extension and whether the scale is signed.

    Raises
    ------
    TypeError
        If ``vmin`` or ``vmax`` is not a number (``vmax`` may also be ``"p95"``).
    ValueError
        If ``vmax`` is a string other than ``"p95"``, a user limit is not finite, ``vmin``
        differs from minus the half range on a diverging scale, ``vmax`` is not positive on a
        diverging scale, or ``vmax`` is not above ``vmin`` on a sequential scale.
    """
    vmin, vmax = _scalar(vmin), _scalar(vmax)
    _check_limit("vmin", vmin)
    _check_limit("vmax", vmax)
    values = np.asarray(defined, dtype=float).ravel()
    values = values[np.isfinite(values)]
    tolerance = _RELATIVE_TOLERANCE * float(np.abs(values).max()) if values.size else 0.0

    if value_range is None:
        signed = values.size > 0 and bool(values.min() < -tolerance)
        theory_low, theory_high = (-math.inf, math.inf) if signed else (0.0, math.inf)
    else:
        theory_low, theory_high = (float(v) for v in value_range)
        signed = theory_low < 0
    fixed = math.isfinite(theory_low) and math.isfinite(theory_high)

    if signed:
        low, high = _signed_limits(values, theory_low, theory_high, fixed, vmin, vmax)
    else:
        low, high = _non_negative_limits(values, theory_low, theory_high, fixed, vmin, vmax)

    below = values.size > 0 and bool(values.min() < low - tolerance)
    above = values.size > 0 and bool(values.max() > high + tolerance)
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


def _scalar(value: Any) -> Any:
    """Turn a 0-d numeric array (``np.array(0.5)``) into a float; leave anything else as it is."""
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "iuf":
        return float(value)
    return value


def _check_limit(name: str, value: Any) -> None:
    """Refuse a user colour limit of the wrong type or a non-finite one."""
    if value is None:
        return
    allowed = f"a number or {_PERCENTILE_KEYWORD!r}" if name == "vmax" else "a number"
    if isinstance(value, str):
        if name == "vmax" and value == _PERCENTILE_KEYWORD:
            return
        raise ValueError(f"{name} must be {allowed}, got {value!r}.")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be {allowed}, got {type(value).__name__} {value!r}.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}.")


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
        source = f"the 95th percentile of |value| (vmax={_PERCENTILE_KEYWORD!r})"
    elif vmax is not None:
        half = float(vmax)
        if half <= 0:
            raise ValueError(
                f"On a diverging scale vmax is the half range and must be positive, got {vmax!r}."
            )
        source = "the user vmax"
    elif fixed:
        half = max(abs(theory_low), abs(theory_high))
        source = f"the theoretical range ({theory_low:g}, {theory_high:g})"
    elif values.size:
        half = float(magnitudes.max())
        source = "the data maximum |value|"
    else:
        half = 0.0
        source = _NO_VALUES
    if half <= 0:
        source = f"{source}, {half:g} widened to 1"
        half = 1.0
    if vmin is not None and not math.isclose(float(vmin), -half, rel_tol=_RELATIVE_TOLERANCE):
        raise ValueError(
            f"A diverging scale is centred on zero: vmin must be {-half:.10g} (minus the half "
            f"range, from {source}), got {vmin!r}. Give vmax alone (the half range), or vmin "
            "equal to -vmax."
        )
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
    if vmin is not None:
        low, low_source = float(vmin), "the user vmin"
    elif fixed:
        low, low_source = theory_low, "the theoretical minimum"
    else:
        low, low_source = 0.0, "zero"
    if vmax == _PERCENTILE_KEYWORD:
        high = float(np.percentile(values, 95)) if values.size else low
        high_source = f"the 95th percentile (vmax={_PERCENTILE_KEYWORD!r})"
    elif vmax is not None:
        high, high_source = float(vmax), "the user vmax"
    elif fixed:
        high, high_source = theory_high, "the theoretical maximum"
    elif values.size:
        high, high_source = float(values.max()), "the data maximum"
    else:
        high, high_source = low, _NO_VALUES
    if high <= low:
        user_limit = vmin is not None or (vmax is not None and vmax != _PERCENTILE_KEYWORD)
        if user_limit and high_source == _NO_VALUES:
            raise ValueError(
                f"The colour range is empty: there are no defined values to take vmax from, and "
                f"vmin is {low:g} ({low_source}). Give vmax as well."
            )
        if user_limit:
            raise ValueError(
                f"The colour range is empty: vmax {high:g} ({high_source}) is not above "
                f"vmin {low:g} ({low_source})."
            )
        high = low + 1.0
    return low, high
