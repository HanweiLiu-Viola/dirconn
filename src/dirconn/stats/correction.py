"""Multiple-comparison correction on p-value arrays with undefined cells.

The family of tests is the set of **defined** (non-NaN) cells; for an antisymmetric measure only
the cells ``i < j`` of the first two axes, since ``(j, i)`` repeats the same test. Undefined
cells, such as the diagonal of a connectivity matrix, have no p-value, are returned as NaN and
never enter the family size.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

METHODS: tuple[str, ...] = ("fdr_bh", "bonferroni", "none")


def check_alpha(alpha: float) -> float:
    """Return ``alpha`` as a float, raising unless ``0 < alpha < 1``."""
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0 or math.isnan(alpha):
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}.")
    return alpha


def _upper_family(pvalues: np.ndarray, adjust: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Adjust over the cells ``i < j`` of the first two axes and mirror the result to ``j > i``.

    For an antisymmetric measure, cell ``(j, i)`` repeats the test of cell ``(i, j)``; only one
    of the two belongs to the family.
    """
    p = np.asarray(pvalues, dtype=float)
    if p.ndim < 2 or p.shape[0] != p.shape[1]:
        raise ValueError(
            f"antisymmetric=True needs equal first two axes (source, target), got shape {p.shape}."
        )
    lower = np.tril(np.ones(p.shape[:2], dtype=bool), -1).reshape(p.shape[:2] + (1,) * (p.ndim - 2))
    lower = np.broadcast_to(lower, p.shape)
    out = adjust(np.where(lower, np.nan, p))
    out[lower] = out.swapaxes(0, 1)[lower]
    return out


def adjust_pvalues(
    pvalues: np.ndarray, method: str = "fdr_bh", *, antisymmetric: bool = False
) -> np.ndarray:
    """Adjust p-values so that ``adjusted <= alpha`` is the corrected decision.

    Parameters
    ----------
    pvalues : ndarray
        Any shape; NaN marks undefined cells and is kept.
    method : {"fdr_bh", "bonferroni", "none"}
        ``"fdr_bh"`` is the Benjamini-Hochberg step-up procedure (valid for independent or
        positively dependent tests), ``"bonferroni"`` multiplies by the family size, ``"none"``
        returns the raw values and must be chosen explicitly.
    antisymmetric : bool
        The p-values of an antisymmetric measure, where cell ``(j, i)`` repeats the test of
        cell ``(i, j)``: the family is the defined cells with ``i < j`` on the first two axes,
        and the adjusted values are mirrored to ``(j, i)``.

    Returns
    -------
    ndarray
        Same shape, values in ``[0, 1]``.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    if antisymmetric:
        return _upper_family(pvalues, lambda q: adjust_pvalues(q, method))
    p = np.asarray(pvalues, dtype=float)
    defined = ~np.isnan(p)
    values = p[defined]
    if values.size and (values.min() < 0.0 or values.max() > 1.0 or not np.isfinite(values).all()):
        raise ValueError("p-values must lie between 0 and 1.")
    adjusted = np.full(p.shape, np.nan)
    m = values.size
    if m == 0 or method == "none":
        adjusted[defined] = values
    elif method == "bonferroni":
        adjusted[defined] = np.minimum(1.0, values * m)
    else:
        order = np.argsort(values, kind="stable")
        scaled = values[order] * m / np.arange(1, m + 1)
        # step-up: the adjusted value of rank i is the smallest scaled value at rank >= i
        stepped = np.minimum.accumulate(scaled[::-1])[::-1]
        out = np.empty(m)
        # mathematically stepped >= p; the clamp removes a rounding error of one ulp
        out[order] = np.minimum(1.0, np.maximum(stepped, values[order]))
        adjusted[defined] = out
    return adjusted


def holm(pvalues: np.ndarray, *, antisymmetric: bool = False) -> np.ndarray:
    """Return the Holm (step-down Bonferroni) adjusted p-values over the defined cells.

    Holm controls the family-wise error rate under any dependence between the tests and is never
    more conservative than Bonferroni. It is kept apart from :func:`adjust_pvalues`, whose
    methods are also the choices of the pipeline configuration.

    Parameters
    ----------
    pvalues : ndarray
        Any shape; NaN marks undefined cells, which are kept and are not in the family.
    antisymmetric : bool
        As for :func:`adjust_pvalues`: the family is the cells ``i < j``, mirrored to ``(j, i)``.

    Returns
    -------
    ndarray
        Same shape: the sorted values ``p_(i) * (m - i + 1)`` (rank ``i`` from 1), made
        non-decreasing and capped at 1.
    """
    if antisymmetric:
        return _upper_family(pvalues, holm)
    p = np.asarray(pvalues, dtype=float)
    defined = ~np.isnan(p)
    values = p[defined]
    if values.size and (values.min() < 0.0 or values.max() > 1.0 or not np.isfinite(values).all()):
        raise ValueError("p-values must lie between 0 and 1.")
    adjusted = np.full(p.shape, np.nan)
    m = values.size
    if m:
        order = np.argsort(values, kind="stable")
        scaled = values[order] * (m - np.arange(m))
        out = np.empty(m)
        out[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
        adjusted[defined] = out
    return adjusted


class Correctable:
    """Mixin for test results that have ``pvalues``, ``alpha``, ``null`` and ``limitations``."""

    pvalues: np.ndarray
    alpha: float
    null: str
    limitations: tuple[str, ...]

    @property
    def antisymmetric(self) -> bool:
        """Whether the tested method is antisymmetric (``MethodInfo.antisymmetric``).

        Then cell ``(j, i)`` repeats the test of cell ``(i, j)`` and only ``i < j`` is in the
        family.
        """
        from dirconn.methods.base import method_info  # the methods import this module

        name = getattr(self, "method", None)
        info = method_info(name) if isinstance(name, str) else None
        return info is not None and info.antisymmetric

    def adjusted(self, method: str = "fdr_bh") -> np.ndarray:
        """Return the p-values adjusted over the family (see :func:`adjust_pvalues`)."""
        return adjust_pvalues(self.pvalues, method, antisymmetric=self.antisymmetric)

    def significant(self, alpha: float | None = None, method: str = "fdr_bh") -> np.ndarray:
        """Return a boolean mask of the cells that survive correction.

        Undefined cells are never significant. The family is the set of defined cells of this
        result (only ``i < j`` for an antisymmetric method, mirrored to ``(j, i)``), so choose
        ``reduce=`` when testing to define the family you mean. Significance
        rejects :attr:`null`, with the reservations listed in :attr:`limitations`.

        Parameters
        ----------
        alpha : float, optional
            Defaults to the ``alpha`` the test was run with.
        method : {"fdr_bh", "bonferroni", "none"}
        """
        level = self.alpha if alpha is None else check_alpha(alpha)
        adjusted = self.adjusted(method)
        return np.where(np.isnan(adjusted), False, adjusted <= level)
