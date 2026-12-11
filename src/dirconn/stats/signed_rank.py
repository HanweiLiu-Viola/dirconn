"""Wilcoxon signed-rank test of paired differences with pinned parameters, for the group level.

Every parameter of :func:`scipy.stats.wilcoxon` is set here and none is left to scipy's
defaults: ``alternative="two-sided"``, ``zero_method="wilcox"`` (zero differences are dropped
before ranking), ``correction=False`` and an explicit ``method``. dirconn chooses ``method``
itself because the rule behind scipy's ``method="auto"`` changes between scipy versions (in
scipy 1.16 it also picks a permutation test for small samples with ties), so the same data
could get a different p-value after a scipy upgrade. The rule here is fixed:

- ``"exact"`` when there are no zero differences, no ties and ``n <= 50``;
- ``"asymptotic"`` (normal approximation, no continuity correction) otherwise.

``method="asymptotic"`` needs scipy >= 1.15; older releases only accept the name ``"approx"``.

Counts reported with each test:

- ``n_zero`` is the number of differences equal to 0.
- ``n_ties`` is the number of non-zero differences whose absolute value equals the absolute value
  of at least one other non-zero difference: every member of a tie group counts, so absolute
  values ``1, 1, 1, 2, 3`` give 3.

When at least ``min_n`` differences are left but all of them are 0, no test is possible: the
p-value, statistic and rank-biserial correlation are NaN and ``method`` is None, while the
descriptive statistics are computed as usual. Such a test has no p-value and therefore does not
enter a correction family (NaN cells are outside the family in :mod:`dirconn.stats.correction`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import rankdata, wilcoxon

from dirconn.stats.correction import adjust_pvalues, holm

CORRECTIONS: tuple[str, ...] = ("fdr_bh", "holm", "bonferroni", "none")

_EXACT_MAX_N = 50


@dataclass(frozen=True)
class SignedRankResult:
    """Result of :func:`signed_rank_test` on one set of paired differences.

    Attributes
    ----------
    n : int
        Number of finite differences, zeros included.
    n_zero : int or None
        Number of differences equal to 0; None when ``n < min_n``.
    n_ties : int or None
        Number of non-zero differences whose absolute value equals that of at least one other
        non-zero difference; None when ``n < min_n``.
    method : {"exact", "asymptotic"} or None
        The ``method`` passed to :func:`scipy.stats.wilcoxon`; None when ``n < min_n`` or when
        all differences are 0 (no test).
    statistic : float
        The Wilcoxon statistic (the smaller of the two signed-rank sums); NaN without a test.
    p : float
        Two-sided p-value; NaN without a test.
    rbc : float
        Matched-pairs rank-biserial correlation ``(R+ - R-) / (R+ + R-)`` over the non-zero
        differences, in ``[-1, 1]``; NaN without a test.
    median, q1, q3, mean : float
        Median, 25th and 75th percentile (linear interpolation) and mean of the finite
        differences, zeros included; NaN when ``n < min_n``.
    """

    n: int
    n_zero: int | None
    n_ties: int | None
    method: str | None
    statistic: float
    p: float
    rbc: float
    median: float
    q1: float
    q3: float
    mean: float


def signed_rank_test(x: ArrayLike, *, min_n: int = 5) -> SignedRankResult:
    """Test whether paired differences are centred on zero (two-sided Wilcoxon signed-rank).

    Parameters
    ----------
    x : array_like
        One-dimensional paired differences (or values tested against 0). Non-finite values are
        dropped first.
    min_n : int
        Smallest number of finite differences that is tested, at least 1. Below it only ``n``
        is reported.

    Returns
    -------
    SignedRankResult
        The test, the counts ``n``, ``n_zero``, ``n_ties``, the rank-biserial correlation and the
        descriptive statistics. See the module docstring for the choice of ``method`` and for
        the case where all differences are 0.
    """
    if min_n < 1:
        raise ValueError(f"min_n must be at least 1, got {min_n}.")
    values = np.asarray(x, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"x must be one-dimensional, got shape {values.shape}.")
    values = values[np.isfinite(values)]
    n = int(values.size)
    nan = float("nan")
    if n < min_n:
        return SignedRankResult(
            n=n,
            n_zero=None,
            n_ties=None,
            method=None,
            statistic=nan,
            p=nan,
            rbc=nan,
            median=nan,
            q1=nan,
            q3=nan,
            mean=nan,
        )

    nonzero = values[values != 0]
    n_zero = n - int(nonzero.size)
    _, counts = np.unique(np.abs(nonzero), return_counts=True)
    n_ties = int(counts[counts > 1].sum())
    descriptives = {
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "mean": float(values.mean()),
    }
    if nonzero.size == 0:
        return SignedRankResult(
            n=n,
            n_zero=n_zero,
            n_ties=n_ties,
            method=None,
            statistic=nan,
            p=nan,
            rbc=nan,
            **descriptives,
        )

    method = "exact" if n_zero == 0 and n_ties == 0 and n <= _EXACT_MAX_N else "asymptotic"
    res = wilcoxon(
        values, alternative="two-sided", zero_method="wilcox", correction=False, method=method
    )
    ranks = rankdata(np.abs(nonzero))
    rbc = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    return SignedRankResult(
        n=n,
        n_zero=n_zero,
        n_ties=n_ties,
        method=method,
        statistic=float(res.statistic),
        p=float(res.pvalue),
        rbc=float(rbc),
        **descriptives,
    )


def adjust(p: np.ndarray, method: str) -> np.ndarray:
    """Adjust the p-values of one correction family.

    Parameters
    ----------
    p : ndarray
        Any shape; NaN marks tests without a p-value, which are kept and are not in the family.
    method : {"fdr_bh", "holm", "bonferroni", "none"}
        ``"holm"`` uses :func:`dirconn.stats.correction.holm`; the others use
        :func:`dirconn.stats.correction.adjust_pvalues`.

    Returns
    -------
    ndarray
        Same shape, values in ``[0, 1]``.
    """
    if method not in CORRECTIONS:
        raise ValueError(f"method must be one of {CORRECTIONS}, got {method!r}.")
    if method == "holm":
        return holm(p)
    return adjust_pvalues(p, method)
