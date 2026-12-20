"""Agreement and summaries for independent subjects with repeated measurements.

Rows represent independent subjects. Columns of an ICC input represent the same
measurement occasions for every subject. Bootstrap resampling keeps each subject's
measurements together. Repeated measurements, features and edge pairs are never
resampled as if they were independent subjects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import norm, t

from dirconn.stats.correction import check_alpha
from dirconn.stats.signed_rank import SignedRankResult, signed_rank_test

_NAN = float("nan")
_EMPTY_INTERVAL = (_NAN, _NAN)
_MIN_VALID_FRACTION = 0.95
_BATCH_ELEMENTS = 500_000


@dataclass(frozen=True)
class ICCResult:
    """Single measurement absolute agreement ICC and subject bootstrap interval.

    The counts describe complete subjects, observed occasions, and valid bootstrap
    replicates. Status is ``ok`` or ``invalid:<reason>``. The interval can be undefined
    even with a valid point estimate.
    """

    n: int
    n_sessions: int
    icc: float
    ci_low: float
    ci_high: float
    n_bootstrap_valid: int
    status: str


@dataclass(frozen=True)
class PairedComparison:
    """Paired differences, tests and effect sizes.

    ``ci_low`` and ``ci_high`` bound the mean difference. ``cohens_dz_ci`` bounds Cohen's
    paired effect size. ``signed_rank`` includes the rank-biserial effect size.
    """

    n: int
    mean_difference: float
    sd_difference: float
    t_statistic: float
    t_pvalue: float
    cohens_dz: float
    ci_low: float
    ci_high: float
    cohens_dz_ci: tuple[float, float]
    signed_rank: SignedRankResult


@dataclass(frozen=True)
class BlandAltmanResult:
    """Bland–Altman bias, sample SD, limits of agreement and their intervals."""

    n: int
    bias: float
    sd_difference: float
    loa_low: float
    loa_high: float
    bias_ci: tuple[float, float]
    loa_low_ci: tuple[float, float]
    loa_high_ci: tuple[float, float]


@dataclass(frozen=True)
class GroupSummary:
    """Feature-wise counts, means, sample SDs and mean bootstrap intervals."""

    n: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray


@dataclass(frozen=True)
class ConnectivitySimilarity:
    """Pearson similarities between aligned connectivity matrices in two sessions.

    Cell (i, j) of ``cross_session`` compares subject i's first session with subject
    j's second session. ``within_subject`` holds the diagonal and ``between_subject``
    holds the off-diagonal cells in row order. These comparisons share subjects.
    """

    cross_session: np.ndarray
    within_subject: np.ndarray
    between_subject: np.ndarray


def _real_array(values: ArrayLike) -> np.ndarray:
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("values must be real.")
    return np.asarray(raw, dtype=float)


def _observations(values: ArrayLike) -> np.ndarray:
    array = _real_array(values)
    if np.isinf(array).any():
        raise ValueError("infinite values are invalid. Use NaN for missing observations.")
    return array


def _resampling_options(
    confidence: float, n_bootstrap: int, seed: int | None
) -> tuple[float, np.random.Generator]:
    confidence = check_alpha(confidence)
    if (
        isinstance(n_bootstrap, bool | np.bool_)
        or not isinstance(n_bootstrap, int | np.integer)
        or (n_bootstrap != 0 and n_bootstrap < 2)
    ):
        raise ValueError("n_bootstrap must be zero or an integer of at least two.")
    if seed is not None and (
        isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer) or seed < 0
    ):
        raise ValueError("seed must be None or a non-negative integer.")
    return confidence, np.random.default_rng(seed)


def _percentile(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    valid = samples[np.isfinite(samples)]
    if valid.size < max(2, _MIN_VALID_FRACTION * samples.size):
        return _EMPTY_INTERVAL
    tail = (1 - confidence) / 2
    low, high = np.quantile(valid, [tail, 1 - tail])
    return float(low), float(high)


def subject_session_values(
    frame: pd.DataFrame,
    *,
    sessions: Sequence[str],
    value: str = "value",
    subject: str = "subject",
    session: str = "session",
) -> pd.DataFrame:
    """Align long scalar observations into one row per subject and column per session.

    Each subject/session key must be unique, so repeated observations within one
    session require an explicit reduction before calling this function. Pass session
    names in the desired order. Rows for other sessions are outside the selection.
    Missing cells are left as NaN. Subjects with at least one selected session are
    retained, including subjects whose selected values are all missing.
    """
    if isinstance(sessions, str):
        raise ValueError("sessions must be a sequence of session names.")
    names = tuple(sessions)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("supply at least two distinct session names.")
    if len({subject, session, value}) != 3:
        raise ValueError("subject, session and value must refer to distinct columns.")
    records = frame.loc[:, [subject, session, value]]
    if records[[subject, session]].isna().any().any():
        raise ValueError("subject and session identifiers must be present.")
    selected = records.loc[records[session].isin(names)]
    if selected.duplicated([subject, session]).any():
        raise ValueError("each selected subject/session pair must occur once.")
    return selected.pivot(index=subject, columns=session, values=value).reindex(columns=names)


def _icc(samples: np.ndarray) -> np.ndarray:
    """Compute one ICC estimate per batch of balanced subject-by-session arrays."""
    n, k = samples.shape[1:]
    # Anchor before calculating mean squares. Scale only extreme absolute magnitudes first
    # so offsets much larger than the variation are normally removed at original precision.
    magnitude = np.max(np.abs(samples), axis=(1, 2), keepdims=True)
    scale = np.where(magnitude > np.finfo(float).max / 2, magnitude, 1)
    scaled = samples / scale
    centred = scaled - scaled[:, :1, :1]
    spread = np.max(np.abs(centred), axis=(1, 2), keepdims=True)
    centred = np.divide(centred, np.where(spread > 0, spread, 1))
    grand = centred.mean(axis=(1, 2), keepdims=True)
    subject_means = centred.mean(axis=2, keepdims=True)
    session_means = centred.mean(axis=1, keepdims=True)
    ms_subject = k * ((subject_means - grand) ** 2).sum(axis=(1, 2)) / (n - 1)
    ms_session = n * ((session_means - grand) ** 2).sum(axis=(1, 2)) / (k - 1)
    residuals = centred - subject_means - session_means + grand
    ms_error = (residuals**2).sum(axis=(1, 2)) / ((n - 1) * (k - 1))
    denom = ms_subject + (k - 1 - k / n) * ms_error + (k / n) * ms_session
    with np.errstate(over="ignore"):
        return np.divide(
            ms_subject - ms_error, denom, out=np.full(denom.shape, np.nan), where=denom > 0
        )


def icc_absolute(
    values: ArrayLike,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int | None = 0,
) -> ICCResult:
    """Estimate ICC(A,1), the two-way random absolute agreement ICC for one measure.

    Provide rows of independent subjects and columns of shared measurement occasions.
    Subjects with any NaN measurement are omitted. At least two complete subjects and
    two occasions are needed. Constant inputs and zero ANOVA denominators are undefined.
    Negative estimates are retained. The estimator is ICC(A,1) of McGraw and Wong (1996),
    equal to ICC(2,1) of Shrout and Fleiss (1979). It penalizes
    systematic occasion differences, using
    ``(MS_subject - MS_error) / (MS_subject + (k-1)*MS_error + k*(MS_session-MS_error)/n)``.

    The percentile interval resamples complete subject rows at fixed occasion columns.
    Its uncertainty is conditional on the observed occasions, even though the point
    estimate uses the random effects formula. At least 95% of draws and at least two
    estimates must be valid to report an interval. An integer seed repeats the draws
    for a given input and NumPy version. Set ``n_bootstrap=0`` to skip the interval.
    """
    confidence, rng = _resampling_options(confidence, n_bootstrap, seed)
    data = _observations(values)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("values must have shape (subjects, sessions) with at least two sessions.")
    data = data[np.isfinite(data).all(axis=1)]
    n, k = data.shape
    if n < 2:
        return ICCResult(n, k, _NAN, _NAN, _NAN, 0, "invalid:too_few_subjects")
    if np.all(data == data[0, 0]):
        return ICCResult(n, k, _NAN, _NAN, _NAN, 0, "invalid:constant")
    estimate = float(_icc(data[None])[0])
    if not np.isfinite(estimate):
        return ICCResult(n, k, _NAN, _NAN, _NAN, 0, "invalid:singular")

    draws = np.empty(n_bootstrap)
    batch = max(1, _BATCH_ELEMENTS // (n * k))
    for start in range(0, n_bootstrap, batch):
        stop = min(start + batch, n_bootstrap)
        indices = rng.integers(n, size=(stop - start, n))
        draws[start:stop] = _icc(data[indices])
    low, high = _percentile(draws, confidence)
    return ICCResult(n, k, estimate, low, high, int(np.isfinite(draws).sum()), "ok")


def _differences(first: ArrayLike, second: ArrayLike) -> np.ndarray:
    a, b = _observations(first), _observations(second)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("first and second must have the same one-dimensional subject shape.")
    valid = np.isfinite(a) & np.isfinite(b)
    with np.errstate(over="ignore"):
        diff = b[valid] - a[valid]
    if not np.isfinite(diff).all():
        raise ValueError("paired differences exceed the floating-point range.")
    return diff


def _bootstrap_differences(
    diff: np.ndarray, n_bootstrap: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    means = np.empty(0)
    sds = np.empty(0)
    if diff.size >= 2:
        means, sds = np.empty(n_bootstrap), np.empty(n_bootstrap)
        batch = max(1, _BATCH_ELEMENTS // diff.size)
        for start in range(0, n_bootstrap, batch):
            stop = min(start + batch, n_bootstrap)
            samples = diff[rng.integers(diff.size, size=(stop - start, diff.size))]
            means[start:stop], sds[start:stop] = _difference_moments(samples)
    return means, sds


def _difference_moments(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Scaling protects the variance from underflow and preserves the exact value of
    # constant rows, which otherwise can have a nonzero variance due to rounding.
    scale = np.max(np.abs(samples), axis=1, keepdims=True)
    scaled = samples / np.where(scale > 0, scale, 1)
    anchor = scaled[:, :1]
    centred = scaled - anchor
    mean = np.clip(anchor[:, 0] + centred.mean(axis=1), -1, 1) * scale[:, 0]
    with np.errstate(over="ignore"):
        sd = centred.std(axis=1, ddof=1) * scale[:, 0]
    return mean, sd


def _describe_differences(diff: np.ndarray) -> tuple[float, float]:
    if diff.size < 2:
        return (float(diff[0]) if diff.size else _NAN), _NAN
    mean, sd = _difference_moments(diff[None])
    return float(mean[0]), float(sd[0])


def paired_comparison(
    first: ArrayLike,
    second: ArrayLike,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int | None = 0,
) -> PairedComparison:
    """Summarize ``second - first`` and test the difference across paired subjects.

    Use aligned vectors with one score per subject per occasion. Only complete pairs
    contribute. Independent differences with a roughly normal distribution justify the
    t test, and signed rank inference assumes symmetry of the difference distribution
    about its centre. The signed rank test uses the group workflow's default minimum
    of five pairs and reports the matched rank-biserial effect. The t test and Cohen's
    dz (mean difference divided by sample SD) require at least two pairs and positive
    difference variance. Unavailable statistics are NaN.

    The mean and dz percentile intervals preserve the pairs. The dz interval requires
    valid estimates in at least 95% of resamples with a minimum of two. Use
    ``n_bootstrap=0`` to skip the intervals or an integer seed to repeat the draws.
    When testing several endpoints, use the existing multiple comparison functions on
    a family of related p-values.
    """
    confidence, rng = _resampling_options(confidence, n_bootstrap, seed)
    diff = _differences(first, second)
    n = diff.size
    mean, sd = _describe_differences(diff)
    valid_t = np.isfinite(sd) and sd > 0
    dz = mean / sd if valid_t else _NAN
    statistic = dz * n**0.5 if valid_t else _NAN
    pvalue = float(2 * t.sf(abs(statistic), n - 1)) if valid_t else _NAN

    means, sds = _bootstrap_differences(diff, n_bootstrap, rng)
    low, high = _percentile(means, confidence)
    with np.errstate(over="ignore"):
        dz_draws = np.divide(
            means, sds, out=np.full(means.shape, np.nan), where=(np.isfinite(sds) & (sds > 0))
        )
    return PairedComparison(
        n,
        mean,
        sd,
        float(statistic),
        pvalue,
        dz,
        low,
        high,
        _percentile(dz_draws, confidence),
        signed_rank_test(diff),
    )


def bland_altman(
    first: ArrayLike,
    second: ArrayLike,
    *,
    agreement: float = 0.95,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int | None = 0,
) -> BlandAltmanResult:
    """Estimate Bland–Altman agreement for ``second - first`` from complete pairs.

    Limits are mean difference ± (normal quantile × sample SD of differences).
    A common pair of limits has the intended approximate coverage when differences
    are independent across subjects and approximately normal with mean and variance
    stable across measurement magnitudes. Inspect differences versus paired means
    before interpreting the limits. At least two complete pairs are needed for the
    SD and limits. A constant difference yields coincident limits.

    ``agreement`` controls the target proportion of differences in the limits.
    ``confidence`` controls the separate percentile bootstrap interval around each
    estimate. Set ``n_bootstrap=0`` to skip intervals or an integer seed for repeatability.
    """
    confidence, rng = _resampling_options(confidence, n_bootstrap, seed)
    factor = norm.isf((1 - check_alpha(agreement)) / 2)
    diff = _differences(first, second)
    n = diff.size
    bias, sd = _describe_differences(diff)
    means, sds = _bootstrap_differences(diff, n_bootstrap, rng)
    return BlandAltmanResult(
        n,
        bias,
        sd,
        float(bias - factor * sd),
        float(bias + factor * sd),
        _percentile(means, confidence),
        _percentile(means - factor * sds, confidence),
        _percentile(means + factor * sds, confidence),
    )


def _bootstrap_feature_means(
    data: np.ndarray,
    finite: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n, n_features = data.shape
    low, high = np.full(n_features, np.nan), np.full(n_features, np.nan)
    if n_bootstrap == 0 or n < 2:
        return low, high

    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_bootstrap).astype(float)
    batch = max(1, _BATCH_ELEMENTS // n_bootstrap)
    for start in range(0, n_features, batch):
        stop = min(start + batch, n_features)
        fields = slice(start, stop)
        counts = weights @ finite[:, fields]
        totals = weights @ data[:, fields]
        means = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
        eligible = np.flatnonzero(finite[:, fields].sum(axis=0) >= 2)
        for index in eligible:
            low[start + index], high[start + index] = _percentile(means[:, index], confidence)
    return low, high


def group_summary(
    values: ArrayLike,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int | None = 0,
) -> GroupSummary:
    """Summarize features across subjects along the first axis.

    Pass one independent row per subject. Reduce or select the repeated sessions
    within a subject before running this function. Trailing axes can represent any
    features, including matrix edges or nodal metrics. Their meanings differ: a
    summary of edges gives a group mean matrix, and a summary of already computed
    metrics gives the aggregate of individual metrics.

    Means and sample SDs omit NaN feature values. Counts may differ by feature.
    The percentile bootstrap keeps the same subject draw across features. An
    interval needs at least two observed subjects for the feature and two valid
    replicates, with no more than 5% of replicates undefined. The returned intervals
    are pointwise. Set ``n_bootstrap=0`` to skip intervals or specify an integer seed
    to repeat the draws. Result arrays have the shape of the trailing axes.
    """
    confidence, rng = _resampling_options(confidence, n_bootstrap, seed)
    data = _observations(values)
    if not data.ndim:
        raise ValueError("values must have a subject axis.")
    shape = data.shape[1:]
    data = data.reshape(data.shape[0], int(np.prod(shape)))
    finite = np.isfinite(data)
    completed = np.where(finite, data, 0)
    counts = finite.sum(axis=0)
    mean = np.divide(
        completed.sum(axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0
    )
    ss = (np.where(finite, data - mean, 0) ** 2).sum(axis=0)
    variance = np.divide(ss, counts - 1, out=np.full_like(mean, np.nan), where=counts > 1)
    low, high = _bootstrap_feature_means(completed, finite, n_bootstrap, confidence, rng)
    return GroupSummary(
        counts.reshape(shape),
        mean.reshape(shape),
        np.sqrt(variance).reshape(shape),
        low.reshape(shape),
        high.reshape(shape),
    )


def _edge_profiles(
    matrices: np.ndarray, rows: np.ndarray, cols: np.ndarray, directed: bool
) -> np.ndarray:
    values = matrices[:, rows, cols]
    if not np.isfinite(values).all():
        raise ValueError("off-diagonal edge weights must be finite.")
    if not directed and not np.allclose(values, matrices[:, cols, rows], rtol=1e-8, atol=0):
        raise ValueError("undirected matrices must be symmetric.")
    scale = np.max(np.abs(values), axis=1, keepdims=True)
    values = values / np.where(scale > 0, scale, 1)
    centered = values - values.mean(axis=1, keepdims=True)
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    # A row of near-constant edges is legitimate, but exactly constant post-scaling
    # values can have a nonzero round-off residual after subtracting their mean.
    valid = (length > 0) & np.any(values != values[:, :1], axis=1, keepdims=True)
    return np.divide(centered, length, out=np.full_like(centered, np.nan), where=valid)


def connectivity_similarity(
    first: ArrayLike, second: ArrayLike, *, directed: bool
) -> ConnectivitySimilarity:
    """Compute descriptive cross-session Pearson correlations of edge profiles.

    Inputs must share the shape (subjects, nodes, nodes) and use the same subject and
    node order. The upper triangle is used for undirected graphs and each ordered edge
    is used for directed graphs. Diagonal weights are ignored and off-diagonal weights
    must be finite. Correlations of constant profiles are NaN. Between-subject values
    compare distinct subjects across the two sessions and reuse participants, so the
    cross-session correlations provide descriptive summaries of the matched cohort.
    """
    a, b = _real_array(first), _real_array(second)
    if a.ndim != 3 or a.shape != b.shape or a.shape[1] != a.shape[2]:
        raise ValueError("first and second must share shape (subjects, nodes, nodes).")
    if not isinstance(directed, bool | np.bool_):
        raise ValueError("directed must be a boolean.")
    n, p, _ = a.shape
    if p < 2 or (p < 3 and not directed):
        raise ValueError("at least two off-diagonal edges are needed.")
    rows, cols = np.where(~np.eye(p, dtype=bool)) if directed else np.triu_indices(p, 1)
    first_profiles = _edge_profiles(a, rows, cols, directed)
    second_profiles = _edge_profiles(b, rows, cols, directed)
    cross = np.clip(first_profiles @ second_profiles.T, -1, 1)
    return ConnectivitySimilarity(cross, cross.diagonal().copy(), cross[~np.eye(n, dtype=bool)])
