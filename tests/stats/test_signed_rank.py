from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata, wilcoxon

from dirconn.stats.signed_rank import CORRECTIONS, adjust, signed_rank_test

# Hand reference: `bh` and `test` copied verbatim from the hand implementation
# (dirconn-dev, analysis/ds004998_rest_beta/03_group_stats.py).


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = len(q)
    if n == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1)
    out[ok] = res
    return out


def test(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return dict(n=n, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan, p=np.nan, rbc=np.nan)
    w = wilcoxon(x, alternative="two-sided")
    r = pd.Series(np.abs(x)).rank().to_numpy()
    rbc = (r[x > 0].sum() - r[x < 0].sum()) / r.sum()  # matched-pairs rank-biserial
    return dict(
        n=n,
        median=np.median(x),
        q1=np.percentile(x, 25),
        q3=np.percentile(x, 75),
        mean=x.mean(),
        p=w.pvalue,
        rbc=rbc,
    )


test.__test__ = False  # a hand-reference helper, not a pytest test

PINNED = {"alternative": "two-sided", "zero_method": "wilcox", "correction": False}


def test_exact_branch_matches_the_hand_test_bitwise():
    x = np.random.default_rng(0).normal(0.3, 1, 19)
    result = signed_rank_test(x)
    hand = test(x)
    assert result.method == "exact"
    assert result.n == 19
    assert result.n_zero == 0
    assert result.n_ties == 0
    for field in ("p", "rbc", "median", "q1", "q3", "mean"):
        assert getattr(result, field) == hand[field], field
    # non-finite values are dropped before anything else, so every field is unchanged
    assert signed_rank_test(np.r_[x[:10], np.nan, np.inf, -np.inf, x[10:]]) == result


def test_zeros_choose_the_asymptotic_branch():
    x = [0.0, 0.0, 1.5, -0.2, 2.1, 3.3, 0.7]
    result = signed_rank_test(x)
    assert result.n == 7
    assert result.n_zero == 2
    assert result.n_ties == 0
    assert result.method == "asymptotic"
    direct = wilcoxon(x, method="asymptotic", **PINNED)
    assert result.p == direct.pvalue
    assert result.statistic == direct.statistic
    # descriptives on all 7 values, zeros included (the median of the non-zero values is 1.5)
    assert result.median == 0.7
    assert result.q1 == np.percentile(x, 25)
    assert result.q3 == np.percentile(x, 75)
    assert result.mean == np.mean(x)
    # rbc by definition, on the 5 non-zero values only: ranks of |x| are
    # 0.2 -> 1, 0.7 -> 2, 1.5 -> 3, 2.1 -> 4, 3.3 -> 5; (14 - 1) / 15
    nz = np.array([1.5, -0.2, 2.1, 3.3, 0.7])
    r = rankdata(np.abs(nz))
    expected_rbc = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()
    assert result.rbc == expected_rbc
    assert expected_rbc == pytest.approx(13 / 15)


def test_ties_choose_the_asymptotic_branch():
    result = signed_rank_test([1.0, -1.0, 2.0, 3.0, 4.0, 5.0])
    assert result.n_zero == 0
    assert result.n_ties == 2
    assert result.method == "asymptotic"
    # R5: every member of a tie group counts (|x| = 1, 1, 1, 2, 3 -> 3)
    assert signed_rank_test([1.0, 1.0, -1.0, 2.0, 3.0]).n_ties == 3


def test_more_than_fifty_is_asymptotic():
    x = np.arange(1.0, 52.0) * np.where(np.arange(51) % 3 == 0, -1.0, 1.0)
    assert signed_rank_test(x).method == "asymptotic"
    assert signed_rank_test(x[:50]).method == "exact"


def test_fewer_than_five_reports_only_n():
    result = signed_rank_test([1.0, 2.0, np.nan, 3.0, 4.0])
    assert result.n == 4
    assert np.isnan(result.p)
    assert np.isnan(result.rbc)
    assert np.isnan(result.median)
    assert np.isnan(result.statistic)
    assert result.method is None
    assert result.n_zero is None
    assert result.n_ties is None


def test_invalid_arguments_are_refused():
    with pytest.raises(ValueError, match="min_n"):
        signed_rank_test([], min_n=0)
    with pytest.raises(ValueError, match="one-dimensional"):
        signed_rank_test(np.ones((2, 5)))


def test_all_zero_differences_have_no_p():
    result = signed_rank_test([0.0] * 6)
    assert result.n == 6
    assert result.n_zero == 6
    assert result.method is None
    assert np.isnan(result.p)
    assert np.isnan(result.rbc)
    assert np.isnan(result.statistic)
    assert result.median == 0.0


def test_parameters_are_pinned():
    exact = np.random.default_rng(1).normal(0.0, 1, 12)
    asymptotic = [0.0, 1.5, -0.2, 2.1, 3.3, 0.7]
    with mock.patch("dirconn.stats.signed_rank.wilcoxon", wraps=wilcoxon) as spy:
        signed_rank_test(exact)
        signed_rank_test(asymptotic)
    assert spy.call_count == 2
    methods = [call.kwargs["method"] for call in spy.call_args_list]
    assert methods == ["exact", "asymptotic"]
    for call, method in zip(spy.call_args_list, methods, strict=True):
        assert call.kwargs == {**PINNED, "method": method}
        assert len(call.args) == 1


def test_adjust_matches_the_hand_bh_and_holm():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.2])
    assert CORRECTIONS == ("fdr_bh", "holm", "bonferroni", "none")
    np.testing.assert_array_equal(adjust(p, "fdr_bh"), bh(p))
    # Holm over the m = 4 defined values, sorted 0.01, 0.03, 0.04, 0.2:
    #   0.01 * 4 = 0.04; 0.03 * 3 = 0.09; 0.04 * 2 = 0.08 -> running max 0.09; 0.2 * 1 = 0.2
    np.testing.assert_array_equal(adjust(p, "holm"), [0.04, 0.09, np.nan, 0.09, 0.2])
    np.testing.assert_array_equal(adjust(p, "none"), p)
    np.testing.assert_array_equal(adjust(p, "bonferroni"), np.minimum(p * 4, 1))
    with pytest.raises(ValueError, match="holm"):
        adjust(p, "sidak")
