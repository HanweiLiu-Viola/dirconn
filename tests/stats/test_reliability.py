import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

from dirconn.stats.reliability import (
    bland_altman,
    connectivity_similarity,
    group_summary,
    icc_absolute,
    paired_comparison,
    subject_session_values,
)


def test_icc_agreement_penalizes_a_constant_session_shift():
    a = np.arange(3)
    same = icc_absolute(np.column_stack([a, a]), n_bootstrap=0)
    shifted = icc_absolute(np.column_stack([a, a + 1]), n_bootstrap=0)
    assert same.icc == pytest.approx(1)
    assert shifted.icc == pytest.approx(2 / 3)
    assert shifted.n == 3
    assert shifted.n_sessions == 2
    assert shifted.status == "ok"
    assert np.isnan(shifted.ci_low)


def test_icc_shrout_fleiss_published_example():
    # Shrout & Fleiss (1979), Tables 2 and 4, report ICC(2,1) of 0.29.
    ratings = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    result = icc_absolute(ratings, n_bootstrap=400, seed=728)
    assert result.icc == pytest.approx(0.29, abs=0.005)
    assert result.n_bootstrap_valid == 400
    assert result.ci_low < result.icc < result.ci_high
    assert result == icc_absolute(ratings, n_bootstrap=400, seed=728)


def test_icc_missing_constant_negative_and_singular():
    single = icc_absolute([[1, 1], [1, np.nan]])
    assert single.n == 1
    assert single.status == "invalid:too_few_subjects"
    assert np.isnan(single.icc)
    constant = icc_absolute(np.full((6, 2), 0.1))
    assert constant.status == "invalid:constant"
    assert np.isnan(constant.icc)
    negative = icc_absolute([[0, 2], [1, 1], [2, 0]], n_bootstrap=0)
    assert negative.icc == pytest.approx(-3)
    singular = icc_absolute([[0, 1], [1, 0]])
    assert singular.status == "invalid:singular"


def test_icc_resampling_keeps_pairs_and_reports_degenerate_draws():
    diagonal = np.array([[1.0, 1.0], [2.0, 2.0]])
    tiny_sample = icc_absolute(diagonal, n_bootstrap=1000, seed=30)
    assert tiny_sample.icc == pytest.approx(1)
    assert 400 < tiny_sample.n_bootstrap_valid < 600
    assert np.isnan(tiny_sample.ci_low)
    enough_subjects = np.tile(np.arange(20)[:, None], (1, 2))
    nondegenerate = icc_absolute(enough_subjects, n_bootstrap=100, seed=30)
    assert (nondegenerate.ci_low, nondegenerate.ci_high) == pytest.approx((1, 1))


def test_pair_comparison_checks_paired_scipy_results_and_intervals():
    first = np.arange(8.0)
    second = first + np.array([-3, -1, 2, 4, 5, 7, 8, 10])
    first[-1] = np.nan
    result = paired_comparison(first, second, n_bootstrap=500, seed=7)
    expected_t = stats.ttest_rel(second[:-1], first[:-1])
    expected_w = stats.wilcoxon(second[:-1] - first[:-1], method="exact")
    assert result.n == 7
    assert result.t_statistic == pytest.approx(expected_t.statistic)
    assert result.t_pvalue == pytest.approx(expected_t.pvalue)
    assert result.signed_rank.p == expected_w.pvalue
    assert result.cohens_dz == pytest.approx(expected_t.statistic / np.sqrt(7))
    assert result.ci_low < result.mean_difference < result.ci_high
    assert result.cohens_dz_ci[0] < result.cohens_dz < result.cohens_dz_ci[1]
    assert result == paired_comparison(first, second, n_bootstrap=500, seed=7)


def test_constant_and_missing_differences():
    empty = paired_comparison([np.nan], [1])
    assert empty.n == 0
    assert np.isnan(empty.mean_difference)
    one_pair = paired_comparison([1, np.nan], [3, 4])
    assert one_pair.n == 1
    assert one_pair.mean_difference == 2
    assert np.isnan(one_pair.sd_difference)
    constant = paired_comparison(np.zeros(57), np.full(57, 0.1))
    assert constant.sd_difference == 0
    assert constant.mean_difference == constant.ci_low == constant.ci_high == 0.1
    assert np.isnan(constant.t_pvalue)
    assert np.isnan(constant.cohens_dz)
    zero = paired_comparison(np.arange(6), np.arange(6))
    assert np.isnan(zero.signed_rank.p)
    assert zero.signed_rank.n_zero == 6


def test_bland_altman_limits_and_direction():
    first = np.arange(6)
    second = first + np.array([-2, 0, 1, 3, 4, 6])
    result = bland_altman(first, second, n_bootstrap=300)
    expected_sd = np.std(second - first, ddof=1)
    assert result.n == 6
    assert result.bias == pytest.approx(2)
    assert result.sd_difference == pytest.approx(expected_sd)
    assert result.loa_low == pytest.approx(2 - 1.959963984540054 * expected_sd)
    assert result.loa_high == pytest.approx(2 + 1.959963984540054 * expected_sd)
    reverse = bland_altman(second, first, n_bootstrap=300)
    assert reverse.loa_low == pytest.approx(-result.loa_high)
    assert reverse.loa_low_ci == pytest.approx(tuple(-np.array(result.loa_high_ci)[::-1]))
    assert result == bland_altman(first, second, n_bootstrap=300)
    constant = bland_altman(np.zeros(6), np.full(6, 0.1))
    assert constant.loa_high == constant.loa_low == constant.bias == 0.1


def test_subject_session_alignment_and_duplicate_rejection():
    frame = pd.DataFrame(
        {
            "id": ["b", "c", "a", "a", "b", "d"],
            "visit": ["v2", "v2", "v1", "v2", "v1", "v3"],
            "score": [10, 18, 30, 20, 12, 41],
        }
    )
    kwargs = {"sessions": ["v2", "v1"], "value": "score", "subject": "id", "session": "visit"}
    wide = subject_session_values(frame, **kwargs)
    assert wide.index.tolist() == ["a", "b", "c"]
    assert wide.columns.tolist() == ["v2", "v1"]
    assert_allclose(wide.values, [[20, 30], [10, 12], [18, np.nan]])
    with pytest.raises(ValueError, match="must occur once"):
        subject_session_values(pd.concat([frame, frame.iloc[:1]]), **kwargs)


def test_group_summary_with_missing_features_and_shared_subject_resamples():
    base = np.arange(12.0)
    data = np.column_stack([base, 2 * base + 7, np.full(base.shape, np.nan)])
    data[0, :2] = np.nan
    summary = group_summary(data, n_bootstrap=600, seed=9)
    assert_array_equal(summary.n, [11, 11, 0])
    assert_allclose(summary.mean, [6, 19, np.nan])
    assert_allclose(summary.sd, [np.std(base[1:], ddof=1), 2 * np.std(base[1:], ddof=1), np.nan])
    assert summary.ci_high[1] == pytest.approx(2 * summary.ci_high[0] + 7)
    assert summary.ci_low[1] == pytest.approx(2 * summary.ci_low[0] + 7)
    assert np.isnan(summary.ci_low[2])
    repeat = group_summary(data, n_bootstrap=600, seed=9)
    assert_array_equal(summary.ci_low, repeat.ci_low)
    assert_array_equal(summary.ci_high, repeat.ci_high)
    assert group_summary(np.empty((0, 2, 3))).mean.shape == (2, 3)
    assert group_summary(base).mean == pytest.approx(5.5)


def test_undirected_connectivity_similarity_uses_unique_edges_ignoring_diagonals():
    rows, cols = np.triu_indices(3, 1)
    first = np.full((2, 3, 3), np.nan)
    first[:, rows, cols] = first[:, cols, rows] = [[1, 2, 3], [3, 2, 1]]
    second = first.copy()
    second[0] = 4 * first[0] + 20
    second[1, rows, cols] = second[1, cols, rows] = 0.1
    result = connectivity_similarity(first, second, directed=False)
    assert_allclose(result.cross_session, [[1, np.nan], [-1, np.nan]])
    assert_allclose(result.within_subject, [1, np.nan])
    assert_allclose(result.between_subject, [np.nan, -1])


def test_directed_connectivity_similarity_uses_both_triangles():
    first = np.array([[[np.nan, 1, 2], [3, np.nan, 4], [5, 6, np.nan]]])
    second = first.transpose(0, 2, 1)
    result = connectivity_similarity(first, second, directed=True)
    off_diag = ~np.eye(3, dtype=bool)
    reference = stats.pearsonr(first[0, off_diag], second[0, off_diag]).statistic
    assert result.within_subject[0] == pytest.approx(reference)
    with pytest.raises(ValueError, match="must be symmetric"):
        connectivity_similarity(first, second, directed=False)


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"confidence": 1}, {"n_bootstrap": 1}])
def test_resampling_option_validation(kwargs):
    with pytest.raises(ValueError):
        icc_absolute([[1, 1], [2, 2]], **kwargs)
