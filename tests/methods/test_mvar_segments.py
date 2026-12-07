"""Segment-aware VAR rows: no lag window and no whiteness pair reaches across a seam.

The reference is the hand-written ds004998 analysis, which pads every recording with
``MAX_ORDER + 1 = 31`` invalid zero samples before concatenating (``load_state``).
"""

import numpy as np
import pytest

from dirconn import GC, SSGC, TimeSeries
from dirconn.diagnostics.spectral_range import spectral_dynamic_range
from dirconn.methods.base import residual_whiteness_check
from dirconn.methods.mvar import fit_var, row_mask, seam_blocks, select_order

GAP = 31  # MAX_ORDER + 1 of the hand-written analysis

pytestmark = pytest.mark.filterwarnings("ignore::dirconn.data.exceptions.DirconnWarning")


def _var2(seed, n):
    """3 channels, VAR(2): channel 0 drives channel 1 at lags 1 and 2."""
    rng = np.random.default_rng(seed)
    x = np.zeros((3, n + 100))
    e = rng.standard_normal((3, n + 100))
    a1 = np.array([[0.5, 0, 0], [0.4, 0.3, 0], [0, 0, 0.5]])
    a2 = np.array([[-0.2, 0, 0], [0.2, -0.1, 0], [0, 0, -0.2]])
    for t in range(2, n + 100):
        x[:, t] = a1 @ x[:, t - 1] + a2 @ x[:, t - 2] + e[:, t]
    return x[:, 100:]


def _var_part(seed, n, gap=None):
    x = _var2(seed, n)
    v = np.ones(n, bool)
    if gap:
        v[gap[0] : gap[1]] = False
    return x, v


def _padded(parts):
    xs, vs = [], []
    for x, v in parts:
        xs += [np.where(v, x, 0.0), np.zeros((x.shape[0], GAP))]
        vs += [v, np.zeros(GAP, bool)]
    return np.concatenate(xs, 1), np.concatenate(vs)


def _layouts(parts):
    c = TimeSeries.concatenate([TimeSeries.from_array(x, 256.0, valid=v) for x, v in parts])
    px, pv = _padded(parts)
    return c, TimeSeries.from_array(px, 256.0, valid=pv)


def _to_part_time(index, lengths):
    """Global sample indices as (part, local time); fails for an index in a padding gap."""
    starts = np.cumsum([0, *lengths[:-1]])
    out = []
    for t in index:
        part = int(np.searchsorted(starts, t, side="right")) - 1
        out.append((part, int(t - starts[part])))
    return out


def test_no_row_crosses_a_seam_and_rows_match_the_padded_layout():
    parts = [_var_part(1, 600, gap=(200, 230)), _var_part(2, 500)]
    c, p = _layouts(parts)
    for order in (1, 3, 30):
        ours = np.flatnonzero(row_mask(c.valid, None, order, c.n_times, segments=c.segments)[0])
        hand = np.flatnonzero(row_mask(p.valid, None, order, p.n_times)[0])
        ours_t = _to_part_time(ours + order, [600, 500])
        hand_t = _to_part_time(hand + order, [600 + GAP, 500 + GAP])
        assert all(local < 600 for part, local in hand_t if part == 0)
        assert ours_t == hand_t
        # no row of part 1 reaches back into part 0
        assert min(local for part, local in ours_t if part == 1) >= order


def test_touching_parts_without_a_mask_still_never_share_a_row():
    a, b = _var2(4, 300), _var2(5, 300)
    c = TimeSeries.concatenate([TimeSeries.from_array(a, 256.0), TimeSeries.from_array(b, 256.0)])
    assert c.valid is None and c.has_mask
    rows = row_mask(c.valid, c.predict, 3, c.n_times, segments=c.segments)
    predicted = np.flatnonzero(rows[0]) + 3
    assert not np.isin(predicted, [300, 301, 302]).any()
    assert rows.sum() == 2 * (300 - 3)


def _whiteness(result):
    checks = {c.name: c for c in result.provenance.assumptions.checks}
    return checks["residual_whiteness"]


def test_gc_ssgc_bic_match_the_padded_layout():
    parts = [_var_part(1, 3000, gap=(900, 960)), _var_part(2, 2500)]
    c, p = _layouts(parts)
    np.testing.assert_allclose(select_order(c, 30).bic, select_order(p, 30).bic, rtol=1e-12, atol=0)
    for est in (
        GC(order=3),
        SSGC(order=3, freqs=np.arange(1.0, 60.5, 0.5), check_order_stability=False),
    ):
        a, b = est.fit(c), est.fit(p)
        # R10; measured max rel 1.9e-12 (SSGC, a value of 1e-4 off by 2e-16), max abs 2.0e-15
        np.testing.assert_allclose(a.values, b.values, rtol=1e-12, atol=1e-15)
        if "n_obs" in (b.provenance.details or {}):
            assert a.provenance.details["n_obs"] == b.provenance.details["n_obs"]
        wa, wb = _whiteness(a), _whiteness(b)
        assert wa.status == wb.status
        np.testing.assert_allclose(wa.value, wb.value, rtol=1e-9)  # R3: same pairs


def test_whiteness_pairs_equal_the_padded_layout():
    parts = [_var_part(1, 1500, gap=(400, 450)), _var_part(2, 1200)]
    c, p = _layouts(parts)
    order = 3
    fc = fit_var(c, order)
    fp = fit_var(p, order)
    rows_c = row_mask(c.valid, c.predict, order, c.n_times, segments=c.segments)
    rows_p = row_mask(p.valid, p.predict, order, p.n_times)
    seams = seam_blocks(c.valid, c.segments)[:, order:]
    wc = residual_whiteness_check(fc.residuals, 1, order, rows=rows_c, seams=seams)
    wp = residual_whiteness_check(fp.residuals, 1, order, rows=rows_p)
    np.testing.assert_allclose(wc.value, wp.value, rtol=1e-9)
    # without the seams the pairs across the junction count, and the p-value moves
    wrong = residual_whiteness_check(fc.residuals, 1, order, rows=rows_c)
    assert wrong.value != pytest.approx(wp.value, rel=1e-9)


def test_seam_blocks_count_only_touching_segment_changes():
    seg = np.array([[0, 0, 1, 1, -1, 2, 2, 3]])
    valid = seg >= 0
    assert seam_blocks(valid, seg).tolist() == [[0, 0, 1, 1, 1, 1, 1, 2]]


def test_unsegmented_data_are_unchanged():
    x, v = _var_part(3, 800, gap=(100, 120))
    ts = TimeSeries.from_array(x, 256.0, valid=v)
    assert ts.segments is None
    assert np.array_equal(
        row_mask(ts.valid, None, 3, ts.n_times),
        row_mask(ts.valid, None, 3, ts.n_times, segments=None),
    )


def test_spectral_range_uses_each_segment():
    parts = [_var_part(1, 2000), _var_part(2, 2000)]
    c = TimeSeries.concatenate([TimeSeries.from_array(x, 256.0, valid=v) for x, v in parts])
    separate = TimeSeries.from_array(
        np.stack([parts[0][0], parts[1][0]]), 256.0, segmentation="epoched"
    )
    bands = {"beta": (13.0, 30.0)}
    np.testing.assert_allclose(
        spectral_dynamic_range(c, bands).psd, spectral_dynamic_range(separate, bands).psd
    )
