"""TimeSeries.segments: invariants, concatenation and the operations that carry them."""

import dataclasses

import numpy as np
import pytest

from dirconn import ChannelMeta, ImCoh, TimeSeries
from dirconn.data.provenance import array_hash
from dirconn.methods.base import input_hash
from dirconn.methods.time_reversal import reverse_time
from dirconn.workflows._cache import load_timeseries, save_timeseries


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _part(rng, n, valid=None, region="M1"):
    ch = [
        ChannelMeta("a", node_kind="cortical", region=region),
        ChannelMeta("b", node_kind="direct"),
    ]
    return TimeSeries.from_array(rng.standard_normal((2, n)), 256.0, channels=ch, valid=valid)


def _one(**kwargs):
    return TimeSeries(np.zeros((1, 1, 5)), 1.0, (ChannelMeta("a"),), "continuous", **kwargs)


def test_segments_and_valid_must_agree():
    seg = np.array([[0, 0, -1, 1, 1]])
    with pytest.raises(ValueError, match="disagree"):
        _one(valid=np.ones((1, 5), bool), segments=seg)
    ts = _one(segments=seg)
    assert ts.valid.tolist() == [[True, True, False, True, True]]
    assert ts.segments.dtype == np.int64
    assert not ts.segments.flags.writeable


def test_segments_alone_with_every_sample_valid_store_no_mask():
    ts = _one(segments=np.zeros((1, 5), int))
    assert ts.valid is None
    assert not ts.has_mask


def test_a_segment_id_is_one_contiguous_run():
    with pytest.raises(ValueError, match="contiguous"):
        _one(segments=np.array([[0, 0, -1, 0, 0]]))
    with pytest.raises(ValueError, match=">= -1"):
        _one(segments=np.array([[0, 0, -2, 1, 1]]))


def test_a_segment_id_lives_in_one_trial():
    seg = np.array([[0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="contiguous"):
        TimeSeries(np.zeros((2, 1, 3)), 1.0, (ChannelMeta("a"),), "epoched", segments=seg)


def test_two_segments_in_a_trial_count_as_a_mask():
    ts = _one(segments=np.array([[0, 0, 1, 1, 1]]))
    assert ts.valid is None
    assert ts.has_mask


def test_effective_segments_follow_the_valid_runs(rng):
    v = np.ones(10, bool)
    v[3:5] = False
    ts = _part(rng, 10, valid=v)
    assert ts.segments is None
    assert ts.effective_segments().tolist() == [[0, 0, 0, -1, -1, 1, 1, 1, 1, 1]]
    assert _part(rng, 4).effective_segments().tolist() == [[0, 0, 0, 0]]


def test_concatenate_renumbers_and_never_merges_touching_parts(rng):
    a = _part(rng, 100)  # one segment, id 0
    v = np.ones(80, bool)
    v[40] = False
    b = _part(rng, 80, valid=v)  # two segments, ids 0 and 1
    c = TimeSeries.concatenate([a, b], sources=[{"acq": "MedOff"}, {"acq": "MedOff"}])
    seg = c.segments[0]
    assert seg[99] == 0 and seg[100] == 1 and seg[140] == -1 and seg[141] == 2
    assert c.has_mask and c.valid is not None and c.n_times == 180
    np.testing.assert_array_equal(c.data[0], np.concatenate([a.data[0], b.data[0]], axis=1))
    parts = c.history[-1]["parts"]
    assert c.history[-1]["step"] == "concatenate"
    assert [p["start"] for p in parts] == [0, 100]
    assert [p["stop"] for p in parts] == [100, 180]
    assert [p["n_valid"] for p in parts] == [100, 79]
    assert parts[0]["acq"] == "MedOff"
    assert c.tmin == 0.0


def test_concatenate_checks_channels_sfreq_and_segmentation(rng):
    with pytest.raises(ValueError, match="region"):
        TimeSeries.concatenate([_part(rng, 50), _part(rng, 50, region="SMA")])
    p = _part(rng, 50)
    moved = dataclasses.replace(
        p, channels=tuple(dataclasses.replace(ch, pos=(0.0, 0.0, 1.0)) for ch in p.channels)
    )
    TimeSeries.concatenate([p, moved])  # pos may differ
    with pytest.raises(ValueError, match="sfreq"):
        TimeSeries.concatenate([p, dataclasses.replace(p, sfreq=128.0)])
    epoched = TimeSeries.from_array(rng.standard_normal((2, 2, 10)), 256.0, segmentation="epoched")
    with pytest.raises(ValueError, match="continuous"):
        TimeSeries.concatenate([epoched, epoched])


def test_segments_travel_with_pick_reverse_and_cache(rng, tmp_path):
    c = TimeSeries.concatenate([_part(rng, 60), _part(rng, 40)])
    assert np.array_equal(c.pick(["b"]).segments, c.segments)
    assert np.array_equal(reverse_time(c).segments, c.segments[:, ::-1])
    assert np.array_equal(reverse_time(reverse_time(c)).data, c.data)
    save_timeseries(c, tmp_path / "x.npz")
    assert np.array_equal(load_timeseries(tmp_path / "x.npz").segments, c.segments)
    plain = _part(rng, 30)
    save_timeseries(plain, tmp_path / "y.npz")
    assert load_timeseries(tmp_path / "y.npz").segments is None


def test_input_hash_unchanged_without_segments_and_changed_with_them(rng):
    p = _part(rng, 60)
    assert input_hash(p) == array_hash(p.data)
    c = TimeSeries.concatenate([_part(rng, 60), _part(rng, 40)])
    flat = TimeSeries(c.data, c.sfreq, c.channels, "continuous")
    assert input_hash(c) != input_hash(flat)


def test_lock_drops_epochs_that_cross_a_seam(rng):
    c = TimeSeries.concatenate([_part(rng, 100), _part(rng, 100)])
    out = c.lock([50 / 256, 100 / 256, 150 / 256], -10 / 256, 10 / 256)
    assert out.n_trials == 2
    assert out.history[-1]["dropped_segment"] == [100 / 256]


def test_methods_without_mask_support_refuse_multi_segment_data(rng):
    c = TimeSeries.concatenate([_part(rng, 400), _part(rng, 400)])
    with pytest.raises(ValueError, match="mask"):
        ImCoh().fit(c)  # supports_mask=False (methods/coherency.py)


def test_with_valid_splits_a_segment_and_renumbers(rng):
    c = TimeSeries.concatenate([_part(rng, 60), _part(rng, 40)])
    v = c.effective_segments() >= 0
    v[0, 10:20] = False
    out = c.with_valid(v)
    assert (out.segments[0, :10] == 0).all()
    assert (out.segments[0, 10:20] == -1).all()
    assert (out.segments[0, 20:60] == 1).all()
    assert (out.segments[0, 60:] == 2).all()
    assert np.array_equal(out.data, c.data)
    assert out.history[-1] == {"step": "with_valid", "n_invalidated": 10}


def test_with_valid_cannot_mark_samples_valid(rng):
    v = np.ones(10, bool)
    v[3:5] = False
    ts = _part(rng, 10, valid=v)
    with pytest.raises(ValueError, match="only mark"):
        ts.with_valid(np.ones((1, 10), bool))


def test_with_valid_without_segments_keeps_none(rng):
    v = np.ones((1, 10), bool)
    v[0, 2] = False
    out = _part(rng, 10).with_valid(v)
    assert out.segments is None
    assert not out.valid[0, 2]
    assert out.has_mask


def test_with_valid_all_true_stores_no_mask(rng):
    assert _part(rng, 10).with_valid(np.ones((1, 10), bool)).valid is None


def test_with_valid_keeps_invalid_samples_and_counts_only_new_ones(rng):
    v = np.ones(20, bool)
    v[3:5] = False
    ts = _part(rng, 20, valid=v)
    new = np.array(ts.valid, copy=True)
    new[0, 10:13] = False
    out = ts.with_valid(new)
    assert not out.valid[0, 3:5].any()
    assert not out.valid[0, 10:13].any()
    assert int(out.valid.sum()) == 15
    assert out.history[-1] == {"step": "with_valid", "n_invalidated": 3}


def test_with_valid_on_epochs_renumbers_and_keeps_the_rest():
    segments = np.array([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [2] * 10])
    predict = np.ones((2, 10), bool)
    predict[0, :2] = False
    predict[1, 7] = False
    channels = (ChannelMeta("a", node_kind="cortical"), ChannelMeta("b", node_kind="direct"))
    data = np.random.default_rng(1).standard_normal((2, 2, 10))
    ts = TimeSeries(data, 100.0, channels, "epoched", tmin=-0.5, predict=predict, segments=segments)
    new = np.ones((2, 10), bool)
    new[0, 2] = False
    new[1, 4:6] = False
    out = ts.with_valid(new)
    assert out.segments.tolist() == [
        [0, 0, -1, 1, 1, 2, 2, 2, 2, 2],
        [3, 3, 3, 3, -1, -1, 4, 4, 4, 4],
    ]
    assert np.array_equal(out.predict, predict)
    assert out.tmin == -0.5
    assert out.channels == channels
    assert out.segmentation == "epoched"
    assert np.array_equal(out.data, data)
    assert out.history[-1] == {"step": "with_valid", "n_invalidated": 3}


def test_with_valid_refuses_a_mask_that_is_not_boolean_or_has_the_wrong_shape(rng):
    ts = _part(rng, 10)
    with pytest.raises(TypeError, match="boolean"):
        ts.with_valid(np.ones((1, 10), int))
    with pytest.raises(ValueError, match="shape"):
        ts.with_valid(np.ones((1, 9), bool))
    with pytest.raises(ValueError, match="shape"):
        ts.with_valid(np.ones(10, bool))
