"""Sample selection by annotation prefixes (floor/ceil intervals, case-sensitive prefixes)."""

from types import SimpleNamespace

import mne
import numpy as np
import pytest

from dirconn import read_bids, write_roi_bids
from dirconn.io.annotations import AnnotationSelection, annotation_intervals, selection_mask

from .test_bids import roi_series


def _raw(annotations, n=1000, sf=100.0):
    raw = mne.io.RawArray(np.zeros((1, n)), mne.create_info(["a"], sf, "misc"), verbose="error")
    raw.set_annotations(mne.Annotations(*zip(*annotations, strict=True)) if annotations else None)
    return raw


def test_intervals_use_floor_and_ceil():
    m = annotation_intervals(_raw([(1.0037, 0.5, "BAD_x")]), ["BAD"])
    assert np.flatnonzero(m).tolist() == list(range(100, 151))  # MNE rounding gives 100..149


def test_prefix_match_is_case_sensitive():
    assert not annotation_intervals(_raw([(1.0, 0.5, "bad_x")]), ["BAD"]).any()


def _fake_raw(annotations, n=1000, sf=100.0, first_time=0.0):
    # MNE trims annotations to the data when they are set; a stand-in keeps them as given
    onset, duration, description = (np.array(v) for v in zip(*annotations, strict=True))
    return SimpleNamespace(
        n_times=n,
        info={"sfreq": sf},
        first_time=first_time,
        annotations=SimpleNamespace(onset=onset, duration=duration, description=description),
    )


def test_intervals_are_clipped_to_the_record():
    m = annotation_intervals(_fake_raw([(-0.5, 1.0, "BAD"), (9.8, 5.0, "BAD")]), ["BAD"])
    assert np.flatnonzero(m).tolist() == list(range(0, 50)) + list(range(980, 1000))


def test_intervals_count_from_the_first_sample():
    raw = _raw([(3.0, 0.5, "BAD")])
    raw.crop(tmin=1.0)  # first_time becomes 1.0 s; the annotation keeps its absolute onset
    assert np.flatnonzero(annotation_intervals(raw, ["BAD"])).tolist() == list(range(200, 250))


def test_selection_keeps_rest_minus_bad_and_move():
    raw = _raw([(1.0, 5.0, "rest"), (2.0, 0.5, "BAD_seg"), (4.0, 0.5, "EMG_move_l")])
    m = selection_mask(raw, AnnotationSelection(keep=("rest",), bad=("BAD", "EMG_move")))
    expected = annotation_intervals(raw, ["rest"]) & ~annotation_intervals(raw, ["BAD", "EMG_move"])
    np.testing.assert_array_equal(m, expected)
    assert m.sum() == 400


def test_selection_without_annotations_is_none():
    assert selection_mask(_raw([]), AnnotationSelection()) is None
    assert selection_mask(_raw([(1.0, 0.5, "rest")]), AnnotationSelection()) is None


def test_roi_file_keeps_annotations_and_the_reader_applies_them(tmp_path):
    ann = mne.Annotations([1.0, 2.0], [5.0, 0.5], ["rest", "BAD_seg"])
    write_roi_bids(
        roi_series(n_times=2000),
        tmp_path,
        subject="01",
        task="rest",
        description="dk",
        annotations=ann,
    )
    ts = read_bids(
        tmp_path,
        subject="01",
        task="rest",
        level="roi",
        description="dk",
        nan="mask",
        annotations=AnnotationSelection(keep=("rest",)),
    )
    raw = mne.io.read_raw_fif(next(tmp_path.rglob("*_eeg.fif")), verbose="error")
    expected = annotation_intervals(raw, ["rest"]) & ~annotation_intervals(raw, ["BAD"])
    assert 0 < expected.sum() < expected.size
    np.testing.assert_array_equal(ts.valid[0], expected)


def test_annotations_need_nan_mask_and_exclude_bad_annotations(tmp_path):
    write_roi_bids(roi_series(), tmp_path, subject="01", task="rest", description="dk")
    common = {"subject": "01", "task": "rest", "level": "roi", "description": "dk"}
    with pytest.raises(ValueError, match="nan='mask'"):
        read_bids(tmp_path, **common, annotations=AnnotationSelection())
    with pytest.raises(ValueError, match="bad_annotations"):
        read_bids(
            tmp_path,
            **common,
            nan="mask",
            bad_annotations="mask",
            annotations=AnnotationSelection(),
        )


def test_an_annotation_wholly_outside_the_record_marks_nothing():
    raw = _fake_raw([(-5.0, 1.0, "BAD"), (12.0, 1.0, "BAD")])
    assert not annotation_intervals(raw, ["BAD"]).any()
