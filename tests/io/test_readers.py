import numpy as np
import pytest

from dirconn.io.annotations import AnnotationSelection, selection_mask
from dirconn.io.readers import READERS, read_unit

ROI = "derivatives/dirconn-roi"
KINDS_ALL = ("cortical", "direct")


def _roi(bids_tiny, node_kinds):
    return read_unit(
        bids_tiny / ROI,
        subject="01",
        session=None,
        task="move",
        run=None,
        datatype="eeg",
        level="roi",
        description="DK",
        node_kinds=node_kinds,
    )


def test_roi_reader_returns_cortical_and_direct_nodes(bids_tiny):
    ts = _roi(bids_tiny, KINDS_ALL)
    assert list(ts.names) == ["precuneus-lh", "postcentral-lh", "superiorfrontal-lh", "STN-L"]
    assert {ch.node_kind for ch in ts.channels} == {"cortical", "direct"}


def test_node_kinds_filter_drops_direct_nodes(bids_tiny):
    ts = _roi(bids_tiny, ("cortical",))
    assert list(ts.names) == ["precuneus-lh", "postcentral-lh", "superiorfrontal-lh"]
    with pytest.raises(ValueError, match="cortical"):
        _roi(bids_tiny, ("direct",))


def test_sensor_reader_marks_bad_segments_invalid(bids_tiny):
    ts = read_unit(
        bids_tiny,
        subject="01",
        session=None,
        task="rest",
        run=None,
        datatype="eeg",
        level="sensor",
        description=None,
        node_kinds=(),
    )
    assert ts.has_mask
    summary = ts.mask_summary()
    assert 748 <= summary["n_samples"] - summary["n_valid"] <= 752


def test_unknown_pair_lists_known_readers(bids_tiny):
    assert ("eeg", "roi") in READERS
    with pytest.raises(KeyError, match=r"\('meg', 'sensor'\)"):
        read_unit(
            bids_tiny,
            subject="01",
            session=None,
            task="rest",
            run=None,
            datatype="emg",
            level="sensor",
            description=None,
            node_kinds=(),
        )


def test_sensor_reader_in_ignore_mode_keeps_the_bad_segment_samples(bids_tiny):
    ts = read_unit(
        bids_tiny,
        subject="01",
        session=None,
        task="rest",
        run=None,
        datatype="eeg",
        level="sensor",
        description=None,
        node_kinds=(),
        annotations=None,
    )
    assert not ts.has_mask
    start, stop = int(5.0 * ts.sfreq), int(5.8 * ts.sfreq)
    segment = ts.data[0, :, start:stop]
    assert np.all(np.isfinite(segment))
    assert np.count_nonzero(segment) > 0.9 * segment.size


def test_sensor_reader_masks_the_annotation_selection(bids_tiny):
    from mne_bids import BIDSPath, read_raw_bids

    ts = read_unit(
        bids_tiny,
        subject="01",
        session=None,
        task="rest",
        run=None,
        datatype="eeg",
        level="sensor",
        description=None,
        node_kinds=(),
        annotations=AnnotationSelection(),
    )
    path = BIDSPath(subject="01", task="rest", root=bids_tiny, datatype="eeg", suffix="eeg")
    raw = read_raw_bids(path, verbose="error")
    expected = selection_mask(raw, AnnotationSelection())
    np.testing.assert_array_equal(ts.valid[0], expected)
    # two BAD_segment annotations of 0.8 s and 0.7 s at 500 Hz
    assert int((~ts.valid).sum()) == 750
