"""Preparation of a participant record: mask padding, cleaning, resampling, z-score, event lock.

Every step is a pure function: it returns a new :class:`~dirconn.data.timeseries.TimeSeries` with
one entry appended to ``history`` and never touches its input, the disk or any global state.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from dirconn.data.timeseries import TimeSeries
from dirconn.workflows.config import LockConfig, PrepareConfig

__all__ = [
    "NoValidSamplesError",
    "crop_to_valid",
    "drop_short_runs",
    "lock_events",
    "pad_invalid",
    "prepare",
    "reject_robust_z",
    "resample",
    "zscore",
]


class NoValidSamplesError(ValueError):
    """A record has no valid sample left after its preparation."""


def _with_step(ts: TimeSeries, step: dict[str, Any], **changes: Any) -> TimeSeries:
    return dataclasses.replace(ts, history=(*ts.history, step), **changes)


def pad_invalid(ts: TimeSeries, seconds: float) -> TimeSeries:
    """Widen every invalid region by ``seconds`` on both sides.

    Parameters
    ----------
    ts : TimeSeries
        The record. Without a ``valid`` mask it is returned unchanged.
    seconds : float
        Padding in seconds; ``round(seconds * sfreq)`` samples are added on each side of every
        invalid run, per trial.

    Returns
    -------
    TimeSeries
        The record with a wider invalid region; ``predict`` is untouched.
    """
    if ts.valid is None:
        return ts
    n = round(seconds * ts.sfreq)
    invalid = ~np.asarray(ts.valid, dtype=bool)
    before = int(invalid.sum())
    if n > 0:
        invalid = ndimage.binary_dilation(invalid, structure=np.ones((1, 2 * n + 1), dtype=bool))
    step = {
        "step": "pad_invalid",
        "seconds": seconds,
        "invalid_before": before,
        "invalid_after": int(invalid.sum()),
    }
    return _with_step(ts, step, valid=~invalid)


def _valid_of(ts: TimeSeries) -> np.ndarray:
    if ts.valid is None:
        return np.ones((ts.n_trials, ts.n_times), dtype=bool)
    return np.asarray(ts.valid, dtype=bool)


def _require_continuous(ts: TimeSeries, step: str) -> None:
    if ts.segmentation != "continuous":
        raise ValueError(f"{step} works on continuous data only; these are epoched.")


def reject_robust_z(ts: TimeSeries, threshold: float, pad_seconds: float) -> TimeSeries:
    """Mask the samples where any channel is an outlier by a robust z-score, with padding.

    Parameters
    ----------
    ts : TimeSeries
        A continuous record.
    threshold : float
        A valid sample is a hit when, in any channel, ``|x - median| / (1.4826 * MAD)`` exceeds
        it; median and MAD are taken per channel over the valid samples.
    pad_seconds : float
        ``int(pad_seconds * sfreq)`` samples on both sides of every hit are masked too.

    Returns
    -------
    TimeSeries
        The record with the hits and their padding marked invalid. The history entry records
        ``threshold``, ``pad_samples``, ``n_hits`` and ``n_rejected`` (valid samples masked).

    Raises
    ------
    ValueError
        For epoched data.
    NoValidSamplesError
        If the record has no valid sample to take the median from.
    """
    _require_continuous(ts, "reject_robust_z")
    x = np.asarray(ts.data[0])
    valid = _valid_of(ts)[0]
    if not valid.any():
        raise NoValidSamplesError("reject_robust_z: the record has no valid sample.")
    v = x[:, valid]
    med = np.median(v, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(v - med), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = (np.abs(x - med) / mad > threshold).any(axis=0) & valid
    pad = int(pad_seconds * ts.sfreq)
    n = x.shape[1]
    idx = np.flatnonzero(hit)
    edges = np.zeros(n + 1, dtype=np.int64)
    np.add.at(edges, np.maximum(idx - pad, 0), 1)
    np.add.at(edges, np.minimum(idx + pad + 1, n), -1)
    spikes = np.cumsum(edges[:n]) > 0
    step = {
        "step": "reject_robust_z",
        "threshold": float(threshold),
        "pad_samples": pad,
        "n_hits": int(idx.size),
        "n_rejected": int((valid & spikes).sum()),
    }
    return _with_step(ts, step, valid=(valid & ~spikes)[None, :])


def drop_short_runs(ts: TimeSeries, min_seconds: float) -> TimeSeries:
    """Mask every run of valid samples shorter than ``min_seconds``.

    Parameters
    ----------
    ts : TimeSeries
        The record.
    min_seconds : float
        A run from ``start`` to ``stop`` (exclusive) is kept when
        ``stop - start >= min_seconds * sfreq``.

    Returns
    -------
    TimeSeries
        The record with the short runs marked invalid; the history entry records
        ``n_runs_dropped`` and ``n_samples_dropped``.
    """
    valid = _valid_of(ts)
    out = np.zeros_like(valid)
    dropped = 0
    for trial in range(valid.shape[0]):
        d = np.diff(np.concatenate([[0], valid[trial].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            if b - a >= min_seconds * ts.sfreq:
                out[trial, a:b] = True
            else:
                dropped += 1
    step = {
        "step": "drop_short_runs",
        "min_seconds": float(min_seconds),
        "n_runs_dropped": dropped,
        "n_samples_dropped": int(valid.sum() - out.sum()),
    }
    return _with_step(ts, step, valid=out)


def crop_to_valid(ts: TimeSeries) -> TimeSeries:
    """Cut a continuous record to the span from its first to its last valid sample.

    Parameters
    ----------
    ts : TimeSeries
        A continuous record.

    Returns
    -------
    TimeSeries
        The samples ``[start, stop)``, with ``tmin`` moved later by ``start / sfreq``; the
        history entry records ``start`` and ``stop``.

    Raises
    ------
    ValueError
        For epoched data.
    NoValidSamplesError
        If no sample is valid.
    """
    _require_continuous(ts, "crop_to_valid")
    valid = _valid_of(ts)[0]
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        raise NoValidSamplesError(
            "The record has no valid sample left after cleaning (annotation selection, spike "
            "rejection and short-run removal); there is nothing to analyse."
        )
    start, stop = int(idx[0]), int(idx[-1]) + 1
    keep = slice(start, stop)
    changes: dict[str, Any] = {
        "data": np.asarray(ts.data)[:, :, keep],
        "tmin": ts.tmin + start / ts.sfreq,
    }
    if ts.valid is not None:
        changes["valid"] = np.asarray(ts.valid)[:, keep]
    if ts.predict is not None:
        changes["predict"] = np.asarray(ts.predict)[:, keep]
    return _with_step(ts, {"step": "crop_to_valid", "start": start, "stop": stop}, **changes)


def _resample_mask(
    mask: np.ndarray, up: int, down: int, n_out: int, *, require_all: bool
) -> np.ndarray:
    """Resample a mask; output sample ``j`` covers the original samples ``[j*d/u, (j+1)*d/u)``."""
    n_trials, n_in = mask.shape
    j = np.arange(n_out)
    start = np.minimum((j * down) // up, n_in - 1)
    end = np.minimum(-((-(j + 1) * down) // up), n_in)  # ceil((j + 1) * down / up)
    end = np.maximum(end, start + 1)
    counted = mask if require_all else ~mask
    counts = np.zeros((n_trials, n_in + 1), dtype=np.int64)
    np.cumsum(counted, axis=1, out=counts[:, 1:])
    inside = counts[:, end] - counts[:, start]
    if require_all:
        return inside == (end - start)[None, :]
    return inside == 0


def resample(ts: TimeSeries, sfreq: float) -> TimeSeries:
    """Resample to ``sfreq`` Hz with a polyphase filter, guarding against filter leakage.

    Parameters
    ----------
    ts : TimeSeries
        The record.
    sfreq : float
        Target rate in Hz. The ratio to the current rate must be a fraction with denominator at
        most 10000 that reproduces ``sfreq`` exactly; an equal rate returns the record unchanged.

    Returns
    -------
    TimeSeries
        The resampled record. Data at invalid samples is zeroed before filtering. An output
        sample is invalid when any original sample it covers was invalid, or when it lies within
        ``guard_samples`` output samples (the filter's half-length) of such a sample. It is a
        ``predict`` sample only when all original samples it covers were. The edge transients
        are cut off rather than masked: ``guard_samples`` samples are removed from both ends of
        every trial and ``tmin`` moves later by ``guard_samples / sfreq``, so the time of every
        remaining sample is unchanged. ``valid`` is ``None`` when the input had no mask. The
        history entry records ``up``, ``down``, ``guard_samples`` (cut from each end) and the
        new ``tmin``.

    Raises
    ------
    ValueError
        If the rate ratio is not exactly representable (the message names the nearest rate), or
        a trial is too short to keep any sample after the edges are cut.
    """
    if sfreq == ts.sfreq:
        return ts
    frac = Fraction(sfreq / ts.sfreq).limit_denominator(10000)
    up, down = frac.numerator, frac.denominator
    achieved = float(frac) * ts.sfreq
    if up < 1 or abs(achieved - sfreq) > 1e-9 * sfreq:
        raise ValueError(
            f"Cannot resample {ts.sfreq} Hz to {sfreq} Hz: the ratio is not representable as a "
            f"fraction with denominator <= 10000 (nearest representable rate: {achieved} Hz). "
            "Choose a target rate with an exact ratio."
        )
    data = np.array(ts.data)
    if ts.valid is not None:
        data = np.where(np.asarray(ts.valid, dtype=bool)[:, None, :], data, 0.0)
    data = signal.resample_poly(data, up, down, axis=-1)
    n_out = data.shape[-1]
    half = -(-10 * max(up, down) // down)  # filter half-length in output samples
    if n_out <= 2 * half:
        raise ValueError(
            f"Cannot resample {ts.sfreq} Hz to {sfreq} Hz: a trial of {ts.n_times} samples keeps "
            f"no sample after cutting {half} filter-transient samples from each end."
        )
    valid = None
    if ts.valid is not None:
        valid = _resample_mask(np.asarray(ts.valid, dtype=bool), up, down, n_out, require_all=False)
        if half > 0:
            structure = np.ones((1, 2 * half + 1), dtype=bool)
            valid = ~ndimage.binary_dilation(~valid, structure=structure)
    predict = None
    if ts.predict is not None:
        predict = _resample_mask(
            np.asarray(ts.predict, dtype=bool), up, down, n_out, require_all=True
        )
    keep = slice(half, n_out - half)
    data = data[..., keep]
    if valid is not None:
        valid = valid[:, keep]
    if predict is not None:
        predict = predict[:, keep]
    tmin = ts.tmin + half / sfreq
    step = {
        "step": "resample",
        "from": ts.sfreq,
        "to": sfreq,
        "up": up,
        "down": down,
        "guard_samples": half,
        "tmin": tmin,
    }
    return _with_step(
        ts, step, data=data, sfreq=float(sfreq), tmin=tmin, valid=valid, predict=predict
    )


def zscore(ts: TimeSeries) -> TimeSeries:
    """Standardise every channel with the mean and std of its valid samples.

    Parameters
    ----------
    ts : TimeSeries
        The record; without a ``valid`` mask all samples count.

    Returns
    -------
    TimeSeries
        Linearly rescaled data; invalid samples are set to 0.

    Raises
    ------
    ValueError
        If a channel has zero standard deviation over its valid samples.
    """
    data = np.asarray(ts.data)
    keep: np.ndarray = np.ones((data.shape[0], data.shape[2]), dtype=bool)
    if ts.valid is not None:
        keep = np.asarray(ts.valid, dtype=bool)
    mean = np.zeros(data.shape[1])
    std = np.zeros(data.shape[1])
    if data.shape[0] == 1:
        # one record: the expression of the hand-written ds004998 analysis, to the last bit
        values = data[0][:, keep[0]]
        if values.size:
            mean = values.mean(axis=1)
            std = values.std(axis=1)
    else:
        for c in range(data.shape[1]):
            values = data[:, c, :][keep]
            if values.size:
                mean[c] = values.mean()
                std[c] = values.std()
    flat = np.flatnonzero(~(std > 0))
    if flat.size:
        raise ValueError(
            f"Cannot z-score channel {ts.names[int(flat[0])]!r}: zero variance over its valid "
            "samples."
        )
    out = (data - mean[None, :, None]) / std[None, :, None]
    if ts.valid is not None:
        out = np.where(keep[:, None, :], out, 0.0)
    return _with_step(ts, {"step": "zscore", "scope": "recording"}, data=out)


def lock_events(ts: TimeSeries, events_tsv: Path | None, cfg: LockConfig) -> TimeSeries:
    """Cut epochs around the configured events listed in a BIDS ``events.tsv``.

    Parameters
    ----------
    ts : TimeSeries
        A continuous record.
    events_tsv : Path or None
        The events file with ``onset`` (seconds) and ``trial_type`` columns.
    cfg : LockConfig
        Event names and the window; no events returns the record unchanged.

    Returns
    -------
    TimeSeries
        The epoched record, as produced by :meth:`TimeSeries.lock`.

    Raises
    ------
    ValueError
        If the record is not continuous, or events are requested without an events file.
    """
    if not cfg.events:
        return ts
    if ts.segmentation != "continuous":
        raise ValueError("Event locking needs a continuous record, got epoched data.")
    if events_tsv is None:
        raise ValueError(f"Events {list(cfg.events)} were requested but there is no events.tsv.")
    table = pd.read_csv(events_tsv, sep="\t")
    onsets = table.loc[table["trial_type"].isin(cfg.events), "onset"].to_numpy(dtype=float)
    return ts.lock(onsets, cfg.tmin, cfg.tmax)


def prepare(ts: TimeSeries, cfg: PrepareConfig, *, events_tsv: Path | None) -> TimeSeries:
    """Apply the preparation steps in order.

    Parameters
    ----------
    ts : TimeSeries
        The record as read.
    cfg : PrepareConfig
        Bad-segment handling, then resampling, z-score and event lock. In ``"mask"`` mode the
        order is pad, cleaning (when ``cfg.cleans``: robust-z spike rejection, short-run removal,
        crop to the valid span; continuous data only), resample, z-score, lock; resampling cuts
        the edge transients instead
        of masking them, so a record without bad segments carries no mask. In
        ``"ignore"`` mode it is resample, then the mask is dropped (the data at invalid samples
        stays as it is), then z-score and lock; ``n_invalid`` in the history entry is counted
        after resampling. The mask is dropped last so that estimators without mask support can
        run on the result.
    events_tsv : Path or None
        Events file used by the event lock.

    Returns
    -------
    TimeSeries
        The prepared record.
    """
    ignore = cfg.bad_segments == "ignore"
    if not ignore and cfg.pad_bad_seconds > 0:
        ts = pad_invalid(ts, cfg.pad_bad_seconds)
    if cfg.cleans:
        _require_continuous(
            ts, "Cleaning (prepare.keep_annotations, reject_robust_z, min_valid_run_seconds)"
        )
        if cfg.reject_robust_z is not None:
            ts = reject_robust_z(ts, cfg.reject_robust_z, cfg.reject_pad_seconds)
        if cfg.min_valid_run_seconds > 0:
            ts = drop_short_runs(ts, cfg.min_valid_run_seconds)
        ts = crop_to_valid(ts)
    if cfg.resample_hz is not None:
        ts = resample(ts, cfg.resample_hz)
    if ignore and ts.valid is not None:
        n_invalid = int((~np.asarray(ts.valid, dtype=bool)).sum())
        ts = _with_step(ts, {"step": "ignore_bad_segments", "n_invalid": n_invalid}, valid=None)
    if cfg.zscore:
        ts = zscore(ts)
    return lock_events(ts, events_tsv, cfg.lock)
