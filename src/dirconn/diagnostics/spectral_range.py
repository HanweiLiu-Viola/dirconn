"""Spectral dynamic range of a record across the analysed bands.

A VAR model fitted to data whose power differs by many orders of magnitude between the bands of
interest is numerically ill-conditioned (a low-passed or strongly 1/f record, for example), so the
estimate in the weak band is unreliable. The diagnostic compares the Welch power of the bands per
channel and flags a large ratio.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from dirconn.data.provenance import AssumptionCheck
from dirconn.data.timeseries import TimeSeries

__all__ = [
    "SPECTRAL_RANGE_WARN_DB",
    "SpectralRange",
    "spectral_dynamic_range",
    "spectral_range_check",
]

SPECTRAL_RANGE_WARN_DB: float = 60.0
"""Dynamic range in dB above which :func:`spectral_range_check` warns.

The threshold is a conservative rule of thumb; it has not been calibrated on a benchmark.
"""


_POWER_FLOOR = 1e-30


def _round(x: Any) -> Any:
    """Round floats (scalars or nested lists of them) to 6 significant digits."""
    if isinstance(x, np.ndarray):
        return _round(x.tolist())
    if isinstance(x, list):
        return [_round(v) for v in x]
    return float(f"{float(x):.6g}")


@dataclass(frozen=True)
class SpectralRange:
    """Welch spectrum and band powers of a record.

    Parameters
    ----------
    names : tuple of str
        Channel names.
    freqs : numpy.ndarray
        Frequency grid in Hz, shape ``(n_freqs,)``.
    psd : numpy.ndarray
        Power spectral density, shape ``(n_channels, n_freqs)``.
    band_power : dict of str to numpy.ndarray
        Mean PSD inside each band per channel, shape ``(n_channels,)``.
    dynamic_range_db : numpy.ndarray
        ``10 * log10(max band power / min band power)`` per channel.
    worst_channel : str
        Channel with the largest dynamic range.
    worst_db : float
        The dynamic range of ``worst_channel``.
    """

    names: tuple[str, ...]
    freqs: np.ndarray
    psd: np.ndarray
    band_power: dict[str, np.ndarray]
    dynamic_range_db: np.ndarray
    worst_channel: str
    worst_db: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary with floats rounded to 6 significant digits."""
        return {
            "names": list(self.names),
            "freqs": _round(self.freqs),
            "psd": _round(self.psd),
            "band_power": {k: _round(v) for k, v in self.band_power.items()},
            "dynamic_range_db": _round(self.dynamic_range_db),
            "worst_channel": self.worst_channel,
            "worst_db": _round(self.worst_db),
        }


_MIN_NPERSEG = 64
"""Shortest Welch segment the default ``nperseg`` uses."""


def _segment_runs(segments: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` of every segment of a trial (runs of one id ``>= 0``)."""
    inside = segments >= 0
    start = inside.copy()
    start[1:] &= ~(inside[:-1] & (segments[1:] == segments[:-1]))
    stop = inside.copy()
    stop[:-1] &= ~(inside[1:] & (segments[1:] == segments[:-1]))
    return [
        (int(a), int(b) + 1)
        for a, b in zip(np.flatnonzero(start), np.flatnonzero(stop), strict=True)
    ]


def spectral_dynamic_range(
    ts: TimeSeries,
    bands: Mapping[str, tuple[float, float]],
    *,
    nperseg: int | None = None,
) -> SpectralRange:
    """Compare the Welch power of the bands per channel.

    Every trial is cut into its segments (:meth:`~dirconn.TimeSeries.effective_segments`: the
    maximal runs of valid samples, the whole trial without a mask) and
    Welch's method is applied to each run of at least ``nperseg`` samples; the spectra are
    averaged over runs and trials, weighted by run length. Shorter runs are skipped.

    Parameters
    ----------
    ts : TimeSeries
        The record.
    bands : mapping of str to (float, float)
        Named bands ``(lo, hi)`` in Hz; the power of a band is the mean PSD over ``lo <= f < hi``.
    nperseg : int, optional
        Welch segment length; default ``int(2 * sfreq)`` capped at the longest run of valid
        samples (so that short epochs are used whole), but at least 64.

    Returns
    -------
    SpectralRange
        The spectrum, band powers and per-channel dynamic range.

    Raises
    ------
    ValueError
        If no run of valid samples has ``nperseg`` samples, or a band holds no frequency bin.
    """
    data = np.asarray(ts.data, dtype=float)
    n_trials, n_channels, n_times = data.shape
    segments = ts.effective_segments()
    runs = [_segment_runs(segments[trial]) for trial in range(n_trials)]
    if nperseg is None:
        longest = max((stop - start for trial in runs for start, stop in trial), default=0)
        nperseg = max(_MIN_NPERSEG, min(int(2 * ts.sfreq), longest))
    nperseg = int(nperseg)

    total = np.zeros((n_channels, nperseg // 2 + 1))
    weight = 0
    freqs = np.fft.rfftfreq(nperseg, 1.0 / ts.sfreq)
    for trial in range(n_trials):
        for start, stop in runs[trial]:
            if stop - start < nperseg:
                continue
            _, pxx = signal.welch(data[trial, :, start:stop], fs=ts.sfreq, nperseg=nperseg, axis=-1)
            total += pxx * (stop - start)
            weight += stop - start
    if weight == 0:
        raise ValueError(
            f"No run of valid samples has nperseg={nperseg} samples "
            f"({nperseg / ts.sfreq:.2f} s); cannot estimate the spectrum."
        )
    psd = total / weight

    band_power: dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            raise ValueError(f"Band {name!r} ({lo}-{hi} Hz) contains no frequency bin.")
        band_power[name] = psd[:, sel].mean(axis=1)
    stacked = np.stack(list(band_power.values()))
    # Floor the powers so the ratio is always finite. A dead channel (no power in any band)
    # would otherwise give 0/0; it is reported at the largest range the floor can express.
    hi = np.maximum(stacked.max(axis=0), _POWER_FLOOR)
    lo = np.maximum(stacked.min(axis=0), _POWER_FLOOR)
    with np.errstate(all="ignore"):
        db = 10.0 * np.log10(hi / lo)
    dead = stacked.max(axis=0) <= _POWER_FLOOR
    db = np.where(dead, 10.0 * np.log10(1.0 / _POWER_FLOOR), db)
    worst = int(np.argmax(db))
    return SpectralRange(
        names=tuple(ts.names),
        freqs=freqs,
        psd=psd,
        band_power=band_power,
        dynamic_range_db=db,
        worst_channel=ts.names[worst],
        worst_db=float(db[worst]),
    )


def spectral_range_check(sr: SpectralRange) -> AssumptionCheck:
    """Turn a :class:`SpectralRange` into an assumption check.

    Parameters
    ----------
    sr : SpectralRange
        Result of :func:`spectral_dynamic_range`.

    Returns
    -------
    AssumptionCheck
        ``"warn"`` when the worst dynamic range exceeds :data:`SPECTRAL_RANGE_WARN_DB`, else
        ``"pass"``; the value is the worst range in dB.
    """
    if not math.isfinite(sr.worst_db):
        return AssumptionCheck(
            "spectral_dynamic_range", "warn", "band power is zero or not finite", None
        )
    status = "warn" if sr.worst_db > SPECTRAL_RANGE_WARN_DB else "pass"
    idx = sr.names.index(sr.worst_channel)
    powers = {k: float(v[idx]) for k, v in sr.band_power.items()}
    hi_band = max(powers, key=powers.__getitem__)
    lo_band = min(powers, key=powers.__getitem__)
    detail = (
        f"{sr.worst_channel}: {sr.worst_db:.1f} dB between bands {hi_band} and {lo_band} "
        f"(threshold {SPECTRAL_RANGE_WARN_DB} dB, uncalibrated)"
    )
    return AssumptionCheck("spectral_dynamic_range", status, detail, sr.worst_db)
