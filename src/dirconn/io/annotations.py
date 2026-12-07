"""Select samples of a recording by the prefixes of its annotations.

An annotation covers the samples ``floor((onset - first_time) * sfreq)`` up to, but not
including, ``ceil((onset - first_time + duration) * sfreq)``, clipped to the recording, so a
sample touched by the annotation at all is covered. Prefixes match case-sensitively. This differs
from MNE's ``reject_by_annotation``, which rounds both ends and matches ``bad`` in any case; the
public ``TimeSeries.from_mne(..., bad_annotations=...)`` keeps the MNE behaviour.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["AnnotationSelection", "annotation_intervals", "selection_mask"]


@dataclass(frozen=True)
class AnnotationSelection:
    """Which annotations decide the valid samples of a recording.

    Parameters
    ----------
    keep : tuple of str
        Prefixes of the annotations whose samples are kept; empty keeps every sample.
    bad : tuple of str
        Prefixes of the annotations whose samples are removed from what ``keep`` selects.
    """

    keep: tuple[str, ...] = ()
    bad: tuple[str, ...] = ("BAD",)


def annotation_intervals(raw: Any, prefixes: Sequence[str]) -> np.ndarray:
    """Mark the samples covered by annotations whose description starts with a prefix.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The recording with its annotations.
    prefixes : sequence of str
        Case-sensitive description prefixes; empty marks nothing.

    Returns
    -------
    numpy.ndarray
        Boolean mask of length ``raw.n_times``.
    """
    n = raw.n_times
    sf = raw.info["sfreq"]
    mask = np.zeros(n, dtype=bool)
    prefixes = tuple(prefixes)
    if not prefixes:
        return mask
    for onset, duration, description in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description, strict=True
    ):
        if not str(description).startswith(prefixes):
            continue
        start = int(np.floor((onset - raw.first_time) * sf))
        stop = int(np.ceil((onset - raw.first_time + duration) * sf))
        mask[max(start, 0) : max(min(stop, n), 0)] = True
    return mask


def selection_mask(raw: Any, selection: AnnotationSelection) -> np.ndarray | None:
    """Return the valid samples a selection leaves: the ``keep`` intervals minus the ``bad`` ones.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The recording with its annotations.
    selection : AnnotationSelection
        Prefixes to keep and to remove.

    Returns
    -------
    numpy.ndarray or None
        Boolean mask of length ``raw.n_times``, or ``None`` when every sample is valid.
    """
    if selection.keep:
        mask = annotation_intervals(raw, selection.keep)
    else:
        mask = np.ones(raw.n_times, dtype=bool)
    mask &= ~annotation_intervals(raw, selection.bad)
    return None if mask.all() else mask
