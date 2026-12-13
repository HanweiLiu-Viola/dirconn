"""Measure grammar of the group level: which edge value of a result enters a group test.

A measure names one estimator result (its ``desc`` entity) and how to read its edge table. The
direction convention is the one of the whole library: ``values[i, j]`` is the influence
``i -> j``, and the edge-table row ``(source, target)`` is ``(i, j)``. With ``v`` the edge value
of the result, the three forms are:

=====================  ==========================  ==============================================
Form                   Value at ``(s, t)``         Allowed for
=====================  ==========================  ==============================================
``<desc>``             ``v[s, t]`` (s -> t)        every result
``<desc>:reverse``     ``v[t, s]`` (t -> s)        directed results
``net(<desc>)``        ``v[s, t] - v[t, s]``       directed results that are not antisymmetric and
                                                   not tabulated as magnitudes
=====================  ==========================  ==============================================

``<desc>`` contains only letters and digits. ``net()`` is refused for an antisymmetric result
(for example ``trgc``, ``*tr`` or ``psi``): it is already a net value, and a second difference
would count the direction twice. Both ``:reverse`` and ``net()`` are refused for an undirected
result. The checks read the result's sidecar (``Directed``, ``Antisymmetric``,
``ValueIsMagnitude``, written by `dirconn.io.derivatives.write_result`).

Each measure has a file label (`Measure.label`) that contains only letters and digits, so it can
be a BIDS ``desc`` value: ``<desc>``, ``<desc>Reverse`` or ``<desc>Net``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

__all__ = [
    "Measure",
    "check_measure",
    "is_antisymmetric",
    "measure_values",
    "parse_measure",
]

MeasureKind = Literal["plain", "reverse", "net"]

_PLAIN = re.compile(r"[A-Za-z0-9]+")
_REVERSE = re.compile(r"([A-Za-z0-9]+):reverse")
_NET = re.compile(r"net\(([A-Za-z0-9]+)\)")

_FORMS = "'<desc>', '<desc>:reverse' or 'net(<desc>)', with <desc> made of letters and digits"
_LABEL_SUFFIX: dict[str, str] = {"plain": "", "reverse": "Reverse", "net": "Net"}


@dataclass(frozen=True)
class Measure:
    """One parsed measure of the group level.

    Parameters
    ----------
    text : str
        The measure as written in the configuration, for example ``"net(ssgc)"``.
    desc : str
        The estimator description (``desc`` entity) of the result the measure reads.
    kind : {"plain", "reverse", "net"}
        ``"plain"`` reads ``v[s, t]``, ``"reverse"`` reads ``v[t, s]`` and ``"net"`` reads
        ``v[s, t] - v[t, s]``.
    """

    text: str
    desc: str
    kind: MeasureKind

    @property
    def label(self) -> str:
        """File label of the measure: ``desc``, ``desc + "Reverse"`` or ``desc + "Net"``."""
        return self.desc + _LABEL_SUFFIX[self.kind]


def parse_measure(text: str) -> Measure:
    """Parse a measure written as ``<desc>``, ``<desc>:reverse`` or ``net(<desc>)``.

    Parameters
    ----------
    text : str
        The measure text. ``<desc>`` contains only ASCII letters and digits.

    Returns
    -------
    Measure
        The parsed measure.

    Raises
    ------
    ValueError
        If ``text`` has none of the three forms.
    """
    if _PLAIN.fullmatch(text):
        return Measure(text=text, desc=text, kind="plain")
    if match := _REVERSE.fullmatch(text):
        return Measure(text=text, desc=match.group(1), kind="reverse")
    if match := _NET.fullmatch(text):
        return Measure(text=text, desc=match.group(1), kind="net")
    raise ValueError(f"Measure {text!r} is not valid; write {_FORMS}.")


def _antisymmetric(sidecar: Mapping[str, Any]) -> bool:
    return bool(sidecar.get("Antisymmetric", False))


def check_measure(m: Measure, sidecar: Mapping[str, Any]) -> None:
    """Check that a measure can be computed from a result with the given sidecar.

    Parameters
    ----------
    m : Measure
        The measure.
    sidecar : mapping
        The sidecar of the result of ``m.desc`` (its ``_conn.json``).

    Raises
    ------
    ValueError
        If ``m`` is ``:reverse`` or ``net()`` and ``Directed`` is not true; if ``m`` is ``net()``
        and the result is antisymmetric (``Antisymmetric``) or tabulated as magnitudes
        (``ValueIsMagnitude``).
    """
    if m.kind == "plain":
        return
    if sidecar.get("Directed") is not True:
        raise ValueError(
            f"Measure {m.text!r} needs a directed result, but {m.desc!r} is undirected "
            "(Directed is not true in its sidecar)."
        )
    if m.kind != "net":
        return
    if _antisymmetric(sidecar):
        raise ValueError(
            f"Measure {m.text!r} is refused: {m.desc!r} is antisymmetric "
            f"(v[t, s] = -v[s, t]), so it is already a net value; use {m.desc!r}."
        )
    if "ValueIsMagnitude" in sidecar:
        raise ValueError(
            f"Measure {m.text!r} is refused: the edge values of {m.desc!r} are magnitudes of "
            "complex values (ValueIsMagnitude in its sidecar)."
        )


def is_antisymmetric(m: Measure, sidecar: Mapping[str, Any]) -> bool:
    """Whether the measure values satisfy ``value(t, s) = -value(s, t)``.

    Parameters
    ----------
    m : Measure
        The measure.
    sidecar : mapping
        The sidecar of the result of ``m.desc``.

    Returns
    -------
    bool
        ``True`` for ``net()``; for ``<desc>`` and ``<desc>:reverse`` the sidecar's
        ``Antisymmetric`` (``False`` when absent).
    """
    if m.kind == "net":
        return True
    return _antisymmetric(sidecar)


def measure_values(m: Measure, edges: pd.DataFrame, band: str) -> pd.Series:
    """Compute the measure on every ordered pair of one band of an edge table.

    Parameters
    ----------
    m : Measure
        The measure.
    edges : pandas.DataFrame
        Edge table of the result of ``m.desc`` (`dirconn.io.derivatives.EDGE_COLUMNS`), as read
        by `dirconn.io.derivatives.read_edges`.
    band : str
        The band to read.

    Returns
    -------
    pandas.Series
        Float values indexed by a ``(source, target)`` MultiIndex, one entry per row of the band,
        in table order, named ``m.label``. ``<desc>`` gives ``v[s, t]``, ``<desc>:reverse`` gives
        ``v[t, s]`` and ``net(<desc>)`` gives ``v[s, t] - v[t, s]``. A NaN value (``n/a`` in
        the table) stays NaN.

    Raises
    ------
    ValueError
        If the table is time-resolved (has a ``time`` column), does not contain ``band``, or has
        the same ``(source, target)`` pair twice in ``band``; for ``:reverse`` and ``net()``,
        also if a row ``(s, t)`` of ``band`` has no row ``(t, s)``. A table written by
        `dirconn.io.derivatives.write_result` holds every ordered pair, so such a table is
        damaged.
    """
    if "time" in edges.columns:
        raise ValueError(
            f"Measure {m.text!r}: the edge table of {m.desc!r} is time-resolved; "
            "the group level needs one value per pair and band."
        )
    rows = edges.loc[edges["band"] == band]
    if rows.empty:
        bands = ", ".join(sorted(str(b) for b in edges["band"].unique()))
        raise ValueError(
            f"Measure {m.text!r}: band {band!r} is not in the edge table of {m.desc!r} "
            f"(bands: {bands or 'none'})."
        )
    index = pd.MultiIndex.from_arrays(
        [rows["source"].to_numpy(), rows["target"].to_numpy()], names=["source", "target"]
    )
    if not index.is_unique:
        raise ValueError(
            f"Measure {m.text!r}: the edge table of {m.desc!r} has a (source, target) pair "
            f"more than once in band {band!r}."
        )
    forward = pd.Series(rows["value"].to_numpy(dtype=float), index=index, name=m.label)
    if m.kind == "plain":
        return forward
    swapped = pd.MultiIndex.from_arrays(
        [index.get_level_values("target"), index.get_level_values("source")],
        names=["source", "target"],
    )
    missing = ~swapped.isin(index)
    if missing.any():
        s, t = index[missing][0]
        raise ValueError(
            f"Measure {m.text!r}: the edge table of {m.desc!r} has ({s}, {t}) but not "
            f"({t}, {s}) in band {band!r}; an edge table holds every ordered pair, so it is "
            "damaged."
        )
    backward = pd.Series(forward.reindex(swapped).to_numpy(), index=index, name=m.label)
    if m.kind == "reverse":
        return backward
    return forward - backward
