"""Measure grammar of the group level (``dirconn.workflows.measures``)."""

from __future__ import annotations

import pandas as pd
import pytest

from dirconn.io.derivatives import EDGE_COLUMNS
from dirconn.workflows.measures import (
    check_measure,
    is_antisymmetric,
    measure_values,
    parse_measure,
)

# Asymmetric 3-node edge table of band "beta": v[s, t] is the influence of s on t.
_VALUES = {
    ("a", "b"): 1.0,
    ("b", "a"): 0.25,
    ("a", "c"): 2.0,
    ("c", "a"): -0.5,
    ("b", "c"): 3.0,
    ("c", "b"): 0.0,
}


def _edges() -> pd.DataFrame:
    rows = [
        {
            "source": s,
            "target": t,
            "band": "beta",
            "value": v,
            "p": float("nan"),
            "p_adj": float("nan"),
            "significant": None,
        }
        for (s, t), v in _VALUES.items()
    ]
    return pd.DataFrame(rows, columns=list(EDGE_COLUMNS))


def test_plain_reverse_net_directions() -> None:
    edges = _edges()
    plain = measure_values(parse_measure("ssgc"), edges, "beta")
    reverse = measure_values(parse_measure("ssgc:reverse"), edges, "beta")
    net = measure_values(parse_measure("net(ssgc)"), edges, "beta")
    assert plain[("a", "b")] == 1.0
    assert reverse[("a", "b")] == 0.25
    assert net[("a", "b")] == 0.75
    assert net[("b", "a")] == -0.75
    # Every ordered pair of the band is covered.
    for series in (plain, reverse, net):
        assert set(series.index) == set(_VALUES)
        assert series.index.names == ["source", "target"]


def test_net_is_refused_for_antisymmetric_or_undirected_results() -> None:
    with pytest.raises(ValueError, match="already a net"):
        check_measure(parse_measure("net(ssgctr)"), {"Directed": True, "Antisymmetric": True})
    undirected = {"Directed": False, "Antisymmetric": False}
    with pytest.raises(ValueError, match="undirected"):
        check_measure(parse_measure("net(coh)"), undirected)
    with pytest.raises(ValueError, match="undirected"):
        check_measure(parse_measure("coh:reverse"), undirected)
    magnitude = {"Directed": True, "Antisymmetric": False, "ValueIsMagnitude": True}
    with pytest.raises(ValueError):
        check_measure(parse_measure("net(gpdc)"), magnitude)


def test_bad_measure_text() -> None:
    for text in ("net(ssgc", "ssgc:forward", "net(net(ssgc))", "ss_gc"):
        with pytest.raises(ValueError):
            parse_measure(text)


def test_time_resolved_edges_are_refused() -> None:
    edges = _edges()
    edges.insert(3, "time", 0.5)
    with pytest.raises(ValueError, match="time-resolved"):
        measure_values(parse_measure("ssgc"), edges, "beta")


def test_antisymmetry_for_matrices() -> None:
    assert is_antisymmetric(parse_measure("net(ssgc)"), {"Antisymmetric": False}) is True
    assert is_antisymmetric(parse_measure("ssgctr"), {"Antisymmetric": True}) is True
    assert is_antisymmetric(parse_measure("ssgc"), {"Antisymmetric": False}) is False


def test_labels() -> None:
    assert parse_measure("ssgc").label == "ssgc"
    assert parse_measure("ssgc:reverse").label == "ssgcReverse"
    assert parse_measure("net(ssgc)").label == "ssgcNet"
