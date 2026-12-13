"""Group statistics of ``dirconn.workflows.group_stats``: subject values, hemisphere pooling,
families with per-family correction, and matrix panels."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

from dirconn.stats.correction import holm
from dirconn.workflows.group_config import parse_test
from dirconn.workflows.group_inputs import GroupInputError, collect_group_inputs
from dirconn.workflows.group_stats import (
    MATRIX_COLUMNS,
    STATS_COLUMNS,
    SUBJECT_COLUMNS,
    VALUE_COLUMNS,
    family_stats,
    matrix_panels,
    read_exclusions,
    region_values,
    subject_table,
    test_vector,
)
from dirconn.workflows.measures import parse_measure
from tests.workflows._group_fixture import (
    CONDITIONS,
    HEMISPHERES,
    NODES,
    REGIONS,
    SubjectSpec,
    group_config,
    make_group_output,
    result_files,
)

# Node metadata of the hand-built tables: label -> (region, hemisphere).
META: dict[str, tuple[str | None, str | None]] = {
    "M1-L": ("M1", "lh"),
    "M1-R": ("M1", "rh"),
    "STN-L": ("STN", "lh"),
    "STN-R": ("STN", "rh"),
    "M1b-L": ("M1", "lh"),
}
ALL = ("M1-L", "STN-L", "M1-R", "STN-R")
LEFT_STN = ("M1-L", "STN-L", "M1-R")
NO_STN = ("M1-L", "M1-R")

PLAIN_COLUMNS = [
    "participant_id",
    "session",
    "condition",
    "plan",
    "source",
    "target",
    "source_region",
    "target_region",
    "source_hemisphere",
    "target_hemisphere",
    "band",
    "value",
    "excluded",
]
POOLED_COLUMNS = [
    "participant_id",
    "condition",
    "hypothesis",
    "source_region",
    "target_region",
    "source",
    "target",
    "side",
    "value",
    "pairs",
    "reason",
]


def _rows(
    pid: str,
    condition: str,
    nodes: Sequence[str],
    values: Mapping[tuple[str, str], float],
    *,
    meta: Mapping[str, tuple[str | None, str | None]] = META,
    band: str = "beta",
) -> list[dict[str, object]]:
    """One subject_table row per ordered pair; pairs not in ``values`` get 100 + index."""
    rows = []
    for i, s in enumerate(nodes):
        for j, t in enumerate(nodes):
            if i == j:
                continue
            rows.append(
                {
                    "participant_id": pid,
                    "session": None,
                    "condition": condition,
                    "plan": f"{pid}_datatype-meg",
                    "source": s,
                    "target": t,
                    "source_region": meta[s][0],
                    "target_region": meta[t][0],
                    "source_hemisphere": meta[s][1],
                    "target_hemisphere": meta[t][1],
                    "band": band,
                    "value": values.get((s, t), 100.0 + len(rows)),
                    "excluded": None,
                }
            )
    return rows


def _table(*parts: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([row for part in parts for row in part], columns=PLAIN_COLUMNS)


def _family(hemispheres: str = "ipsilateral", **fields: object):
    block = {
        "name": "direction",
        "measures": ["ssgc"],
        "band": "beta",
        "sources": ["M1"],
        "targets": ["STN"],
        "hemispheres": hemispheres,
        "tests": ["zero:MedOff"],
        "correction": "fdr_bh",
        "exploratory": False,
    }
    block.update(fields)
    return group_config(family=[block]).family[0]


def _test(text: str):
    return parse_test(text, CONDITIONS)


def _one(values: pd.DataFrame, pid: str, condition: str, hypothesis: str) -> pd.Series:
    row = values.loc[
        (values["participant_id"] == pid)
        & (values["condition"] == condition)
        & (values["hypothesis"] == hypothesis)
    ]
    assert len(row) == 1
    return row.iloc[0]


def _exclude(table: pd.DataFrame, pid: str, *nodes: str) -> pd.DataFrame:
    """Mark the edges of ``pid`` that touch ``nodes`` as excluded, as `subject_table` does."""
    touches = table["source"].isin(nodes) | table["target"].isin(nodes)
    table.loc[table["participant_id"].eq(pid) & touches, "excluded"] = "excluded_node"
    return table


# Edge values: ipsilateral 1.0 (left) and 3.0 (right); contralateral 5.0 and 7.0.
EDGES = {
    ("M1-L", "STN-L"): 1.0,
    ("M1-R", "STN-R"): 3.0,
    ("M1-L", "STN-R"): 5.0,
    ("M1-R", "STN-L"): 7.0,
}


def _two_subjects() -> pd.DataFrame:
    return _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-02", "MedOff", LEFT_STN, EDGES),
    )


def test_column_constants_follow_the_plan():
    assert list(SUBJECT_COLUMNS) == PLAIN_COLUMNS
    assert list(VALUE_COLUMNS) == POOLED_COLUMNS


def test_ipsilateral_mean_over_available_hemispheres():
    values = region_values(_two_subjects(), _family("ipsilateral"))

    assert list(values.columns) == POOLED_COLUMNS
    assert len(values) == 2
    sub01 = _one(values, "sub-01", "MedOff", "M1->STN")
    assert sub01["value"] == 2.0
    assert sub01["pairs"] == "M1-L>STN-L;M1-R>STN-R"
    assert sub01["side"] == "ipsi"
    assert (sub01["source_region"], sub01["target_region"]) == ("M1", "STN")
    assert pd.isna(sub01["source"]) and pd.isna(sub01["target"])
    assert pd.isna(sub01["reason"])
    sub02 = _one(values, "sub-02", "MedOff", "M1->STN")
    assert sub02["value"] == 1.0
    assert sub02["pairs"] == "M1-L>STN-L"


def test_contralateral_pairs():
    values = region_values(_two_subjects(), _family("contralateral"))

    sub01 = _one(values, "sub-01", "MedOff", "M1->STN")
    assert sub01["value"] == 6.0
    assert sub01["pairs"] == "M1-L>STN-R;M1-R>STN-L"
    assert sub01["side"] == "contra"
    sub02 = _one(values, "sub-02", "MedOff", "M1->STN")
    assert sub02["value"] == 7.0
    assert sub02["pairs"] == "M1-R>STN-L"


def test_no_edge_on_both_sides():
    nan_edges = {pair: float("nan") for pair in EDGES}
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-03", "MedOff", NO_STN, EDGES),  # no STN node at all
        _rows("sub-04", "MedOff", ALL, nan_edges),  # the edges are n/a
    )
    values = region_values(table, _family("ipsilateral"))

    for pid in ("sub-03", "sub-04"):
        row = _one(values, pid, "MedOff", "M1->STN")
        assert np.isnan(row["value"])
        assert row["reason"] == "no_edge"
        assert pd.isna(row["pairs"])
    vector, excluded = test_vector(values, "M1->STN", _test("zero:MedOff"))
    assert list(vector.index) == ["sub-01"]
    assert excluded == {"sub-03": "no_edge", "sub-04": "no_edge"}


def test_hemisphere_mismatch_drops_the_subject_from_the_difference():
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-01", "MedOn", LEFT_STN, EDGES),
        _rows("sub-02", "MedOff", ALL, EDGES),
        _rows("sub-02", "MedOn", ALL, {("M1-L", "STN-L"): 2.0, ("M1-R", "STN-R"): 6.0}),
    )
    values = region_values(table, _family("ipsilateral"))

    vector, excluded = test_vector(values, "M1->STN", _test("zero:MedOff"))
    assert vector.to_dict() == {"sub-01": 2.0, "sub-02": 2.0}
    assert excluded == {}

    vector, excluded = test_vector(values, "M1->STN", _test("MedOn-MedOff"))
    assert vector.to_dict() == {"sub-02": 4.0 - 2.0}
    assert excluded == {"sub-01": "hemisphere_mismatch"}


def test_difference_after_the_mean():
    # With these values, mean(on) - mean(off) and mean(on - off) differ in the last bit.
    off = {("M1-L", "STN-L"): 0.1, ("M1-R", "STN-R"): 0.2}
    on = {("M1-L", "STN-L"): 0.1, ("M1-R", "STN-R"): 0.7}
    table = _table(_rows("sub-01", "MedOff", ALL, off), _rows("sub-01", "MedOn", ALL, on))
    values = region_values(table, _family("ipsilateral"))

    vector, excluded = test_vector(values, "M1->STN", _test("MedOn-MedOff"))
    after = np.mean([0.1, 0.7]) - np.mean([0.1, 0.2])
    before = np.mean([0.1 - 0.1, 0.7 - 0.2])
    assert after != before
    assert vector["sub-01"] == after
    assert excluded == {}
    assert vector.name == "M1->STN"
    assert vector.dtype == np.float64


@pytest.mark.parametrize("hemisphere", [None, "mid"])
@pytest.mark.parametrize("side", ["ipsilateral", "contralateral"])
def test_missing_or_mid_hemisphere_is_an_error(hemisphere, side):
    meta = {**META, "M1-R": ("M1", hemisphere)}
    table = _table(_rows("sub-01", "MedOff", ALL, EDGES, meta=meta))

    with pytest.raises(GroupInputError, match="M1-R"):
        region_values(table, _family(side))
    values = region_values(table, _family("none"))
    assert len(values) == 4


def test_hemisphere_check_ignores_nodes_outside_the_family():
    # A node of a region that is not a source or target may lack a hemisphere.
    meta = {**META, "SMA-M": ("SMA", "mid")}
    table = _table(_rows("sub-01", "MedOff", (*ALL, "SMA-M"), EDGES, meta=meta))
    values = region_values(table, _family("ipsilateral"))
    assert _one(values, "sub-01", "MedOff", "M1->STN")["value"] == 2.0


def test_none_keeps_every_edge():
    values = region_values(_two_subjects(), _family("none"))

    hypotheses = ["M1-L->STN-L", "M1-L->STN-R", "M1-R->STN-L", "M1-R->STN-R"]
    sub01 = values.loc[values["participant_id"] == "sub-01"]
    assert list(sub01["hypothesis"]) == hypotheses
    assert list(sub01["value"]) == [1.0, 5.0, 7.0, 3.0]
    assert list(sub01["pairs"]) == ["M1-L>STN-L", "M1-L>STN-R", "M1-R>STN-L", "M1-R>STN-R"]
    assert set(sub01["side"]) == {"none"}
    assert list(sub01["source"]) == ["M1-L", "M1-L", "M1-R", "M1-R"]
    assert list(sub01["target"]) == ["STN-L", "STN-R", "STN-L", "STN-R"]
    # sub-02 has no STN-R: the two hypotheses on STN-R have no edge.
    sub02 = values.loc[values["participant_id"] == "sub-02"].set_index("hypothesis")
    assert list(sub02.index) == hypotheses
    assert sub02.loc["M1-L->STN-L", "value"] == 1.0
    assert sub02.loc["M1-R->STN-L", "value"] == 7.0
    assert sub02.loc["M1-L->STN-R", "reason"] == "no_edge"
    assert np.isnan(sub02.loc["M1-R->STN-R", "value"])


def test_two_edges_per_hemisphere_pair_is_an_error():
    table = _table(_rows("sub-01", "MedOff", (*ALL, "M1b-L"), EDGES))
    with pytest.raises(GroupInputError, match="more than one edge"):
        region_values(table, _family("ipsilateral"))


def test_region_values_skip_excluded_rows_and_other_bands():
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-01", "MedOff", ALL, {pair: -50.0 for pair in EDGES}, band="alpha"),
    )
    table.loc[table["source"].eq("M1-R") | table["target"].eq("M1-R"), "excluded"] = "excluded_node"
    values = region_values(table, _family("ipsilateral"))

    row = _one(values, "sub-01", "MedOff", "M1->STN")
    assert row["value"] == 1.0
    assert row["pairs"] == "M1-L>STN-L"


def test_ipsilateral_excluded_nodes_give_excluded_node():
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-01", "MedOn", ALL, EDGES),
        _rows("sub-02", "MedOff", ALL, EDGES),
        _rows("sub-02", "MedOn", ALL, EDGES),
        _rows("sub-03", "MedOff", NO_STN, EDGES),
        _rows("sub-03", "MedOn", NO_STN, EDGES),
    )
    _exclude(table, "sub-01", "M1-L", "M1-R")  # both sides excluded
    _exclude(table, "sub-02", "STN-R")  # one side excluded, the other available
    values = region_values(table, _family("ipsilateral"))

    sub01 = _one(values, "sub-01", "MedOff", "M1->STN")
    assert np.isnan(sub01["value"]) and pd.isna(sub01["pairs"])
    assert sub01["reason"] == "excluded_node"
    sub02 = _one(values, "sub-02", "MedOff", "M1->STN")
    assert (sub02["value"], sub02["pairs"]) == (1.0, "M1-L>STN-L")
    assert pd.isna(sub02["reason"])
    assert _one(values, "sub-03", "MedOff", "M1->STN")["reason"] == "no_edge"

    for test in ("zero:MedOff", "MedOn-MedOff"):
        vector, excluded = test_vector(values, "M1->STN", _test(test))
        assert list(vector.index) == ["sub-02"]
        assert excluded == {"sub-01": "excluded_node", "sub-03": "no_edge"}


def test_contralateral_excluded_nodes_give_excluded_node():
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-02", "MedOff", LEFT_STN, EDGES),
    )
    _exclude(table, "sub-01", "STN-L")  # M1-L>STN-R stays available
    _exclude(table, "sub-02", "STN-L")  # its only contralateral edge was M1-R>STN-L
    values = region_values(table, _family("contralateral"))

    sub01 = _one(values, "sub-01", "MedOff", "M1->STN")
    assert (sub01["value"], sub01["pairs"]) == (5.0, "M1-L>STN-R")
    assert _one(values, "sub-02", "MedOff", "M1->STN")["reason"] == "excluded_node"
    vector, excluded = test_vector(values, "M1->STN", _test("zero:MedOff"))
    assert vector.to_dict() == {"sub-01": 5.0}
    assert excluded == {"sub-02": "excluded_node"}


def test_none_excluded_node_gives_excluded_node():
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-01", "MedOn", ALL, EDGES),
        _rows("sub-02", "MedOff", LEFT_STN, EDGES),
        _rows("sub-02", "MedOn", LEFT_STN, EDGES),
    )
    _exclude(table, "sub-01", "M1-R")
    values = region_values(table, _family("none"))

    sub01 = values.loc[values["participant_id"].eq("sub-01") & values["condition"].eq("MedOff")]
    # M1-R->STN-R exists only in sub-01, where it is excluded: still a hypothesis.
    assert list(sub01["hypothesis"]) == ["M1-L->STN-L", "M1-L->STN-R", "M1-R->STN-L", "M1-R->STN-R"]
    assert list(sub01["reason"].fillna("missing")) == [
        "missing",
        "missing",
        "excluded_node",
        "excluded_node",
    ]
    assert _one(values, "sub-02", "MedOff", "M1-L->STN-R")["reason"] == "no_edge"
    assert _one(values, "sub-02", "MedOff", "M1-R->STN-R")["reason"] == "no_edge"

    vector, excluded = test_vector(values, "M1-R->STN-L", _test("MedOn-MedOff"))
    assert vector.to_dict() == {"sub-02": 0.0}
    assert excluded == {"sub-01": "excluded_node"}
    vector, excluded = test_vector(values, "M1-L->STN-R", _test("zero:MedOn"))
    assert vector.to_dict() == {"sub-01": 5.0}
    assert excluded == {"sub-02": "no_edge"}


def test_none_order_is_first_appearance_not_alphabetical():
    # Ruling 13 (m2): with a non-alphabetical NodeLabels order, the hypotheses keep it.
    nodes = ("M1-R", "STN-R", "M1-L", "STN-L")
    table = _table(_rows("sub-01", "MedOff", nodes, EDGES))
    values = region_values(table, _family("none"))
    assert list(values["hypothesis"]) == [
        "M1-R->STN-R",
        "M1-R->STN-L",
        "M1-L->STN-R",
        "M1-L->STN-L",
    ]


def test_none_region_conflict_is_an_error():
    other = {**META, "STN-L": ("GPi", "lh")}
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-02", "MedOff", ALL, EDGES, meta=other),
    )
    with pytest.raises(GroupInputError, match="M1-L->STN-L"):
        region_values(table, _family("none", targets=["STN", "GPi"]))


def test_participant_without_a_needed_condition_is_in_neither_output():
    # Ruling 13 (m3): Task 7 adds the reason (missing_result, stale_result, design_skipped).
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows("sub-01", "MedOn", ALL, EDGES),
        _rows("sub-02", "MedOff", ALL, EDGES),
    )
    values = region_values(table, _family("ipsilateral"))

    vector, excluded = test_vector(values, "M1->STN", _test("MedOn-MedOff"))
    assert vector.to_dict() == {"sub-01": 0.0}
    assert excluded == {}
    vector, excluded = test_vector(values, "M1->STN", _test("zero:MedOn"))
    assert list(vector.index) == ["sub-01"]
    assert excluded == {}
    vector, excluded = test_vector(values, "M1->STN", _test("zero:MedOff"))
    assert list(vector.index) == ["sub-01", "sub-02"]


def test_mismatch_with_pair_sets_of_the_same_size():
    # Ruling 13 (m12): left only in MedOff, right only in MedOn.
    table = _table(
        _rows("sub-01", "MedOff", ALL, {("M1-L", "STN-L"): 1.0}),
        _rows("sub-01", "MedOn", ALL, {("M1-R", "STN-R"): 3.0}),
    )
    table.loc[table["value"] >= 100.0, "value"] = float("nan")
    values = region_values(table, _family("ipsilateral"))
    assert _one(values, "sub-01", "MedOff", "M1->STN")["pairs"] == "M1-L>STN-L"
    assert _one(values, "sub-01", "MedOn", "M1->STN")["pairs"] == "M1-R>STN-R"

    vector, excluded = test_vector(values, "M1->STN", _test("MedOn-MedOff"))
    assert vector.empty
    assert excluded == {"sub-01": "hemisphere_mismatch"}


def test_region_values_refuse_a_band_that_is_not_in_the_table():
    with pytest.raises(GroupInputError, match="gamma"):
        region_values(_two_subjects(), _family("ipsilateral", band="gamma"))


def test_regions_follow_the_configuration_order():
    # PFC is in sub-02's result only: the hypothesis stays, and sub-01 gets no_edge for it.
    meta = {**META, "SMA-L": ("SMA", "lh"), "PFC-L": ("PFC", "lh")}
    table = _table(
        _rows("sub-01", "MedOff", ("SMA-L", *ALL), EDGES, meta=meta),
        _rows("sub-02", "MedOff", ("SMA-L", "PFC-L", *ALL), EDGES, meta=meta),
    )
    values = region_values(table, _family("ipsilateral", sources=["M1", "SMA", "PFC"]))

    sub01 = values.loc[values["participant_id"].eq("sub-01")]
    assert list(sub01["hypothesis"]) == ["M1->STN", "SMA->STN", "PFC->STN"]
    assert list(sub01["reason"].isna()) == [True, True, False]
    assert sub01.loc[sub01["hypothesis"].eq("PFC->STN"), "reason"].item() == "no_edge"
    sub02 = values.loc[values["participant_id"].eq("sub-02")]
    assert list(sub02["reason"].isna()) == [True, True, True]


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"sources": ["M1x"]}, r"sources region\(s\) \['M1x'\]"),
        ({"sources": ["M1", "SMAx"]}, r"sources region\(s\) \['SMAx'\]"),
        ({"targets": ["STNx"]}, r"targets region\(s\) \['STNx'\]"),
    ],
)
def test_a_region_that_no_subject_has_is_refused(fields, match):
    # Ruling 32: it would otherwise give one hypothesis with n = 0 and exit code 0.
    table = _two_subjects()
    with pytest.raises(GroupInputError, match=match) as caught:
        region_values(table, _family("ipsilateral", **fields))
    message = str(caught.value)
    assert "its regions: M1, STN" in message
    assert "NodeRegions" in message


def test_a_region_of_another_band_is_refused():
    # The regions are checked in the family's band, not in the whole table.
    table = _table(
        _rows("sub-01", "MedOff", ALL, EDGES),
        _rows(
            "sub-01",
            "MedOff",
            ("M1-L", "SMA-L"),
            {},
            meta={**META, "SMA-L": ("SMA", "lh")},
            band="alpha",
        ),
    )
    with pytest.raises(GroupInputError, match=r"sources region\(s\) \['SMA'\]"):
        region_values(table, _family("ipsilateral", sources=["SMA"]))


def test_test_vector_needs_a_known_hypothesis():
    values = region_values(_two_subjects(), _family("ipsilateral"))
    with pytest.raises(ValueError, match="SMA->STN"):
        test_vector(values, "SMA->STN", _test("zero:MedOff"))


def test_test_vector_is_not_collected_by_pytest():
    assert test_vector.__test__ is False


# --- With a participant output on disk (tests/workflows/_group_fixture.py) ---


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _inputs(tmp_path: Path, descs: Sequence[str] = ("ssgc",)):
    root = make_group_output(tmp_path, subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    return collect_group_inputs(root, group_config(), descs)


def test_read_exclusions(tmp_path):
    inputs = _inputs(tmp_path / "out")
    path = _write(
        tmp_path / "exclusions.tsv",
        "participant_id\tnode\treason\nsub-01\tM1-R\tlow coverage\nsub-02\tSTN-L\tNA\n",
    )
    table = read_exclusions(path, inputs)
    assert list(table.columns) == ["participant_id", "node", "reason"]
    assert table.to_dict("records") == [
        {"participant_id": "sub-01", "node": "M1-R", "reason": "low coverage"},
        {"participant_id": "sub-02", "node": "STN-L", "reason": "NA"},
    ]

    empty = read_exclusions(None, inputs)
    assert list(empty.columns) == ["participant_id", "node", "reason"]
    assert empty.empty


def test_exclusions_unknown_node_is_an_error(tmp_path):
    inputs = _inputs(tmp_path / "out")
    path = _write(
        tmp_path / "exclusions.tsv", "participant_id\tnode\treason\nsub-01\tSMA-L\ttypo\n"
    )
    with pytest.raises(GroupInputError, match="SMA-L"):
        read_exclusions(path, inputs)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("participant_id\tnode\n01\tM1-R\n", "reason"),
        ("participant_id\tnode\treason\n01\tM1-R\tx\n", "sub-"),
        ("participant_id\tnode\treason\nsub-1\tM1-R\tx\n", "sub-1"),
    ],
)
def test_exclusions_table_errors(tmp_path, text, match):
    inputs = _inputs(tmp_path / "out")
    path = _write(tmp_path / "exclusions.tsv", text)
    with pytest.raises(GroupInputError, match=match):
        read_exclusions(path, inputs)


def test_exclusions_of_a_filtered_participant_are_dropped(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    inputs = collect_group_inputs(root, group_config(), ["ssgc"], participant_labels=["01"])
    path = _write(tmp_path / "exclusions.tsv", "participant_id\tnode\treason\nsub-02\tSMA-L\tx\n")
    assert read_exclusions(path, inputs).empty


def test_exclusions_missing_or_empty_file_is_an_error(tmp_path):
    inputs = _inputs(tmp_path / "out")
    with pytest.raises(GroupInputError, match="cannot read"):
        read_exclusions(tmp_path / "absent.tsv", inputs)
    with pytest.raises(GroupInputError, match="empty"):
        read_exclusions(_write(tmp_path / "empty.tsv", ""), inputs)


def test_exclusions_of_a_participant_without_results_are_kept(tmp_path):
    # D5: a skipped subject has no NodeLabels to check against; its rows stay.
    subjects = {"01": SubjectSpec(), "02": SubjectSpec(skipped="too little valid data")}
    root = make_group_output(tmp_path / "out", subjects=subjects)
    inputs = collect_group_inputs(root, group_config(), ["ssgc"])
    assert inputs.subjects[1].skipped is not None
    path = _write(tmp_path / "exclusions.tsv", "participant_id\tnode\treason\nsub-02\tSMA-L\tx\n")
    assert read_exclusions(path, inputs).to_dict("records") == [
        {"participant_id": "sub-02", "node": "SMA-L", "reason": "x"}
    ]


def test_subject_table_session_has_the_ses_prefix(tmp_path):
    # D2: session is written as ses-<label>, like participant_id's sub-<label>.
    subjects = {"01": SubjectSpec(sessions=("1",)), "02": SubjectSpec()}
    root = make_group_output(tmp_path / "out", subjects=subjects)
    inputs = collect_group_inputs(root, group_config(), ["ssgc"])
    table = subject_table(inputs, parse_measure("ssgc"), read_exclusions(None, inputs))

    sub01 = table.loc[table["participant_id"].eq("sub-01")]
    assert set(sub01["session"]) == {"ses-1"}
    assert set(sub01["plan"]) == {"sub-01_ses-1_datatype-meg"}
    assert table.loc[table["participant_id"].eq("sub-02"), "session"].isna().all()


def _value(pid: str, condition: str, s: str, t: str) -> float:
    """`default_values` of the fixture: b[i, j] = 1 + i + 0.1 j + 0.5 k."""
    i, j, k = NODES.index(s), NODES.index(t), CONDITIONS.index(condition)
    return 1.0 + i + 0.1 * j + 0.5 * k


def test_subject_table_columns_and_excluded_rows(tmp_path):
    inputs = _inputs(tmp_path / "out")
    path = _write(tmp_path / "exclusions.tsv", "participant_id\tnode\treason\nsub-01\tM1-R\tlow\n")
    exclusions = read_exclusions(path, inputs)
    table = subject_table(inputs, parse_measure("ssgc"), exclusions)

    assert list(table.columns) == PLAIN_COLUMNS
    n = len(NODES)
    assert len(table) == 2 * len(CONDITIONS) * 1 * n * (n - 1)
    assert list(table["participant_id"].unique()) == ["sub-01", "sub-02"]
    assert list(table["condition"].unique()) == list(CONDITIONS)
    assert set(table["band"]) == {"beta"}
    assert table["session"].isna().all()
    assert set(table["plan"]) == {"sub-01_datatype-meg", "sub-02_datatype-meg"}

    touches = table["source"].eq("M1-R") | table["target"].eq("M1-R")
    sub01 = table["participant_id"].eq("sub-01")
    assert (table.loc[sub01 & touches, "excluded"] == "excluded_node").all()
    assert table.loc[~(sub01 & touches), "excluded"].isna().all()
    assert (sub01 & touches).sum() == len(CONDITIONS) * 2 * (n - 1)

    region = dict(zip(NODES, REGIONS, strict=True))
    hemisphere = dict(zip(NODES, HEMISPHERES, strict=True))
    for row in table.itertuples():
        assert row.value == _value(row.participant_id, row.condition, row.source, row.target)
        assert row.source_region == region[row.source]
        assert row.target_region == region[row.target]
        assert row.source_hemisphere == hemisphere[row.source]
        assert row.target_hemisphere == hemisphere[row.target]


def test_subject_table_reads_reverse_and_net(tmp_path):
    inputs = _inputs(tmp_path / "out")
    empty = read_exclusions(None, inputs)
    reverse = subject_table(inputs, parse_measure("ssgc:reverse"), empty)
    net = subject_table(inputs, parse_measure("net(ssgc)"), empty)

    for row in reverse.itertuples():
        assert row.value == _value(row.participant_id, row.condition, row.target, row.source)
    for row in net.itertuples():
        forward = _value(row.participant_id, row.condition, row.source, row.target)
        backward = _value(row.participant_id, row.condition, row.target, row.source)
        assert row.value == forward - backward


def test_subject_table_refuses_net_of_an_antisymmetric_result(tmp_path):
    inputs = _inputs(tmp_path / "out", ("ssgctr",))
    with pytest.raises(GroupInputError, match="antisymmetric"):
        subject_table(inputs, parse_measure("net(ssgctr)"), read_exclusions(None, inputs))


def test_subject_table_leaves_out_problem_conditions(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    sidecar = result_files(root, "02", "MedOn", "ssgc").json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    inputs = collect_group_inputs(root, group_config(), ["ssgc"])
    assert inputs.subjects[1].problems == {("MedOn", "ssgc"): "stale_result"}

    table = subject_table(inputs, parse_measure("ssgc"), read_exclusions(None, inputs))
    keys = set(zip(table["participant_id"], table["condition"], strict=True))
    assert keys == {("sub-01", "MedOff"), ("sub-01", "MedOn"), ("sub-02", "MedOff")}


def test_subject_table_to_test_vector(tmp_path):
    inputs = _inputs(tmp_path / "out")
    table = subject_table(inputs, parse_measure("ssgc"), read_exclusions(None, inputs))
    values = region_values(table, _family("ipsilateral"))
    vector, excluded = test_vector(values, "M1->STN", _test("MedOn-MedOff"))

    off = np.mean([_value("", "MedOff", "M1-L", "STN-L"), _value("", "MedOff", "M1-R", "STN-R")])
    on = np.mean([_value("", "MedOn", "M1-L", "STN-L"), _value("", "MedOn", "M1-R", "STN-R")])
    assert vector.to_dict() == {"sub-01": on - off, "sub-02": on - off}
    assert excluded == {}


# --- Hand references (the reproduction baseline) ---
#
# Copied from dirconn-dev, branch analysis/meg-stn-rest-beta, analysis/ds004998_rest_beta/:
# - 03_group_stats.py: `bh` verbatim; `test` verbatim, renamed `_hand_test` so that pytest does
#   not collect it.
# - 06_matrix_stats.py: `place` and `cell_stats` verbatim. Their module constants `ORDER` and
#   `LOW_COVERAGE` are the test-local constants below (the 8 nodes of the matrix fixture and its
#   one exclusion); `gs.test` and `gs.bh` (03 imported as `gs`) are `_hand_test` and `bh`.

ORDER = ["M1-L", "SMA-L", "PFC-L", "M1-R", "SMA-R", "PFC-R", "STN-L", "STN-R"]
LOW_COVERAGE = {("sub-03", "SMA-L")}


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = len(q)
    if n == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1)
    out[ok] = res
    return out


def _hand_test(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return dict(n=n, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan, p=np.nan, rbc=np.nan)
    w = wilcoxon(x, alternative="two-sided")
    r = pd.Series(np.abs(x)).rank().to_numpy()
    rbc = (r[x > 0].sum() - r[x < 0].sum()) / r.sum()  # matched-pairs rank-biserial
    return dict(n=n, median=np.median(x), q1=np.percentile(x, 25), q3=np.percentile(x, 75),
                mean=x.mean(), p=w.pvalue, rbc=rbc)  # fmt: skip


def place(mat, names, sub):
    out = np.full((len(ORDER), len(ORDER)), np.nan)
    idx = [ORDER.index(n) for n in names]
    out[np.ix_(idx, idx)] = mat
    for s, node in LOW_COVERAGE:
        if s == sub:
            k = ORDER.index(node)
            out[k, :] = np.nan
            out[:, k] = np.nan
    np.fill_diagonal(out, np.nan)
    return out


def cell_stats(stack):
    n = len(ORDER)
    med = np.full((n, n), np.nan)
    p = np.full((n, n), np.nan)
    r = np.full((n, n), np.nan)
    cnt = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            t = _hand_test(stack[:, i, j])
            med[i, j], p[i, j], r[i, j], cnt[i, j] = t["median"], t["p"], t["rbc"], t["n"]
            med[j, i], p[j, i], r[j, i], cnt[j, i] = -t["median"], t["p"], -t["rbc"], t["n"]
    iu = np.triu_indices(n, 1)
    q = np.full((n, n), np.nan)
    q[iu] = bh(p[iu])
    q.T[iu] = q[iu]
    return med, p, q, r, cnt


# --- Families (family_stats) ---

STATS_PLAN = [
    "family_id",
    "family",
    "index",
    "family_size",
    "side",
    "measure",
    "test",
    "hypothesis",
    "source_region",
    "target_region",
    "source",
    "target",
    "n",
    "n_zero",
    "n_ties",
    "method",
    "median",
    "q1",
    "q3",
    "mean",
    "p",
    "p_adj",
    "rbc",
    "correction",
    "exploratory",
]
MATRIX_PLAN = [
    "i",
    "j",
    "source",
    "target",
    "n",
    "n_zero",
    "n_ties",
    "method",
    "median",
    "q1",
    "q3",
    "mean",
    "p",
    "p_adj",
    "rbc",
]

# Six subjects: M1 all positive, SMA of mixed sign; no zeros and no ties (exact p-values).
M1_OFF = [0.5, 1.2, 0.8, 2.1, 1.7, 0.3]
SMA_OFF = [0.4, -0.9, 1.1, -0.2, 0.6, 1.5]
NAN = float("nan")


def _pooled(
    values: Mapping[str, Mapping[str, Sequence[float]]], *, side: str = "ipsi"
) -> pd.DataFrame:
    """A `region_values` table: ``values[condition][hypothesis]`` holds one value per subject.

    Subjects are ``sub-01``, ``sub-02``, ...; a NaN value is a ``no_edge`` row. Hypotheses are
    ``"M1->STN"`` (ipsi/contra) or ``"M1-L->STN-L"`` (none); rows are sorted by participant,
    condition, then hypothesis in the given order, as `region_values` sorts them.
    """
    n_subjects = len(next(iter(next(iter(values.values())).values())))
    rows = []
    for k in range(n_subjects):
        for condition in CONDITIONS:
            if condition not in values:
                continue
            for hypothesis, column in values[condition].items():
                source, target = hypothesis.split("->")
                value = float(column[k])
                ok = bool(np.isfinite(value))
                pair = f"{source}>{target}" if side == "none" else f"{source}-L>{target}-L"
                rows.append(
                    {
                        "participant_id": f"sub-{k + 1:02d}",
                        "condition": condition,
                        "hypothesis": hypothesis,
                        "source_region": source.split("-")[0],
                        "target_region": target.split("-")[0],
                        "source": source if side == "none" else None,
                        "target": target if side == "none" else None,
                        "side": side,
                        "value": value if ok else NAN,
                        "pairs": pair if ok else None,
                        "reason": None if ok else "no_edge",
                    }
                )
    return pd.DataFrame(rows, columns=POOLED_COLUMNS)


def _regions_family(**fields: object):
    block: dict[str, object] = {"sources": ["M1", "SMA"], "tests": ["zero:MedOff"]}
    block.update(fields)
    return _family(**block)


def test_stats_and_matrix_columns_follow_the_plan():
    assert list(STATS_COLUMNS) == STATS_PLAN
    assert list(MATRIX_COLUMNS) == MATRIX_PLAN
    assert family_stats.__name__ == "family_stats"


def test_family_order_size_and_correction():
    values = _pooled({"MedOff": {"M1->STN": M1_OFF, "SMA->STN": SMA_OFF}})
    stats, prov = family_stats({"ssgc": values}, _regions_family())

    assert list(stats.columns) == STATS_PLAN
    assert list(stats["hypothesis"]) == ["M1->STN", "SMA->STN"]
    assert list(stats["source_region"]) == ["M1", "SMA"]
    assert set(stats["target_region"]) == {"STN"}
    assert stats["source"].isna().all() and stats["target"].isna().all()
    assert set(stats["family_id"]) == {"direction/ipsi/ssgc/zero:MedOff"}
    assert list(stats["family"]) == ["direction", "direction"]
    assert list(stats["index"]) == [1, 2]
    assert list(stats["family_size"]) == [2, 2]
    assert set(stats["side"]) == {"ipsi"}
    assert set(stats["measure"]) == {"ssgc"}
    assert set(stats["test"]) == {"zero:MedOff"}
    assert set(stats["correction"]) == {"fdr_bh"}
    assert list(stats["exploratory"]) == [False, False]
    assert list(stats["method"]) == ["exact", "exact"]
    assert list(stats["n"]) == [6, 6]
    assert list(stats["n_zero"]) == [0, 0]
    assert list(stats["n_ties"]) == [0, 0]

    # The statistics are the hand test's, bit for bit (the hand test leaves method to scipy).
    for row, x in zip(stats.itertuples(), (M1_OFF, SMA_OFF), strict=True):
        hand = _hand_test(x)
        for key in ("n", "median", "q1", "q3", "mean", "p", "rbc"):
            assert getattr(row, key) == hand[key], key
    p = stats["p"].to_numpy()
    assert np.array_equal(stats["p_adj"].to_numpy(), bh(p))
    assert not np.array_equal(stats["p_adj"].to_numpy(), p)

    # Two equal p-values: Holm doubles both, BH keeps them, so the two corrections differ.
    positive = _pooled({"MedOff": {"M1->STN": M1_OFF, "SMA->STN": [abs(v) for v in SMA_OFF]}})
    holm_stats, _ = family_stats({"ssgc": positive}, _regions_family(correction="holm"))
    p_pos = holm_stats["p"].to_numpy()
    assert np.array_equal(holm_stats["p_adj"].to_numpy(), holm(p_pos))
    assert not np.array_equal(holm(p_pos), bh(p_pos))
    assert set(holm_stats["correction"]) == {"holm"}

    assert prov == [
        {
            "FamilyId": "direction/ipsi/ssgc/zero:MedOff",
            "Hypothesis": hypothesis,
            "Included": [f"sub-{k:02d}" for k in range(1, 7)],
            "Excluded": {},
        }
        for hypothesis in ("M1->STN", "SMA->STN")
    ]


def test_n_below_five_is_outside_the_family():
    sma = [0.4, NAN, 1.1, NAN, 0.6, 1.5]
    values = _pooled({"MedOff": {"M1->STN": M1_OFF, "SMA->STN": sma}})
    stats, prov = family_stats({"ssgc": values}, _regions_family())

    m1, smarow = stats.iloc[0], stats.iloc[1]
    assert smarow["n"] == 4
    assert np.isnan(smarow["p"]) and np.isnan(smarow["p_adj"]) and np.isnan(smarow["rbc"])
    assert np.isnan(smarow["median"])
    assert pd.isna(smarow["n_zero"]) and pd.isna(smarow["n_ties"]) and pd.isna(smarow["method"])
    assert list(stats["family_size"]) == [1, 1]
    assert list(stats["index"]) == [1, 2]
    assert m1["p_adj"] == m1["p"]
    assert prov[1]["Included"] == ["sub-01", "sub-03", "sub-05", "sub-06"]
    assert prov[1]["Excluded"] == {"sub-02": "no_edge", "sub-04": "no_edge"}


def test_all_zero_row_is_outside_the_family():
    # Review Focus 2: n >= 5 but every difference is 0.
    on_m1 = [v + 0.1 * (k + 1) for k, v in enumerate(M1_OFF)]
    values = _pooled(
        {
            "MedOff": {"M1->STN": M1_OFF, "SMA->STN": SMA_OFF},
            "MedOn": {"M1->STN": on_m1, "SMA->STN": SMA_OFF},
        }
    )
    stats, _ = family_stats({"ssgc": values}, _regions_family(tests=["MedOn-MedOff"]))

    m1, sma = stats.iloc[0], stats.iloc[1]
    assert sma["n"] == 6
    assert sma["n_zero"] == 6
    assert sma["n_ties"] == 0
    assert pd.isna(sma["method"])
    assert np.isnan(sma["p"]) and np.isnan(sma["p_adj"]) and np.isnan(sma["rbc"])
    assert sma["median"] == 0.0 and sma["mean"] == 0.0
    assert list(stats["family_size"]) == [1, 1]
    assert m1["p_adj"] == m1["p"]
    assert set(stats["family_id"]) == {"direction/ipsi/ssgc/MedOn-MedOff"}


def test_one_block_gives_measures_times_tests_families():
    measures = ["ssgc", "ssgc:reverse", "net(ssgc)"]
    by_measure = {
        text: _pooled(
            {
                "MedOff": {
                    "M1->STN": [v * (k + 1) for v in M1_OFF],
                    "SMA->STN": [v + 0.3 * k for v in SMA_OFF],
                }
            }
        )
        for k, text in enumerate(measures)
    }
    stats, prov = family_stats(by_measure, _regions_family(measures=measures))

    ids = [f"direction/ipsi/{text}/zero:MedOff" for text in measures]
    assert list(dict.fromkeys(stats["family_id"])) == ids
    assert list(stats["measure"]) == [text for text in measures for _ in range(2)]
    assert list(stats["index"]) == [1, 2] * 3
    for family_id in ids:
        rows = stats.loc[stats["family_id"] == family_id]
        assert list(rows["family_size"]) == [2, 2]
        assert np.array_equal(rows["p_adj"].to_numpy(), bh(rows["p"].to_numpy()))
    assert [entry["FamilyId"] for entry in prov] == [i for i in ids for _ in range(2)]


def test_measures_then_tests_then_hypotheses():
    on_m1 = [v + 0.1 * (k + 1) for k, v in enumerate(M1_OFF)]
    on_sma = [v - 0.2 * (k + 1) for k, v in enumerate(SMA_OFF)]
    values = _pooled(
        {
            "MedOff": {"M1->STN": M1_OFF, "SMA->STN": SMA_OFF},
            "MedOn": {"M1->STN": on_m1, "SMA->STN": on_sma},
        }
    )
    tests = ["zero:MedOn", "MedOn-MedOff"]
    family = _regions_family(measures=["ssgc", "ssgctr"], tests=tests, exploratory=True)
    stats, _ = family_stats({"ssgctr": values, "ssgc": values}, family)

    assert list(stats["family_id"]) == [
        f"direction/ipsi/{m}/{t}" for m in ("ssgc", "ssgctr") for t in tests for _ in range(2)
    ]
    assert list(stats["hypothesis"]) == ["M1->STN", "SMA->STN"] * 4
    assert stats["exploratory"].all()
    diff = stats.loc[stats["test"] == "MedOn-MedOff"].iloc[0]
    x = np.array(on_m1) - np.array(M1_OFF)
    assert diff["p"] == _hand_test(x)["p"]


def test_none_family_keeps_the_values_order():
    # Within one region pair, none-mode hypotheses keep the order of region_values (the first
    # subject's NodeLabels), not the alphabetical order.
    values = _pooled({"MedOff": {"M1-R->STN-R": M1_OFF, "M1-L->STN-L": SMA_OFF}}, side="none")
    stats, prov = family_stats({"ssgc": values}, _family("none"))

    assert list(stats["hypothesis"]) == ["M1-R->STN-R", "M1-L->STN-L"]
    assert list(stats["source"]) == ["M1-R", "M1-L"]
    assert list(stats["target"]) == ["STN-R", "STN-L"]
    assert set(stats["side"]) == {"none"}
    assert set(stats["family_id"]) == {"direction/none/ssgc/zero:MedOff"}
    assert [entry["Hypothesis"] for entry in prov] == ["M1-R->STN-R", "M1-L->STN-L"]


def test_sources_are_the_outer_loop_with_several_targets():
    # The values list the targets outer; the rows still follow sources x targets with sources
    # outer (spec B3.5), because the ipsi/contra order comes from the configuration.
    shifted = [v + 0.05 for v in M1_OFF]
    values = _pooled(
        {
            "MedOff": {
                "M1->STN": M1_OFF,
                "SMA->STN": SMA_OFF,
                "M1->PFC": shifted,
                "SMA->PFC": [-v for v in SMA_OFF],
            }
        }
    )
    stats, prov = family_stats({"ssgc": values}, _regions_family(targets=["STN", "PFC"]))

    order = ["M1->STN", "M1->PFC", "SMA->STN", "SMA->PFC"]
    assert list(stats["hypothesis"]) == order
    assert list(stats["source_region"]) == ["M1", "M1", "SMA", "SMA"]
    assert list(stats["target_region"]) == ["STN", "PFC", "STN", "PFC"]
    assert list(stats["index"]) == [1, 2, 3, 4]
    assert [entry["Hypothesis"] for entry in prov] == order
    assert list(stats["median"]) == [
        _hand_test(x)["median"] for x in (M1_OFF, shifted, SMA_OFF, [-v for v in SMA_OFF])
    ]


def test_family_stats_needs_every_measure():
    values = _pooled({"MedOff": {"M1->STN": M1_OFF, "SMA->STN": SMA_OFF}})
    with pytest.raises(ValueError, match="ssgctr"):
        family_stats({"ssgc": values}, _regions_family(measures=["ssgc", "ssgctr"]))


# --- Matrix panels (matrix_panels) ---


def _lr(node: str) -> str:
    return {"L": "lh", "R": "rh"}[node.rsplit("-", 1)[1]]


def _matrix_spec(rng: np.random.Generator, nodes: Sequence[str]) -> SubjectSpec:
    """Random antisymmetric ``ssgctr`` band values of both conditions.

    The edge M1-L -> STN-R has an effect (+4 in MedOff, +8 in MedOn), so every panel has small
    p-values: a correction check can then tell a family of 28 cells from one of 56.
    """
    values = {}
    for condition, effect in zip(CONDITIONS, (4.0, 8.0), strict=True):
        r = rng.normal(size=(len(nodes), len(nodes)))
        r[nodes.index("M1-L"), nodes.index("STN-R")] += effect
        values[(condition, "ssgctr")] = {"beta": r - r.T}
    return SubjectSpec(
        values=values,
        nodes=tuple(nodes),
        regions=tuple(node.split("-")[0] for node in nodes),
        hemispheres=tuple(_lr(node) for node in nodes),
    )


def _matrix(**fields: object):
    block: dict[str, object] = {
        "name": "trgcMatrix",
        "measure": "ssgctr",
        "band": "beta",
        "nodes": ORDER,
        "tests": ["zero:MedOff", "zero:MedOn", "MedOn-MedOff"],
        "correction": "fdr_bh",
        "exploratory": True,
    }
    block.update(fields)
    return group_config(family=[], matrix=[block]).matrix[0]


@pytest.fixture(scope="module")
def matrix_inputs(tmp_path_factory):
    """Ten subjects with the 8 nodes of ORDER; sub-05 has no STN-L; sub-03 excludes SMA-L."""
    rng = np.random.default_rng(20261211)
    specs = {}
    for k in range(1, 11):
        nodes = [node for node in ORDER if not (k == 5 and node == "STN-L")]
        specs[f"{k:02d}"] = _matrix_spec(rng, nodes)
    tmp = tmp_path_factory.mktemp("matrix")
    root = make_group_output(tmp / "out", subjects=specs)
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    path = _write(tmp / "exclusions.tsv", "participant_id\tnode\treason\nsub-03\tSMA-L\tlow\n")
    exclusions = read_exclusions(path, inputs)
    return specs, inputs, exclusions


@pytest.fixture(scope="module")
def matrix_output(matrix_inputs):
    """The ``fdr_bh`` panels of `matrix_inputs`."""
    specs, inputs, exclusions = matrix_inputs
    panels, prov, nodes = matrix_panels(inputs, _matrix(), exclusions)
    return specs, panels, prov, nodes


def _grid(panel: pd.DataFrame, column: str) -> np.ndarray:
    n = int(np.sqrt(len(panel)))
    return panel[column].to_numpy(dtype=float).reshape(n, n)


def _hand_stacks(specs: Mapping[str, SubjectSpec]) -> dict[str, np.ndarray]:
    mats: dict[str, list[np.ndarray]] = {"OFF": [], "ON": []}
    for participant, spec in sorted(specs.items()):
        assert spec.values is not None
        for med, condition in (("OFF", "MedOff"), ("ON", "MedOn")):
            t = spec.values[(condition, "ssgctr")]["beta"]
            mats[med].append(place(t, list(spec.nodes), f"sub-{participant}"))
    stacks = {k: np.array(v) for k, v in mats.items()}
    return {
        "zeroMedOff": stacks["OFF"],
        "zeroMedOn": stacks["ON"],
        "MedOnMinusMedOff": stacks["ON"] - stacks["OFF"],
    }


def test_matrix_has_28_tests_for_8_nodes(matrix_output):
    _, panels, _, nodes = matrix_output
    assert nodes == ORDER
    assert list(panels) == ["zeroMedOff", "zeroMedOn", "MedOnMinusMedOff"]
    iu = np.triu_indices(8, 1)
    for panel in panels.values():
        assert list(panel.columns) == MATRIX_PLAN
        assert len(panel) == 64
        assert list(panel["i"]) == [i for i in range(8) for _ in range(8)]
        assert list(panel["j"]) == list(range(8)) * 8
        assert list(panel["source"]) == [s for s in ORDER for _ in range(8)]
        assert list(panel["target"]) == ORDER * 8
        p = _grid(panel, "p")
        assert np.isfinite(p[iu]).sum() == 28
        assert np.array_equal(_grid(panel, "p_adj")[iu], bh(p[iu]))


def test_matrix_mirroring(matrix_output):
    _, panels, _, _ = matrix_output
    il = np.tril_indices(8, -1)
    for panel in panels.values():
        for column in ("p", "p_adj", "n"):
            grid = _grid(panel, column)
            assert np.array_equal(grid.T[il], grid[il], equal_nan=True), column
        for column in ("median", "mean", "rbc"):
            grid = _grid(panel, column)
            assert np.array_equal(grid.T[il], -grid[il], equal_nan=True), column
        q1, q3 = _grid(panel, "q1"), _grid(panel, "q3")
        assert np.array_equal(q1[il], -q3.T[il])
        assert np.array_equal(q3[il], -q1.T[il])
        lower = panel.loc[panel["i"] > panel["j"]].sort_values(["j", "i"])
        upper = panel.loc[panel["i"] < panel["j"]]
        for column in ("n_zero", "n_ties", "method"):
            assert list(lower[column]) == list(upper[column]), column
        assert set(upper["method"]) == {"exact"}

        diagonal = panel.loc[panel["i"] == panel["j"]]
        assert (diagonal["n"] == 0).all()
        assert diagonal[["n_zero", "n_ties", "method"]].isna().all().all()
        for column in ("median", "q1", "q3", "mean", "p", "p_adj", "rbc"):
            assert diagonal[column].isna().all(), column


def test_matrix_matches_the_hand_cell_stats(matrix_output):
    specs, panels, _, _ = matrix_output
    for label, stack in _hand_stacks(specs).items():
        med, p, q, r, cnt = cell_stats(stack)
        panel = panels[label]
        off = ~np.eye(8, dtype=bool)
        for column, hand in (("median", med), ("p", p), ("p_adj", q), ("rbc", r)):
            ours = _grid(panel, column)
            assert np.array_equal(ours[off], hand[off], equal_nan=True), (label, column)
        # The hand n has 0 on the diagonal (fact M3); so does the panel.
        assert np.array_equal(_grid(panel, "n"), cnt), label


def test_excluded_node_is_nan_for_that_subject(matrix_output):
    _, panels, prov, _ = matrix_output
    n = _grid(panels["zeroMedOff"], "n")
    sma, stn = ORDER.index("SMA-L"), ORDER.index("STN-L")
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            expected = 10 - (sma in (i, j)) - (stn in (i, j))
            assert n[i, j] == expected, (ORDER[i], ORDER[j])
    subjects = [f"sub-{k:02d}" for k in range(1, 11)]
    assert prov == [
        {"Matrix": "trgcMatrix", "Test": test, "Included": subjects, "Excluded": {}}
        for test in ("zero:MedOff", "zero:MedOn", "MedOn-MedOff")
    ]


def test_matrix_refuses_a_non_antisymmetric_measure(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    inputs = collect_group_inputs(root, group_config(), ["ssgc", "ssgctr"])
    empty = read_exclusions(None, inputs)
    matrix = _matrix(measure="ssgc", nodes="all")
    with pytest.raises(GroupInputError, match="antisymmetric"):
        matrix_panels(inputs, matrix, empty)
    # net() of a directed, non-antisymmetric result is antisymmetric.
    panels, _, nodes = matrix_panels(inputs, _matrix(measure="net(ssgc)", nodes="all"), empty)
    assert nodes == list(NODES)
    assert len(panels["zeroMedOff"]) == len(NODES) ** 2


def test_nodes_all_requires_the_same_order(tmp_path):
    swapped = ("STN-L", "M1-L", "M1-R", "STN-R")
    subjects = {
        "01": SubjectSpec(),
        "02": SubjectSpec(
            nodes=swapped,
            regions=("STN", "M1", "M1", "STN"),
            hemispheres=("lh", "lh", "rh", "rh"),
        ),
    }
    root = make_group_output(tmp_path / "out", subjects=subjects)
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    empty = read_exclusions(None, inputs)
    with pytest.raises(GroupInputError, match="NodeLabels"):
        matrix_panels(inputs, _matrix(nodes="all"), empty)
    # An explicit node list matches the nodes by label, in any order of the results.
    panels, _, nodes = matrix_panels(inputs, _matrix(nodes=list(swapped)), empty)
    assert nodes == list(swapped)
    assert set(_grid(panels["zeroMedOff"], "n")[~np.eye(4, dtype=bool)]) == {2.0}


def test_nodes_all_takes_the_first_subject_order(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"02": SubjectSpec(), "01": SubjectSpec()})
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    _, _, nodes = matrix_panels(inputs, _matrix(nodes="all"), read_exclusions(None, inputs))
    assert nodes == list(NODES)


def test_matrix_node_in_no_result_is_an_error(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    with pytest.raises(GroupInputError, match="SMA-L"):
        matrix_panels(inputs, _matrix(nodes=["M1-L", "SMA-L"]), read_exclusions(None, inputs))


def test_matrix_provenance_lists_skipped_and_problem_subjects(tmp_path):
    subjects = {
        "01": SubjectSpec(),
        "02": SubjectSpec(),
        "03": SubjectSpec(skipped="too little valid data"),
        "04": SubjectSpec(),
    }
    root = make_group_output(tmp_path / "out", subjects=subjects)
    sidecar = result_files(root, "02", "MedOn", "ssgctr").json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    # sub-04 excludes every node but one: it contributes to no cell.
    path = _write(
        tmp_path / "exclusions.tsv",
        "participant_id\tnode\treason\n" + "".join(f"sub-04\t{node}\tx\n" for node in NODES[1:]),
    )
    exclusions = read_exclusions(path, inputs)
    matrix = _matrix(nodes="all", tests=["zero:MedOff", "MedOn-MedOff"])
    panels, prov, _ = matrix_panels(inputs, matrix, exclusions)

    skipped = "design_skipped: too little valid data"
    assert prov == [
        {
            "Matrix": "trgcMatrix",
            "Test": "zero:MedOff",
            "Included": ["sub-01", "sub-02"],
            "Excluded": {"sub-03": skipped, "sub-04": "excluded_node"},
        },
        {
            "Matrix": "trgcMatrix",
            "Test": "MedOn-MedOff",
            "Included": ["sub-01"],
            "Excluded": {"sub-02": "stale_result", "sub-03": skipped, "sub-04": "excluded_node"},
        },
    ]
    off = ~np.eye(len(NODES), dtype=bool)
    assert set(_grid(panels["zeroMedOff"], "n")[off]) == {2.0}
    assert set(_grid(panels["MedOnMinusMedOff"], "n")[off]) == {1.0}
    # n < 5: no p-value anywhere, so the family is empty.
    assert panels["zeroMedOff"]["p_adj"].isna().all()


@pytest.mark.parametrize("correction", ["bonferroni", "holm"])
def test_matrix_family_is_the_upper_cells_only(matrix_inputs, correction):
    # BH gives the same numbers for 28 cells and for 56 (each p twice); Bonferroni and Holm do
    # not, so they pin the family size N(N-1)/2 and the use of matrix.correction.
    _, inputs, exclusions = matrix_inputs
    panels, _, _ = matrix_panels(inputs, _matrix(correction=correction), exclusions)
    iu = np.triu_indices(8, 1)
    for label, panel in panels.items():
        p = _grid(panel, "p")[iu]
        p_adj = _grid(panel, "p_adj")
        assert np.isfinite(p).sum() == 28
        expected = np.minimum(1.0, 28 * p) if correction == "bonferroni" else holm(p)
        assert np.array_equal(p_adj[iu], expected), label
        assert np.array_equal(p_adj.T[iu], expected), label
        # The check can see a family of 56: some adjusted value is below 1.
        assert (28 * p < 1).any(), label


def test_output_dtypes():
    values = _pooled({"MedOff": {"M1->STN": M1_OFF, "SMA->STN": [0.4, NAN, 1.1, NAN, 0.6, 1.5]}})
    stats, _ = family_stats({"ssgc": values}, _regions_family())
    assert stats["n"].dtype == np.int64
    assert stats["n_zero"].dtype == "Int64"
    assert stats["n_ties"].dtype == "Int64"
    assert stats["index"].dtype == np.int64
    assert stats["family_size"].dtype == np.int64


# Three nodes, seven subjects (the cell values are written as [i, j], mirrored to [j, i]):
# - [A-L, B-L] is 0.5 in both conditions: tied in each zero panel, all 0 in the difference (R8);
# - [B-L, C-R] in MedOn has two zeros and three tied absolute values (|1|, |1|, |-1|);
# - [A-L, C-R] rises by 0.1 * k from MedOff to MedOn: all differences positive.
SMALL_NODES = ("A-L", "B-L", "C-R")
ZERO_TIES_ON = [0.0, 0.0, 1.0, 1.0, -1.0, 2.0, 3.0]


def _small_spec(k: int) -> SubjectSpec:
    off = np.zeros((3, 3))
    off[0, 1] = 0.5
    off[0, 2] = 0.37 + 0.21 * k
    off[1, 2] = 0.3 + 0.11 * k
    on = off.copy()
    on[0, 2] = off[0, 2] + 0.1 * k
    on[1, 2] = ZERO_TIES_ON[k - 1]
    values = {
        ("MedOff", "ssgctr"): {"beta": off - off.T},
        ("MedOn", "ssgctr"): {"beta": on - on.T},
    }
    return SubjectSpec(
        values=values,
        nodes=SMALL_NODES,
        regions=("A", "B", "C"),
        hemispheres=("lh", "lh", "rh"),
    )


def _cell(panel: pd.DataFrame, i: int, j: int) -> pd.Series:
    return panel.loc[(panel["i"] == i) & (panel["j"] == j)].iloc[0]


def test_matrix_zeros_ties_and_an_all_zero_cell(tmp_path):
    subjects = {f"{k:02d}": _small_spec(k) for k in range(1, 8)}
    root = make_group_output(tmp_path / "out", subjects=subjects)
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    matrix = _matrix(nodes="all", tests=["zero:MedOn", "MedOn-MedOff"], correction="holm")
    panels, _, nodes = matrix_panels(inputs, matrix, read_exclusions(None, inputs))
    assert nodes == list(SMALL_NODES)

    for panel in panels.values():
        assert panel["n"].dtype == np.int64
        assert panel["n_zero"].dtype == "Int64"
        assert panel["n_ties"].dtype == "Int64"

    zero = panels["zeroMedOn"]
    for i, j in ((1, 2), (2, 1)):
        cell = _cell(zero, i, j)
        assert (cell["n"], cell["n_zero"], cell["n_ties"]) == (7, 2, 3), (i, j)
        assert cell["method"] == "asymptotic"
        assert np.isfinite(cell["p"])
    for i, j in ((0, 1), (1, 0)):
        cell = _cell(zero, i, j)
        assert (cell["n"], cell["n_zero"], cell["n_ties"]) == (7, 0, 7), (i, j)
        assert cell["method"] == "asymptotic"

    diff = panels["MedOnMinusMedOff"]
    for i, j in ((0, 1), (1, 0)):
        cell = _cell(diff, i, j)
        assert (cell["n"], cell["n_zero"], cell["n_ties"]) == (7, 7, 0), (i, j)
        assert pd.isna(cell["method"])
        assert np.isnan(cell["p"]) and np.isnan(cell["p_adj"]) and np.isnan(cell["rbc"])
        assert cell["median"] == 0.0 and cell["q1"] == 0.0 and cell["q3"] == 0.0
    # The all-zero cell is outside the family: Holm over the two other cells only.
    p = np.array([_cell(diff, 0, 2)["p"], _cell(diff, 1, 2)["p"]])
    expected = holm(p)
    assert _cell(diff, 0, 2)["p_adj"] == expected[0] == _cell(diff, 2, 0)["p_adj"]
    assert _cell(diff, 1, 2)["p_adj"] == expected[1] == _cell(diff, 2, 1)["p_adj"]
    assert _cell(diff, 0, 2)["p"] == 2 / 2**7  # seven positive differences, exact


def test_matrix_problem_reason_is_condition_a_first(tmp_path):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    sidecar = result_files(root, "02", "MedOn", "ssgctr").json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    result_files(root, "02", "MedOff", "ssgctr").edges.unlink()
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    assert inputs.subjects[1].problems == {
        ("MedOn", "ssgctr"): "stale_result",
        ("MedOff", "ssgctr"): "missing_result",
    }

    matrix = _matrix(nodes="all", tests=["MedOn-MedOff", "MedOff-MedOn"])
    _, prov, _ = matrix_panels(inputs, matrix, read_exclusions(None, inputs))
    assert [entry["Test"] for entry in prov] == ["MedOn-MedOff", "MedOff-MedOn"]
    assert [entry["Excluded"] for entry in prov] == [
        {"sub-02": "stale_result"},
        {"sub-02": "missing_result"},
    ]


def _damage(path: Path, how: str) -> None:
    """Make an ``_edges.tsv`` damaged the way a half-written participant output is."""
    if how == "empty":
        path.write_bytes(b"")
        return
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    table.drop(columns=["band"]).to_csv(path, sep="\t", index=False, lineterminator="\n")


@pytest.mark.parametrize("how", ["empty", "no_band_column"])
def test_a_damaged_edge_table_is_refused_for_a_family(tmp_path, how):
    # Ruling 27: the edge table is read inside the guard, so this is exit code 2, not a traceback.
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    edges = result_files(root, "01", "MedOff", "ssgctr").edges
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    _damage(edges, how)

    with pytest.raises(GroupInputError, match="edge table") as caught:
        subject_table(inputs, parse_measure("ssgctr"), read_exclusions(None, inputs))
    message = str(caught.value)
    assert edges.name in message
    assert ("'band' column" if how == "no_band_column" else "cannot read") in message


@pytest.mark.parametrize("how", ["empty", "no_band_column"])
def test_a_damaged_edge_table_is_refused_for_a_matrix(tmp_path, how):
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    edges = result_files(root, "02", "MedOn", "ssgctr").edges
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    _damage(edges, how)

    with pytest.raises(GroupInputError, match="edge table") as caught:
        matrix_panels(inputs, _matrix(nodes="all"), read_exclusions(None, inputs))
    assert edges.name in str(caught.value)


def test_an_edge_table_without_the_value_column_is_refused(tmp_path):
    # measures.py reads the columns with [], so a missing one is a KeyError: also a data error.
    root = make_group_output(tmp_path / "out", subjects={"01": SubjectSpec(), "02": SubjectSpec()})
    edges = result_files(root, "01", "MedOff", "ssgctr").edges
    inputs = collect_group_inputs(root, group_config(), ["ssgctr"])
    table = pd.read_csv(edges, sep="\t", dtype=str, keep_default_na=False)
    table.drop(columns=["value"]).to_csv(edges, sep="\t", index=False, lineterminator="\n")

    with pytest.raises(GroupInputError, match="value"):
        subject_table(inputs, parse_measure("ssgctr"), read_exclusions(None, inputs))
