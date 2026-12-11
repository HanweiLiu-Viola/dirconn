"""Subject values and hemisphere pooling of the group level (``dirconn.workflows.group_stats``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dirconn.workflows.group_config import parse_test
from dirconn.workflows.group_inputs import GroupInputError, collect_group_inputs
from dirconn.workflows.group_stats import (
    SUBJECT_COLUMNS,
    VALUE_COLUMNS,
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
    meta = {**META, "SMA-L": ("SMA", "lh")}
    nodes = ("SMA-L", *ALL)
    table = _table(_rows("sub-01", "MedOff", nodes, EDGES, meta=meta))
    values = region_values(table, _family("ipsilateral", sources=["M1", "SMA", "PFC"]))

    assert list(values["hypothesis"]) == ["M1->STN", "SMA->STN", "PFC->STN"]
    assert list(values["reason"].isna()) == [True, True, False]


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
