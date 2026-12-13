"""Finding the group-level inputs (``dirconn.workflows.group_inputs``)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from dirconn.data.channels import HEMISPHERES as CHANNEL_HEMISPHERES
from dirconn.workflows.config import dump_config, load_config
from dirconn.workflows.group_inputs import GroupInputError, collect_group_inputs
from dirconn.workflows.participant import CONFIG_FILE, design_record_path
from tests.workflows._group_fixture import (
    SubjectSpec,
    group_config,
    make_group_output,
    plan_label,
    result_files,
)

DESCS = ("ssgc", "ssgctr")
KEYS = {(c, d) for c in ("MedOff", "MedOn") for d in DESCS}


def _two_subjects(tmp_path: Path) -> Path:
    return make_group_output(tmp_path, subjects={"01": SubjectSpec(), "02": SubjectSpec()})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_results_are_found_by_design_plan_and_condition(tmp_path):
    root = _two_subjects(tmp_path)
    inputs = collect_group_inputs(root, group_config(), DESCS)

    record = json.loads(design_record_path(root, "01", None).read_text(encoding="utf-8"))
    assert inputs.root == root
    assert inputs.analysis_hash == record["AnalysisHash"]
    assert [s.participant for s in inputs.subjects] == ["01", "02"]
    for subject in inputs.subjects:
        path = design_record_path(root, subject.participant, None)
        assert subject.session is None
        assert subject.plan == plan_label(subject.participant)
        assert subject.record == path
        assert subject.record_sha256 == _sha256(path)
        assert subject.analysis_hash == record["AnalysisHash"]
        assert subject.skipped is None
        assert subject.problems == {}
        assert set(subject.results) == KEYS
        ref = subject.results[("MedOn", "ssgc")]
        files = result_files(root, subject.participant, "MedOn", "ssgc")
        assert ref.desc == "ssgc"
        assert ref.sidecar == files.json
        assert ref.edges == files.edges
        assert ref.sidecar_sha256 == _sha256(files.json)
        assert ref.edges_sha256 == _sha256(files.edges)
        assert ref.task_key == f"{subject.plan}:MedOn:ssgc"
        assert ref.meta["Design"]["Sha256"] == subject.record_sha256
        assert ref.meta["NodeLabels"] == ["M1-L", "STN-L", "M1-R", "STN-R"]
        # Ruling 8: the fixture writes the participant level's node metadata values.
        assert ref.meta["NodeHemispheres"] == ["lh", "lh", "rh", "rh"]
        assert set(ref.meta["NodeHemispheres"]) <= set(CHANNEL_HEMISPHERES)
        assert ref.meta["NodeKinds"] == ["cortical", "direct", "cortical", "direct"]


def test_stale_sidecar_is_flagged(tmp_path):
    root = _two_subjects(tmp_path)
    sidecar = result_files(root, "02", "MedOn", "ssgc").json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    sub01, sub02 = collect_group_inputs(root, group_config(), DESCS).subjects
    assert sub02.problems == {("MedOn", "ssgc"): "stale_result"}
    assert ("MedOn", "ssgc") not in sub02.results
    assert set(sub02.results) == KEYS - {("MedOn", "ssgc")}
    assert sub01.problems == {}
    assert set(sub01.results) == KEYS

    # A sidecar whose Design.File names another record is stale as well.
    meta["Design"]["Sha256"] = sub02.record_sha256
    meta["Design"]["File"] = "sub-01/sub-01_design.json"
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    sub02 = collect_group_inputs(root, group_config(), DESCS).subjects[1]
    assert sub02.problems == {("MedOn", "ssgc"): "stale_result"}


def test_missing_result_and_edges(tmp_path):
    root = _two_subjects(tmp_path)
    edges = result_files(root, "01", "MedOff", "ssgctr").edges
    assert edges is not None
    edges.unlink()
    result_files(root, "02", "MedOn", "ssgc").json.unlink()

    sub01, sub02 = collect_group_inputs(root, group_config(), DESCS).subjects
    assert sub01.problems == {("MedOff", "ssgctr"): "missing_result"}
    assert set(sub01.results) == KEYS - {("MedOff", "ssgctr")}
    assert sub02.problems == {("MedOn", "ssgc"): "missing_result"}
    assert set(sub02.results) == KEYS - {("MedOn", "ssgc")}


def test_desc_that_no_subject_has_is_refused(tmp_path):
    # Ruling 9: a misspelt measure, or a control that was not computed, is an error, not
    # missing_result in every subject.
    root = _two_subjects(tmp_path)
    with pytest.raises(GroupInputError, match="time_reversal_methods") as info:
        collect_group_inputs(root, group_config(), ["ssgc", "ssgcc", "psi"])
    assert "['ssgcc', 'psi']" in str(info.value)

    # A stale sidecar counts as present: the desc was computed, its result is stale.
    for participant in ("01", "02"):
        sidecar = result_files(root, participant, "MedOn", "ssgctr").json
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        meta["Design"]["Sha256"] = "0" * 64
        sidecar.write_text(json.dumps(meta), encoding="utf-8")
    for participant in ("01", "02"):
        result_files(root, participant, "MedOff", "ssgctr").json.unlink()
    for subject in collect_group_inputs(root, group_config(), DESCS).subjects:
        assert subject.problems == {
            ("MedOff", "ssgctr"): "missing_result",
            ("MedOn", "ssgctr"): "stale_result",
        }


def _long_table_off(root: Path) -> None:
    """Store ``output.long_table = false`` in the dataset's ``dirconn.toml``."""
    cfg = load_config(root / CONFIG_FILE)
    output = cfg.output.model_copy(update={"long_table": False})
    dump_config(cfg.model_copy(update={"output": output}), root / CONFIG_FILE)


def test_long_table_off_in_the_stored_config_is_not_refused(tmp_path):
    # Ruling 31: the participant level writes dirconn.toml on the first run only, so a dataset
    # first run with long_table = false and rerun with true holds that stale setting while the
    # _edges.tsv are there. The edge tables decide, not the file.
    root = _two_subjects(tmp_path)
    _long_table_off(root)

    inputs = collect_group_inputs(root, group_config(), DESCS)
    assert [s.participant for s in inputs.subjects] == ["01", "02"]
    assert set(inputs.subjects[0].results) == KEYS


@pytest.mark.parametrize("long_table", [True, False])
def test_results_without_an_edge_table_are_refused(tmp_path, long_table):
    # No _edges.tsv at all (what long_table = false writes): the desc check refuses the run, and
    # the stored setting only adds the hint (Ruling 31).
    root = _two_subjects(tmp_path)
    for path in root.rglob("*_edges.tsv"):
        path.unlink()
    if not long_table:
        _long_table_off(root)

    with pytest.raises(GroupInputError, match="edge table") as caught:
        collect_group_inputs(root, group_config(), DESCS)
    message = str(caught.value)
    assert "['ssgc', 'ssgctr']" in message
    assert ("long_table" in message) is (not long_table)


def test_skipped_plan_is_kept_with_its_reason(tmp_path):
    reason = "too little valid data: 10.0 s < 20 s"
    subjects = {
        "01": SubjectSpec(),
        "02": SubjectSpec(skipped=reason),
        "03": SubjectSpec(sessions=("2", "1"), skipped=reason),
    }
    root = make_group_output(tmp_path, subjects=subjects)
    sub01, sub02, sub03 = collect_group_inputs(root, group_config(), DESCS).subjects
    assert sub02.skipped is not None
    assert sub02.skipped.startswith("design_skipped: too little valid data")
    assert sub02.skipped == f"design_skipped: {reason}"
    assert sub02.plan == plan_label("02")
    assert sub02.record == design_record_path(root, "02", None)
    assert sub02.results == {}
    assert sub02.problems == {}
    assert sub01.skipped is None
    assert set(sub01.results) == KEYS
    # D4: several plans, all skipped (no --session-id needed): the first by label is reported.
    assert sub03.skipped == f"design_skipped: {reason}"
    assert sub03.session == "1"
    assert sub03.plan == plan_label("03", "1")
    assert sub03.record == design_record_path(root, "03", "1")


def test_two_sessions_need_a_session_filter(tmp_path):
    root = make_group_output(
        tmp_path, subjects={"01": SubjectSpec(sessions=("1", "2")), "02": SubjectSpec()}
    )
    with pytest.raises(GroupInputError, match="--session-id") as info:
        collect_group_inputs(root, group_config(), DESCS)
    assert plan_label("01", "1") in str(info.value)
    assert plan_label("01", "2") in str(info.value)

    for sessions in (["1"], ["ses-1"]):
        inputs = collect_group_inputs(root, group_config(), DESCS, session_ids=sessions)
        (sub01,) = inputs.subjects  # sub-02 has no session 1
        assert sub01.participant == "01"
        assert sub01.session == "1"
        assert sub01.plan == plan_label("01", "1")
        assert sub01.record == design_record_path(root, "01", "1")
        assert set(sub01.results) == KEYS
        assert all("ses-1" in ref.sidecar.name for ref in sub01.results.values())

    # D2: with --session-id, a record without a session is left out.
    with pytest.raises(GroupInputError, match="--session-id"):
        collect_group_inputs(
            root, group_config(), DESCS, participant_labels=["02"], session_ids=["1"]
        )


def test_plan_conditions_must_match(tmp_path):
    values = {(c, d): {"beta": [[0.0, 1.0], [2.0, 0.0]]} for c in ("MedOff", "MedX") for d in DESCS}
    spec = SubjectSpec(
        values=values,
        nodes=("a", "b"),
        regions=None,
        hemispheres=None,
        conditions=("MedOff", "MedX"),
    )
    root = make_group_output(tmp_path, subjects={"01": SubjectSpec(), "02": spec})
    with pytest.raises(GroupInputError, match="MedX"):
        collect_group_inputs(root, group_config(), DESCS)


def test_mixed_analysis_hashes_are_refused(tmp_path):
    other = "f" * 64
    root = make_group_output(
        tmp_path, subjects={"01": SubjectSpec(), "02": SubjectSpec(analysis_hash=other)}
    )
    usual = json.loads(design_record_path(root, "01", None).read_text(encoding="utf-8"))
    with pytest.raises(GroupInputError, match="AnalysisHash") as info:
        collect_group_inputs(root, group_config(), DESCS)
    assert usual["AnalysisHash"] in str(info.value)
    assert other in str(info.value)


def test_no_design_record(tmp_path):
    root = make_group_output(tmp_path, subjects={})
    with pytest.raises(GroupInputError, match=r"\[design\]"):
        collect_group_inputs(root, group_config(), DESCS)

    (root / CONFIG_FILE).unlink()
    with pytest.raises(GroupInputError, match="dirconn.toml"):
        collect_group_inputs(root, group_config(), DESCS)


def test_duplicate_sidecars_are_refused(tmp_path):
    root = _two_subjects(tmp_path)
    files = result_files(root, "02", "MedOn", "ssgc")
    copy = root / "sub-02" / "extra" / files.json.name
    copy.parent.mkdir()
    shutil.copy2(files.json, copy)
    with pytest.raises(GroupInputError, match="sub-02") as info:
        collect_group_inputs(root, group_config(), DESCS)
    assert "extra" in str(info.value)


def test_participant_label_filter(tmp_path):
    root = make_group_output(
        tmp_path, subjects={"01": SubjectSpec(), "02": SubjectSpec(), "03": SubjectSpec()}
    )
    for labels in (["sub-01"], ["01"]):
        inputs = collect_group_inputs(root, group_config(), DESCS, participant_labels=labels)
        assert [s.participant for s in inputs.subjects] == ["01"]
        assert set(inputs.subjects[0].results) == KEYS

    # A label without a design record is a typo, not an empty selection.
    with pytest.raises(GroupInputError, match="04"):
        collect_group_inputs(root, group_config(), DESCS, participant_labels=["01", "sub-04"])
