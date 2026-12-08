"""Participant reports on pooled design output (Ruling 20)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from dirconn.reports.assemble import build_participant_report
from dirconn.reports.boilerplate import collect_facts, make_boilerplate
from dirconn.reports.build import build_reportlets, subject_reportlets
from dirconn.reports.collect import collect_subject

POOLED = ("sub-01_task-pooled_acq-MedOff", "sub-01_task-pooled_acq-MedOn")
OVERALL = re.compile(r'Overall status <span class="badge st-(\w+)">')


@pytest.fixture(scope="module")
def design_root(pipeline_run_design: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of the design run with the reports of all three subjects built (read-only)."""
    out = tmp_path_factory.mktemp("design_reports") / "out"
    shutil.copytree(pipeline_run_design.root.parent, out)
    root = out / "dirconn"
    for subject in ("01", "02", "03"):
        build_participant_report(root, subject)
    return root


def _subject_reportlet(root: Path, subject: str, name: str) -> dict[str, Any]:
    path = root / f"sub-{subject}" / "figures" / f"sub-{subject}_desc-summary_{name}.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _overall(root: Path, subject: str) -> str:
    match = OVERALL.search((root / f"sub-{subject}.html").read_text(encoding="utf-8"))
    assert match is not None
    return match.group(1)


def test_the_fixture_pools_skips_and_fails(pipeline_run_design: Any) -> None:
    summary = pipeline_run_design.summary
    assert summary.exit_code == 1
    assert [label for label, _ in summary.failures] == ["sub-03_datatype-eeg:design"]
    outputs = collect_subject(pipeline_run_design.root, "01")
    assert tuple(u.label for u in outputs.units) == POOLED


def test_overview_resolves_pooled_units_to_their_recordings(design_root: Path) -> None:
    overview = _subject_reportlet(design_root, "01", "overview")
    rows = {row["unit"]: row for row in overview["table"]}
    assert tuple(rows) == POOLED
    off = rows[POOLED[0]]["input_files"]
    # the members' files, members in discovery order
    assert off[0] == "sub-01_task-hold_acq-MedOff_desc-DK_eeg.fif"
    assert "sub-01_task-rest_acq-MedOff_desc-DK_eeg.fif" in off
    assert rows[POOLED[1]]["input_files"][0] == "sub-01_task-rest_acq-MedOn_desc-DK_eeg.fif"
    assert all("MedOn" in f for f in rows[POOLED[1]]["input_files"])
    for row in rows.values():
        for key in ("sha256", "started", "finished", "dirconn"):
            assert row[key] != "not recorded", (row["unit"], key)
    assert overview["data"]["sha256"][POOLED[0]] != overview["data"]["sha256"][POOLED[1]]


def test_a_failed_plan_is_an_error_of_its_subject(design_root: Path) -> None:
    errors = _subject_reportlet(design_root, "03", "errors")
    assert errors["status"] == "fail"
    (row,) = [r for r in errors["table"] if r["label"] == "sub-03_datatype-eeg:design"]
    assert row["kind"] == "design failed"
    assert row["reason"].startswith("error: ")
    assert row["crash_file"].endswith("crash-design-sub-03_datatype-eeg.txt")
    assert (design_root / row["crash_file"]).is_file()
    assert _overall(design_root, "03") == "fail"
    # the other subjects do not inherit the failure
    assert not [
        r for r in _subject_reportlet(design_root, "01", "errors")["table"] if "design" in r["kind"]
    ]


def test_a_skipped_plan_is_shown_with_its_reason(design_root: Path) -> None:
    errors = _subject_reportlet(design_root, "02", "errors")
    (row,) = errors["table"]
    assert row["kind"] == "design skipped"
    assert row["label"] == "sub-02_datatype-eeg"
    assert row["reason"].startswith("missing condition")
    assert errors["status"] == "warn"
    assert _overall(design_root, "02") == "warn"


def test_a_fail_fast_stop_reaches_the_report(pipeline_run_design: Any, tmp_path: Path) -> None:
    # with fail_fast the run stops before any task: no progress.jsonl, no results
    root = tmp_path / "dirconn"
    run_dir = root / "logs" / "run-20261208T000000-1"
    run_dir.mkdir(parents=True)
    shutil.copy(pipeline_run_design.root / "dirconn.toml", root / "dirconn.toml")
    plan, reason = "sub-03_datatype-eeg", "error: ValueError: cut short"
    (run_dir / f"crash-design-{plan}.txt").write_text(
        f"{plan}:design\n{reason}\n\nTraceback ...\n", encoding="utf-8"
    )
    provenance = {
        "started": "2026-12-08T00:00:00+00:00",
        "inputs": [],
        "tasks": {"done": 0, "skipped": 0, "failed": 1},
        "design": {
            "records": [],
            "skipped": [{"plan": plan, "reason": reason}],
            "ignored": [],
            "units": [],
        },
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    outputs = collect_subject(root, "03")
    (failure,) = outputs.failures
    assert failure.label == f"{plan}:design"
    assert failure.reason == reason
    assert failure.crash_file == run_dir / f"crash-design-{plan}.txt"
    assert build_reportlets(root, "03")
    errors = {r.name: r for r in subject_reportlets(outputs)}["errors"]
    assert errors.status == "fail"
    build_participant_report(root, "03")
    assert _overall(root, "03") == "fail"
    # without provenance.json (a run that crashed) the crash file alone is enough
    (run_dir / "provenance.json").unlink()
    (failure,) = collect_subject(root, "03").failures
    assert (failure.label, failure.reason) == (f"{plan}:design", reason)


def test_a_later_successful_plan_clears_the_failure(tmp_path: Path) -> None:
    root = tmp_path / "dirconn"
    plan = "sub-03_datatype-eeg"
    first, second = root / "logs" / "run-1", root / "logs" / "run-2"
    for run_dir, design in (
        (first, {"skipped": [{"plan": plan, "reason": "error: X: y"}], "units": []}),
        (
            second,
            {
                "skipped": [],
                "units": [
                    {
                        "Label": "sub-03_task-pooled_acq-MedOff",
                        "Plan": plan,
                        "Sha256": "a",
                        "Members": [],
                    }
                ],
            },
        ),
    ):
        run_dir.mkdir(parents=True)
        (run_dir / "provenance.json").write_text(json.dumps({"design": design}), encoding="utf-8")
    assert collect_subject(root, "03").failures == ()
    assert collect_subject(root, "03").skipped_plans == ()


def test_methods_text_describes_the_design(pipeline_run_design: Any) -> None:
    root = pipeline_run_design.root
    import sys

    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover
        import tomli as tomllib
    config = tomllib.loads((root / "dirconn.toml").read_text(encoding="utf-8"))
    facts, selections = collect_facts(root)
    text = " ".join(
        make_boilerplate(config, facts, version="x", order_selections=selections).paragraphs
    )
    assert "once per recording" not in text
    assert "MedOff and MedOn" in text and "acq" in text
    assert "'pooled'" in text
    assert "first" in text and "valid samples" in text
    n_keep = {f.design["NKeep"] for f in facts if f.design}
    assert len(n_keep) == 1 and f"{n_keep.pop()} valid samples" in text
    assert "bic" in text and "larger of the two" in text
    assert "1 to 40 Hz in steps of 1 Hz" in text
    assert "Time-reversed Granger causality" in text
    assert "ssgc" in text.split("Time-reversed Granger causality")[1]


def test_design_paragraph_summarises_several_designs() -> None:
    from dirconn.reports.boilerplate import ResultFacts

    def fact(plan: str, n_keep: int, order: int) -> ResultFacts:
        design = {"File": f"{plan}.json", "Plan": plan, "NKeep": n_keep, "SharedOrder": order}
        return ResultFacts("gc", f"{plan}_unit", model_order=order, design=design)

    design = {"conditions": ["Off", "On"], "condition_entity": "run", "combine_over": ["acq"]}
    config = {
        "estimation": {"order": "aic", "order_max": 6},
        "statistics": {"test": "surrogate", "n_surrogates": 19},
        "design": design,
    }
    facts = [fact("sub-01", 1000, 3), fact("sub-02", 3000, 6), fact("sub-03", 2000, 4)]
    text = " ".join(make_boilerplate(config, facts, version="x").paragraphs)
    assert "run entity (Off and On)" in text and "over acq" in text
    assert "task label" not in text  # task is not pooled
    assert "1000–3000 valid samples, median 2000 over 3 designs" in text
    assert "selected by aic up to 6" in text
    assert "shared order 3–6, median 4 over 3 designs" in text
    assert "in 1 of 3 design(s) it was the largest order searched" in text
    assert "per pooled unit and method" in text and "per recording" not in text
    fixed = {**config, "estimation": {"order": 5}}
    assert "fitted at the fixed model order 5" in " ".join(
        make_boilerplate(fixed, facts, version="x").paragraphs
    )
