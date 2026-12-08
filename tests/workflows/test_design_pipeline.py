"""The participant level on pooled design units: results, design record and reruns."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dirconn import SSGC, ChannelMeta, Connectivity, TimeSeries, write_roi_bids
from dirconn.data.exceptions import DirconnWarning
from dirconn.io.annotations import AnnotationSelection
from dirconn.io.readers import read_unit
from dirconn.methods.mvar import select_order
from dirconn.methods.time_reversal import reverse_time, time_reversed_contrast
from dirconn.workflows.config import PipelineConfig, analysis_hash, load_config
from dirconn.workflows.design import keep_first_valid
from dirconn.workflows.inputs import InputUnit, discover
from dirconn.workflows.log import close_logging
from dirconn.workflows.participant import (
    ConfigMismatchError,
    ParticipantSummary,
    run_participant,
)
from dirconn.workflows.provenance import Resources
from dirconn.workflows.steps.prepare import prepare

SF = 256.0
OFF, ON = "MedOff", "MedOn"
CHANNELS = [
    ChannelMeta("M1_lh", node_kind="cortical", region="M1", hemisphere="lh"),
    ChannelMeta("M1_rh", node_kind="cortical", region="M1", hemisphere="rh"),
    ChannelMeta("STN_lh", node_kind="direct", region="STN", hemisphere="lh"),
]
#: (subject, task, acq, seconds, seed)
RECORDINGS = (
    ("01", "rest", OFF, 40, 1),
    ("01", "hold", OFF, 30, 2),
    ("01", "rest", ON, 50, 3),
    ("02", "rest", OFF, 40, 4),
    ("02", "rest", ON, 10, 5),
)
DESCS = ("ssgc", "gcrev", "trgc", "ssgcrev", "ssgctr")
FREQS = np.arange(1.0, 60.5, 0.5)

BASE_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["ssgc"]
order = "bic"
order_max = 8

[estimation.freqs]
start = 1.0
stop = 60.0
step = 0.5

[estimation.ssgc]
check_order_stability = false

[controls]
time_reversal = true
time_reversal_methods = ["gc", "ssgc"]

[statistics]
test = "none"
"""


def design_config(
    min_valid_seconds: float = 20,
    combine_over: tuple[str, ...] = ("task", "run"),
    *,
    time_reversal: bool = True,
    fail_fast: bool = False,
) -> str:
    base = BASE_CONFIG
    if not time_reversal:
        base = base.replace("time_reversal = true", "time_reversal = false")
    if fail_fast:
        base += "\n[execution]\nfail_fast = true\n"
    return base + (
        "\n[design]\n"
        'condition_entity = "acq"\n'
        'conditions = ["MedOff", "MedOn"]\n'
        f"combine_over = {json.dumps(list(combine_over))}\n"
        'combined_task_label = "pooled"\n'
        'shared_order = "max"\n'
        'match_samples = "first"\n'
        f"min_valid_seconds = {min_valid_seconds}\n"
    )


def simulate(seconds: float, seed: int, lag: int) -> TimeSeries:
    """VAR with a coupling M1_lh -> STN_lh at ``lag`` samples."""
    burn = 200
    n = int(seconds * SF) + burn
    e = np.random.default_rng(seed).standard_normal((3, n))
    x = np.zeros((3, n))
    for t in range(lag, n):
        x[0, t] = 0.5 * x[0, t - 1] - 0.3 * x[0, t - 2] + e[0, t]
        x[1, t] = 0.4 * x[1, t - 1] + e[1, t]
        x[2, t] = 0.3 * x[2, t - 1] + 0.6 * x[0, t - lag] + e[2, t]
    return TimeSeries.from_array(x[:, burn:], SF, channels=CHANNELS)


def write_recording(bids: Path, sub: str, task: str, acq: str, seconds: float, seed: int) -> None:
    # a longer lag in MedOn, so that BIC selects a larger order there than in MedOff
    write_roi_bids(
        simulate(seconds, seed, lag=4 if acq == ON else 2),
        bids / "derivatives" / "roi",
        subject=sub,
        task=task,
        acquisition=acq,
        description="DK",
        overwrite=True,
    )


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Run:
    bids: Path
    out: Path
    cfg: PipelineConfig
    units: list[InputUnit]
    summary: ParticipantSummary

    @property
    def root(self) -> Path:
        return self.out / "dirconn"


def run(bids: Path, out: Path, toml: str) -> Run:
    config_path = out.parent / f"{out.name}-config.toml"
    config_path.write_text(toml, encoding="utf-8")
    cfg = load_config(config_path)
    units = discover(
        bids,
        level=cfg.input.level,
        datatypes=cfg.input.datatypes,
        description="DK",
        excluded_recordings=cfg.input.exclude,
    )
    logger = logging.getLogger("dirconn")
    state = (list(logger.handlers), logger.level, logger.propagate)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DirconnWarning)
            summary = run_participant(
                cfg,
                bids_dir=bids,
                out_dir=out,
                units=units,
                resources=Resources(nprocs=1, omp_nthreads=1, mem_mb=None, work_dir=out / "work"),
                argv=["dirconn-bids", str(bids), str(out), "participant"],
                verbosity=1,
            )
    finally:
        close_logging()
        logger.handlers[:] = state[0]
        logger.setLevel(state[1])
        logger.propagate = state[2]
    return Run(bids, out, cfg, units, summary)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The simulated ROI dataset (read-only)."""
    bids = tmp_path_factory.mktemp("design_bids") / "bids"
    for sub, task, acq, seconds, seed in RECORDINGS:
        write_recording(bids, sub, task, acq, seconds, seed)
    return bids


@pytest.fixture(scope="module")
def design_run(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    """One participant run with ``[design]`` (read-only; copy before changing it)."""
    base = tmp_path_factory.mktemp("design_run")
    bids = base / "bids"
    shutil.copytree(dataset, bids)
    return run(bids, base / "out", design_config())


def copy_run(source: Run, target: Path) -> Run:
    """A writable copy of a finished run: its dataset and its output directory."""
    shutil.copytree(source.bids, target / "bids")
    shutil.copytree(source.out, target / "out")
    return Run(target / "bids", target / "out", source.cfg, source.units, source.summary)


def sidecars(root: Path, sub: str) -> list[Path]:
    return sorted((root / f"sub-{sub}").rglob("*_conn.json"))


def test_pooled_results_are_written_per_condition(design_run: Run) -> None:
    assert design_run.summary.failed == 0, design_run.summary.failures
    eeg = design_run.root / "sub-01" / "eeg"
    for acq in (OFF, ON):
        for desc in DESCS:
            path = eeg / f"sub-01_task-pooled_acq-{acq}_desc-{desc}_conn.json"
            assert path.is_file(), path
    assert {p.name.split("_desc-")[0] for p in sidecars(design_run.root, "01")} == {
        "sub-01_task-pooled_acq-MedOff",
        "sub-01_task-pooled_acq-MedOn",
    }
    assert sidecars(design_run.root, "02") == []
    diagnostics = eeg / "figures" / "sub-01_task-pooled_acq-MedOff_diagnostics.json"
    assert diagnostics.is_file()


def test_design_record_is_found_from_the_derivatives(design_run: Run) -> None:
    record = load(design_run.root / "sub-01" / "sub-01_design.json")
    assert set(record) == {"AnalysisHash", "DirconnVersion", "Excluded", "Plans"}
    assert record["Excluded"] == []
    assert record["AnalysisHash"] == analysis_hash(design_run.cfg)
    (plan,) = record["Plans"]
    assert plan["Skipped"] is None
    conditions = plan["Conditions"]
    assert [c["Condition"] for c in conditions] == [OFF, ON]
    assert plan["NKeep"] == min(c["NValidBefore"] for c in conditions)
    assert plan["NKeep"] == 50 * SF  # MedOn has 50 s, MedOff 70 s
    assert plan["SharedOrder"] == max(c["Order"] for c in conditions)
    # the fixture makes the orders differ, so MedOff is fitted at MedOn's order
    assert conditions[0]["Order"] < conditions[1]["Order"] == plan["SharedOrder"]
    assert plan["SharedOrderSelectionFrom"] == ON
    assert [m["Label"] for m in conditions[0]["Members"]] == [
        "sub-01_task-hold_acq-MedOff",
        "sub-01_task-rest_acq-MedOff",
    ]

    skipped = load(design_run.root / "sub-02" / "sub-02_design.json")
    (plan_02,) = skipped["Plans"]
    assert plan_02["Skipped"].startswith("too little valid data")


def test_design_record_lists_the_exclusions_of_its_subject(dataset: Path, tmp_path: Path) -> None:
    # spec B1.2/B2.3 (Ruling 21): the input.exclude entries of the subject and session, sorted
    # by label; both MedOff recordings of sub-01 are left out, so its plan is skipped
    exclude = """
[[input.exclude]]
sub = "01"
task = "rest"
acq = "MedOff"
reason = "drowsy"

[[input.exclude]]
sub = "01"
task = "hold"
acq = "MedOff"
reason = "noisy"
"""
    result = run(dataset, tmp_path / "out", design_config() + exclude)
    record = load(result.root / "sub-01" / "sub-01_design.json")
    assert record["Excluded"] == [
        {"Label": "sub-01_task-hold_acq-MedOff", "Reason": "noisy"},
        {"Label": "sub-01_task-rest_acq-MedOff", "Reason": "drowsy"},
    ]
    (plan,) = record["Plans"]
    assert plan["Skipped"].startswith("missing condition")
    assert load(result.root / "sub-02" / "sub-02_design.json")["Excluded"] == []


def test_sidecar_design_points_at_the_record(design_run: Run) -> None:
    root = design_run.root
    (plan,) = load(root / "sub-01" / "sub-01_design.json")["Plans"]
    found = sidecars(root, "01")
    assert len(found) == 2 * len(DESCS)
    for path in found:
        meta = load(path)
        design = meta["Design"]
        record = root / design["File"]
        assert design["File"] == "sub-01/sub-01_design.json"
        assert design["Sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()
        assert design["SharedOrder"] == plan["SharedOrder"]
        assert design["NKeep"] == plan["NKeep"]
        assert design["Plan"] == plan["Label"]
        assert design["Conditions"] == [OFF, ON]
        assert design["Condition"] == path.name.split("_acq-")[1].split("_")[0]
        assert meta["NodeRegions"] == ["M1", "M1", "STN"]


def _hand_series(run_: Run, acq: str, n_keep: int) -> TimeSeries:
    """read_unit + prepare per member, concatenate in discovery order, keep the first n_keep."""
    cfg = run_.cfg
    members = [u for u in run_.units if u.subject == "01" and u.acquisition == acq]
    parts = []
    for u in members:
        raw = read_unit(
            u.root,
            subject=u.subject,
            session=u.session,
            task=u.task,
            run=u.run,
            acquisition=u.acquisition,
            datatype=u.datatype,
            level=u.level,
            description=cfg.input.description,
            node_kinds=cfg.input.node_kinds,
            annotations=AnnotationSelection(
                keep=cfg.prepare.keep_annotations, bad=cfg.prepare.bad_annotations
            ),
        )
        parts.append(prepare(raw, cfg.prepare, events_tsv=None))
    return keep_first_valid(TimeSeries.concatenate(parts), n_keep)


def test_pooled_ssgc_equals_the_hand_pipeline(design_run: Run) -> None:
    root = design_run.root
    (plan,) = load(root / "sub-01" / "sub-01_design.json")["Plans"]
    order, n_keep = plan["SharedOrder"], plan["NKeep"]
    est = SSGC(order=order, freqs=FREQS, check_order_stability=False)
    series = {acq: _hand_series(design_run, acq, n_keep) for acq in (OFF, ON)}
    # the orders: BIC on each hand-cut condition, the shared order their maximum
    orders = {acq: select_order(ts, 8, criterion="bic").order for acq, ts in series.items()}
    assert [c["Order"] for c in plan["Conditions"]] == [orders[OFF], orders[ON]]
    assert max(orders.values()) == order
    for acq in (OFF, ON):
        prefix = root / "sub-01" / "eeg" / f"sub-01_task-pooled_acq-{acq}"
        forward = est.fit(series[acq])
        stored = Connectivity.from_netcdf(Path(f"{prefix}_desc-ssgc_conn.nc"))
        np.testing.assert_array_equal(np.asarray(stored.values), np.asarray(forward.values))
        np.testing.assert_array_equal(np.asarray(stored.freqs), np.asarray(forward.freqs))
        np.testing.assert_array_equal(np.asarray(stored.freqs), FREQS)
        backward = est.fit(reverse_time(series[acq]))
        stored_rev = Connectivity.from_netcdf(Path(f"{prefix}_desc-ssgcrev_conn.nc"))
        np.testing.assert_array_equal(np.asarray(stored_rev.values), np.asarray(backward.values))
        contrast = time_reversed_contrast(forward, backward)
        stored_tr = Connectivity.from_netcdf(Path(f"{prefix}_desc-ssgctr_conn.nc"))
        np.testing.assert_array_equal(np.asarray(stored_tr.values), np.asarray(contrast.values))


def test_rerun_skips_everything_and_keeps_the_record_bytes(design_run: Run, tmp_path: Path) -> None:
    copy = copy_run(design_run, tmp_path)
    records = [copy.root / f"sub-{sub}" / f"sub-{sub}_design.json" for sub in ("01", "02")]
    before = [p.read_bytes() for p in records]
    again = run(copy.bids, copy.out, design_config())
    assert again.summary.done == 0
    assert again.summary.failed == 0
    assert again.summary.skipped == 4
    assert [p.read_bytes() for p in records] == before


def test_changing_one_on_file_reruns_both_conditions(design_run: Run, tmp_path: Path) -> None:
    copy = copy_run(design_run, tmp_path)
    record = copy.root / "sub-01" / "sub-01_design.json"
    before_record = hashlib.sha256(record.read_bytes()).hexdigest()
    before = {p.name: load(p)["TaskKey"] for p in sidecars(copy.root, "01")}

    write_recording(copy.bids, "01", "rest", ON, 50, 99)
    again = run(copy.bids, copy.out, design_config())

    assert again.summary.failed == 0
    assert again.summary.skipped == 0
    assert again.summary.done == 4  # both pooled units: controls and ssgc
    after = {p.name: load(p) for p in sidecars(copy.root, "01")}
    assert set(after) == set(before)
    for name, meta in after.items():
        assert meta["TaskKey"] != before[name], name
        assert meta["Design"]["Sha256"] != before_record
        assert meta["Design"]["Sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()


def test_run_log_holds_a_copy_of_the_records(design_run: Run) -> None:
    root = design_run.root
    (run_dir,) = (root / "logs").glob("run-*")
    copies = load(run_dir / "design.json")
    assert sorted(copies) == ["sub-01/sub-01_design.json", "sub-02/sub-02_design.json"]
    for rel, content in copies.items():
        assert content == load(root / rel)
    provenance = load(run_dir / "provenance.json")
    assert provenance["design"]["records"] == sorted(copies)
    assert provenance["design"]["ignored"] == []
    (skipped,) = provenance["design"]["skipped"]
    assert skipped["plan"] == "sub-02_datatype-eeg"
    assert skipped["reason"].startswith("too little valid data")
    # Ruling 20: the pooled units and the recordings they concatenate, for the report
    units = provenance["design"]["units"]
    assert [u["Label"] for u in units] == [
        "sub-01_task-pooled_acq-MedOff",
        "sub-01_task-pooled_acq-MedOn",
    ]
    assert units[0]["Members"] == ["sub-01_task-hold_acq-MedOff", "sub-01_task-rest_acq-MedOff"]
    assert units[1]["Members"] == ["sub-01_task-rest_acq-MedOn"]
    assert {u["Plan"] for u in units} == {"sub-01_datatype-eeg"}
    by_label = {u.label(): u for u in design_run.units}
    for unit in units:
        assert len(unit["Sha256"]) == 64
        assert unit["Sha256"] not in {by_label[m].sha256 for m in unit["Members"]}
    assert units[0]["Sha256"] != units[1]["Sha256"]


def test_without_design_the_units_stay_single_recordings(dataset: Path, tmp_path: Path) -> None:
    single = run(dataset, tmp_path / "out", BASE_CONFIG)
    root = single.root
    assert single.summary.failed == 0, single.summary.failures
    prefixes = {p.name.split("_desc-")[0] for sub in ("01", "02") for p in sidecars(root, sub)}
    assert prefixes == {
        "sub-01_task-rest_acq-MedOff",
        "sub-01_task-hold_acq-MedOff",
        "sub-01_task-rest_acq-MedOn",
        "sub-02_task-rest_acq-MedOff",
        "sub-02_task-rest_acq-MedOn",
    }
    assert list(root.rglob("*_design.json")) == []
    assert all("Design" not in load(p) for sub in ("01", "02") for p in sidecars(root, sub))
    (run_dir,) = (root / "logs").glob("run-*")
    assert not (run_dir / "design.json").exists()
    assert "design" not in load(run_dir / "provenance.json")


def test_design_change_is_a_config_mismatch(design_run: Run, tmp_path: Path) -> None:
    copy = copy_run(design_run, tmp_path)
    with pytest.raises(ConfigMismatchError, match="design"):
        run(copy.bids, copy.out, design_config(min_valid_seconds=30))


# --- two plans in one record: tasks are not pooled (combine_over = ["run"]) -----------------

RUN_ONLY = ("run",)
HOLD, REST = "sub-01_task-hold_datatype-eeg", "sub-01_task-rest_datatype-eeg"


@pytest.fixture(scope="module")
def two_plan_dataset(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The dataset plus sub-01 task-hold MedOn: sub-01 has a hold and a rest plan (read-only)."""
    bids = tmp_path_factory.mktemp("two_plan_bids") / "bids"
    shutil.copytree(dataset, bids)
    write_recording(bids, "01", "hold", ON, 30, 6)
    return bids


@pytest.fixture(scope="module")
def two_plan_run(two_plan_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    """One run with ``combine_over = ["run"]`` (read-only; copy before changing it)."""
    base = tmp_path_factory.mktemp("two_plan_run")
    bids = base / "bids"
    shutil.copytree(two_plan_dataset, bids)
    return run(bids, base / "out", design_config(combine_over=RUN_ONLY))


def _task_of(path: Path) -> str:
    return path.name.split("_task-")[1].split("_")[0]


def test_two_plans_of_one_record_point_at_their_own_plan(two_plan_run: Run) -> None:
    root = two_plan_run.root
    assert two_plan_run.summary.failed == 0, two_plan_run.summary.failures
    record_path = root / "sub-01" / "sub-01_design.json"
    plans = {p["Label"]: p for p in load(record_path)["Plans"]}
    assert list(plans) == [HOLD, REST]  # sorted by label
    assert plans[HOLD]["NKeep"] == 30 * SF
    assert plans[REST]["NKeep"] == 40 * SF  # MedOff rest 40 s, MedOn rest 50 s
    sha = hashlib.sha256(record_path.read_bytes()).hexdigest()
    found = sidecars(root, "01")
    assert len(found) == 2 * 2 * len(DESCS)
    for path in found:
        design = load(path)["Design"]
        plan = plans[f"sub-01_task-{_task_of(path)}_datatype-eeg"]
        assert design["Plan"] == plan["Label"], path.name
        assert design["NKeep"] == plan["NKeep"], path.name
        assert design["SharedOrder"] == plan["SharedOrder"], path.name
        assert design["File"] == "sub-01/sub-01_design.json"
        assert design["Sha256"] == sha


def _rerun_after(source: Run, target: Path, change: Any, toml: str) -> tuple[Run, dict[str, Any]]:
    copy = copy_run(source, target)
    before = {p.name: load(p) for p in sidecars(copy.root, "01")}
    change(copy.bids)
    return run(copy.bids, copy.out, toml), before


def test_a_record_change_reruns_every_unit_of_the_record(two_plan_run: Run, tmp_path: Path) -> None:
    # Ruling 16: only the hold plan changes, but the record (and so Design.Sha256) of the rest
    # units changes too; skipping them would leave a stale Sha256 in their sidecars
    again, before = _rerun_after(
        two_plan_run,
        tmp_path,
        lambda bids: write_recording(bids, "01", "hold", OFF, 30, 77),
        design_config(combine_over=RUN_ONLY),
    )
    assert again.summary.failed == 0, again.summary.failures
    assert again.summary.skipped == 0
    assert again.summary.done == 8  # four pooled units: controls and ssgc
    record = again.root / "sub-01" / "sub-01_design.json"
    sha = hashlib.sha256(record.read_bytes()).hexdigest()
    after = {p.name: load(p) for p in sidecars(again.root, "01")}
    assert set(after) == set(before)
    for name, meta in after.items():
        assert meta["Design"]["Sha256"] == sha, name
        assert meta["Design"]["Sha256"] != before[name]["Design"]["Sha256"], name
        if "task-rest" in name:  # the rest units themselves did not change
            assert meta["TaskKey"] == before[name]["TaskKey"], name


def test_a_record_change_reruns_the_controls_marked_by_the_diagnostics(
    two_plan_dataset: Path, tmp_path: Path
) -> None:
    # without time reversal the diagnostics file marks the controls task as done; it records
    # the Design block as well
    toml = design_config(combine_over=RUN_ONLY, time_reversal=False)
    bids = tmp_path / "bids"
    shutil.copytree(two_plan_dataset, bids)
    first = run(bids, tmp_path / "out", toml)
    assert first.summary.failed == 0, first.summary.failures
    figures = first.root / "sub-01" / "eeg" / "figures"
    rest = figures / "sub-01_task-rest_acq-MedOff_diagnostics.json"
    sidecar = first.root / "sub-01" / "eeg" / "sub-01_task-rest_acq-MedOff_desc-ssgc_conn.json"
    assert load(rest)["design"] == load(sidecar)["Design"]

    write_recording(bids, "01", "hold", OFF, 30, 77)
    again = run(bids, tmp_path / "out", toml)
    assert again.summary.failed == 0, again.summary.failures
    assert (again.summary.done, again.summary.skipped) == (8, 0)
    sha = hashlib.sha256((again.root / "sub-01" / "sub-01_design.json").read_bytes()).hexdigest()
    for path in sorted(figures.glob("*_diagnostics.json")):
        assert load(path)["design"]["Sha256"] == sha, path.name


def test_a_skipped_plan_warns_about_its_earlier_results(two_plan_run: Run, tmp_path: Path) -> None:
    # hold MedOn shrinks to 10 s: the hold plan is skipped; its results of the first run stay
    # (never deleted) and the log names them
    again, before = _rerun_after(
        two_plan_run,
        tmp_path,
        lambda bids: write_recording(bids, "01", "hold", ON, 10, 6),
        design_config(combine_over=RUN_ONLY),
    )
    assert again.summary.failed == 0, again.summary.failures
    plans = {p["Label"]: p for p in load(again.root / "sub-01" / "sub-01_design.json")["Plans"]}
    assert plans[HOLD]["Skipped"].startswith("too little valid data")
    assert plans[REST]["Skipped"] is None
    hold = sorted(name for name in before if "task-hold" in name)
    assert len(hold) == 2 * len(DESCS)
    assert all((again.root / "sub-01" / "eeg" / name).is_file() for name in hold)
    log = (again.summary.run_dir / "dirconn.log").read_text(encoding="utf-8")
    warnings_ = [line for line in log.splitlines() if " WARNING " in line and HOLD in line]
    assert any(all(name in line for name in hold) for line in warnings_), warnings_


# --- a member that cannot be read (Ruling 18) -------------------------------------------------


def _corrupt(bids: Path, sub: str, acq: str) -> None:
    """Truncate the FIF file of a recording, so that reading it fails."""
    (fif,) = (bids / "derivatives" / "roi" / f"sub-{sub}").rglob(f"*acq-{acq}*_eeg.fif")
    fif.write_bytes(fif.read_bytes()[:100])


def test_a_member_that_cannot_be_read_fails_the_run(dataset: Path, tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    shutil.copytree(dataset, bids)
    _corrupt(bids, "02", OFF)
    result = run(bids, tmp_path / "out", design_config())
    summary = result.summary
    assert summary.failed == 1
    assert summary.exit_code == 1
    assert summary.done == 4  # sub-01 is planned and run as usual
    ((label, text),) = summary.failures
    assert label == "sub-02_datatype-eeg:design"
    assert "Traceback" in text
    crash = summary.run_dir / "crash-design-sub-02_datatype-eeg.txt"
    assert crash.is_file()
    assert "Traceback" in crash.read_text(encoding="utf-8")
    (plan,) = load(result.root / "sub-02" / "sub-02_design.json")["Plans"]
    assert plan["Skipped"].startswith("error: ")
    provenance = load(summary.run_dir / "provenance.json")
    assert provenance["tasks"] == {"done": 4, "skipped": 0, "failed": 1}


def test_fail_fast_stops_at_a_member_that_cannot_be_read(dataset: Path, tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    shutil.copytree(dataset, bids)
    _corrupt(bids, "02", OFF)
    result = run(bids, tmp_path / "out", design_config(fail_fast=True))
    summary = result.summary
    assert (summary.done, summary.skipped, summary.failed) == (0, 0, 1)
    assert summary.exit_code == 1
    assert (summary.run_dir / "crash-design-sub-02_datatype-eeg.txt").is_file()
    provenance = load(summary.run_dir / "provenance.json")
    assert provenance["tasks"] == {"done": 0, "skipped": 0, "failed": 1}
    (skipped,) = provenance["design"]["skipped"]
    assert skipped["plan"] == "sub-02_datatype-eeg"
    assert skipped["reason"].startswith("error: ")
    assert provenance["design"]["units"] == []
    log = (summary.run_dir / "dirconn.log").read_text(encoding="utf-8")
    assert "fail_fast" in log
    assert sidecars(result.root, "01") == []  # no task ran
