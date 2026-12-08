"""Tests for the participant-level workflow."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import dirconn
from dirconn.data.timeseries import TimeSeries
from dirconn.io.derivatives import TIME_EDGE_COLUMNS, read_edges, result_task_key, unit_dir
from dirconn.io.netcdf import read_connectivity
from dirconn.io.readers import read_unit
from dirconn.methods.time_reversal import time_reversed_contrast, trgc
from dirconn.workflows import participant
from dirconn.workflows.config import (
    ControlsConfig,
    DesignConfig,
    EstimationConfig,
    ExcludeEntry,
    InputConfig,
    PipelineConfig,
    StatisticsConfig,
    analysis_hash,
    config_hash,
    dump_config,
    load_config,
)
from dirconn.workflows.executor import task_key
from dirconn.workflows.inputs import InputUnit, discover
from dirconn.workflows.log import close_logging, setup_logging
from dirconn.workflows.participant import (
    ConfigMismatchError,
    ControlsTask,
    ParticipantSummary,
    UnitTask,
    _prepared,
    check_existing_config,
    diagnostics_path,
    events_tsv_for,
    plan_tasks,
    run_participant,
)
from dirconn.workflows.provenance import Resources
from dirconn.workflows.steps.control import time_reversal_controls
from dirconn.workflows.steps.estimate import estimate, select_shared_order

# Order 3 is deliberately too low for the fixture; the model-fit warnings are expected.
pytestmark = pytest.mark.filterwarnings("ignore::dirconn.data.exceptions.DirconnWarning")

BASE_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["gc"]
order = 3

[statistics]
n_surrogates = 10
"""

ROI_LABELS = [
    "sub-01_task-move",
    "sub-01_task-rest_run-1",
    "sub-01_task-rest_run-2",
    "sub-02_ses-01_task-rest",
    "sub-02_ses-02_task-move",
]


@pytest.fixture(autouse=True)
def _restore_dirconn_logger() -> Iterator[None]:
    logger = logging.getLogger("dirconn")
    state = (list(logger.handlers), logger.level, logger.propagate)
    yield
    close_logging()
    logger.handlers[:] = state[0]
    logger.setLevel(state[1])
    logger.propagate = state[2]


def _config(tmp: Path, extra: str = "", base: str = BASE_CONFIG) -> PipelineConfig:
    path = tmp / "config.toml"
    path.write_text(base + extra, encoding="utf-8")
    return load_config(path)


def _units(bids: Path, cfg: PipelineConfig) -> list[InputUnit]:
    return discover(
        bids,
        level=cfg.input.level,
        datatypes=cfg.input.datatypes,
        description=cfg.input.description,
    )


@dataclass
class Run:
    bids: Path
    out: Path
    cfg: PipelineConfig
    units: list[InputUnit]
    summary: ParticipantSummary

    @property
    def root(self) -> Path:
        return self.out / "dirconn"

    def provenance(self) -> dict:
        return json.loads((self.summary.run_dir / "provenance.json").read_text(encoding="utf-8"))


def _run(bids: Path, out: Path, cfg: PipelineConfig, *, workers: int = 1) -> Run:
    units = _units(bids, cfg)
    resources = Resources(nprocs=workers, omp_nthreads=1, mem_mb=None, work_dir=out / "work")
    summary = run_participant(
        cfg,
        bids_dir=bids,
        out_dir=out,
        units=units,
        resources=resources,
        argv=["dirconn", str(bids), str(out), "participant"],
        verbosity=1,
    )
    return Run(bids, out, cfg, units, summary)


def _controls_key(unit: InputUnit, cfg: PipelineConfig) -> str:
    return task_key(unit.sha256, analysis_hash(cfg), "controls", dirconn.__version__)


@pytest.fixture(scope="module")
def first_run(bids_tiny: Path, tmp_path_factory: pytest.TempPathFactory) -> Run:
    """One run of the test configuration over the five ROI units (read-only for the tests)."""
    tmp = tmp_path_factory.mktemp("participant")
    bids = tmp / "bids_tiny"
    shutil.copytree(bids_tiny, bids)
    return _run(bids, tmp / "out", _config(tmp))


def test_plan_tasks_keys_labels_and_order(bids_tiny: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg = cfg.model_copy(
        update={"estimation": cfg.estimation.model_copy(update={"methods": ("gc", "pdc")})}
    )
    units = _units(bids_tiny, cfg)
    tasks = plan_tasks(units, cfg)
    assert [t.label for t in tasks] == [
        f"{lab}:{m}" for lab in ROI_LABELS for m in ("controls", "gc", "pdc")
    ]
    assert tasks[0].payload == ControlsTask(units[0])
    assert tasks[0].key == _controls_key(units[0], cfg)
    assert tasks[1].payload == UnitTask(units[0], "gc")
    assert tasks[1].key == task_key(units[0].sha256, analysis_hash(cfg), "gc", dirconn.__version__)
    assert len({t.key for t in tasks}) == len(tasks)


def test_events_tsv_is_found_next_to_the_data_file(bids_tiny: Path) -> None:
    sensor = discover(bids_tiny, level="sensor", datatypes=["eeg"])
    rest = next(u for u in sensor if u.task == "rest")
    events = events_tsv_for(rest)
    assert events is not None and events.is_file()
    assert events.name == "sub-01_task-rest_events.tsv"
    roi = _units(bids_tiny, load_config(None))
    assert events_tsv_for(roi[0]) is None


def test_participant_run_writes_every_output(first_run: Run) -> None:
    summary = first_run.summary
    assert (summary.done, summary.skipped, summary.failed) == (10, 0, 0)
    assert summary.exit_code == 0
    root = first_run.root
    for name in ("dirconn.toml", "dataset_description.json"):
        assert (root / name).is_file(), name
    for name in ("provenance.json", "environment-lock.txt"):
        assert not (root / name).exists(), name
    assert load_config(root / "dirconn.toml") == first_run.cfg

    run_dir = summary.run_dir
    assert run_dir.parent == root / "logs"
    assert run_dir.name.startswith("run-")
    assert (run_dir / "environment-lock.txt").read_text(encoding="utf-8").strip()
    assert (run_dir / "provenance.json").is_file()
    assert load_config(run_dir / "dirconn.toml") == first_run.cfg
    progress = (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(progress) == 10
    assert "run started" in (run_dir / "dirconn.log").read_text(encoding="utf-8")

    for unit in first_run.units:
        directory = unit_dir(root, unit.entities(), unit.datatype)
        stem = unit.label()
        for suffix in ("conn.nc", "conn.json", "edges.tsv"):
            assert (directory / f"{stem}_desc-gc_{suffix}").is_file(), (stem, suffix)
        for suffix in ("conn.nc", "conn.json"):
            assert (directory / f"{stem}_desc-trgc_{suffix}").is_file(), (stem, suffix)
        gc_task = next(t for t in plan_tasks([unit], first_run.cfg) if t.label.endswith(":gc"))
        sidecar = directory / f"{stem}_desc-gc_conn.json"
        assert result_task_key(sidecar) == gc_task.key
        controls = _controls_key(unit, first_run.cfg)
        assert result_task_key(directory / f"{stem}_desc-trgc_conn.json") == controls
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        assert meta["Statistics"] and all(s["NSurrogates"] == 10 for s in meta["Statistics"])
        diag = json.loads(diagnostics_path(root, unit).read_text(encoding="utf-8"))
        assert diag["task_key"] == controls
        assert "valid_fraction" in diag
    diagnostics = sorted(root.rglob("figures/*_diagnostics.json"))
    assert [p.name for p in diagnostics] == [f"{lab}_diagnostics.json" for lab in ROI_LABELS]
    assert len(list((first_run.out / "work").glob("prepared-*.npz"))) == 5


def test_provenance_lists_inputs_and_counts(first_run: Run) -> None:
    prov = first_run.provenance()
    assert set(prov) == {
        "command",
        "started",
        "finished",
        "hostname",
        "platform",
        "python",
        "versions",
        "image",
        "git",
        "inputs",
        "excluded",
        "config_hash",
        "analysis_hash",
        "resources",
        "tasks",
    }
    assert prov["excluded"] == []
    assert prov["command"][0] == "dirconn"
    assert prov["started"] <= prov["finished"]
    assert prov["versions"]["dirconn"] == dirconn.__version__
    assert set(prov["image"]) == {"tag", "revision"}
    assert [i["label"] for i in prov["inputs"]] == ROI_LABELS
    assert prov["inputs"][0]["sha256"] == first_run.units[0].sha256
    assert prov["inputs"][0]["files"] == [f.as_posix() for f in first_run.units[0].files]
    assert prov["config_hash"] == config_hash(first_run.cfg)
    assert prov["analysis_hash"] == analysis_hash(first_run.cfg)
    assert prov["resources"]["nprocs"] == 1
    assert prov["resources"]["work_dir"] == str(first_run.out / "work")
    assert prov["tasks"] == {"done": 10, "skipped": 0, "failed": 0}


def test_second_run_skips_everything(bids_tiny_copy: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    out = tmp_path / "out"
    first = _run(bids_tiny_copy, out, cfg)
    assert first.summary.done == 10
    again = _run(bids_tiny_copy, out, cfg)
    assert again.summary.skipped == 10
    assert again.summary.done == 0
    assert again.summary.run_dir != first.summary.run_dir
    assert again.provenance()["tasks"] == {"done": 0, "skipped": 10, "failed": 0}
    assert first.provenance()["tasks"] == {"done": 10, "skipped": 0, "failed": 0}


def test_rerun_with_different_analysis_is_refused(first_run: Run) -> None:
    other = first_run.cfg.model_copy(
        update={"statistics": first_run.cfg.statistics.model_copy(update={"n_surrogates": 11})}
    )
    before = (first_run.root / "dirconn.toml").read_text(encoding="utf-8")
    runs_before = sorted((first_run.root / "logs").iterdir())
    with pytest.raises(ConfigMismatchError, match="statistics"):
        _run(first_run.bids, first_run.out, other)
    assert (first_run.root / "dirconn.toml").read_text(encoding="utf-8") == before
    assert sorted((first_run.root / "logs").iterdir()) == runs_before


def test_config_mismatch_names_the_parts_that_differ(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    design = DesignConfig(conditions=("MedOff", "MedOn"))
    exclude = (ExcludeEntry(sub="01", task="rest", reason="noisy"),)
    stored = PipelineConfig(design=design)
    dump_config(stored, root / "dirconn.toml")

    def message(cfg: PipelineConfig) -> str:
        with pytest.raises(ConfigMismatchError) as exc:
            check_existing_config(root, cfg)
        text = str(exc.value).removeprefix(str(root / "dirconn.toml"))
        return text.split(". Use")[0]

    other_design = message(
        PipelineConfig(design=design.model_copy(update={"conditions": ("A", "B")}))
    )
    assert "design" in other_design
    assert all(name not in other_design for name in ("statistics", "estimation", "input"))
    no_design = message(PipelineConfig())
    assert "design" in no_design
    statistics = message(
        PipelineConfig(design=design, statistics=StatisticsConfig(n_surrogates=11))
    )
    assert "statistics" in statistics and "design" not in statistics
    excluded = message(PipelineConfig(design=design, input=InputConfig(exclude=exclude)))
    assert "input.exclude" in excluded and "design" not in excluded
    check_existing_config(root, PipelineConfig(design=design))  # the same: no error


def test_rerun_with_different_input_is_refused(first_run: Run) -> None:
    other = first_run.cfg.model_copy(
        update={"input": first_run.cfg.input.model_copy(update={"node_kinds": ("cortical",)})}
    )
    with pytest.raises(ConfigMismatchError, match="input"):
        _run(first_run.bids, first_run.out, other)


def test_rerun_with_different_execution_is_allowed(bids_tiny_copy: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    out = tmp_path / "out"
    _run(bids_tiny_copy, out, cfg)
    stored = (out / "dirconn" / "dirconn.toml").read_text(encoding="utf-8")
    other = cfg.model_copy(
        update={
            "execution": cfg.execution.model_copy(update={"fail_fast": True}),
            "output": cfg.output.model_copy(update={"long_table": False}),
        }
    )
    again = _run(bids_tiny_copy, out, other)
    assert again.summary.skipped == 10
    assert (out / "dirconn" / "dirconn.toml").read_text(encoding="utf-8") == stored
    assert load_config(again.summary.run_dir / "dirconn.toml") == other


# A failing method that is not time reversed: [estimation.gc] also applies to the time reversal
# of gc in the controls task (R6), see test_gc_parameters_apply_to_its_time_reversal.
FAILING_PDC = "\n[estimation.pdc]\norder = 100000\n"


def test_failing_method_is_isolated(bids_tiny_copy: Path, tmp_path: Path) -> None:
    base = BASE_CONFIG.replace('methods = ["gc"]', 'methods = ["pdc"]')
    cfg = _config(tmp_path, FAILING_PDC, base=base)
    run = _run(bids_tiny_copy, tmp_path / "out", cfg)
    assert run.summary.failed == 5
    assert run.summary.done == 5  # the controls tasks
    assert run.summary.exit_code == 1
    assert len(list(run.summary.run_dir.glob("crash-*.txt"))) == 5
    assert not list(run.root.rglob("*desc-pdc*"))
    assert len(list(run.root.rglob("*_desc-trgc_conn.json"))) == 5
    assert len(list(run.root.rglob("figures/*_diagnostics.json"))) == 5
    for name in ("dirconn.toml", "dataset_description.json"):
        assert (run.root / name).is_file(), name
    assert run.provenance()["tasks"] == {"done": 5, "skipped": 0, "failed": 5}


def test_failing_method_leaves_the_other_methods(bids_tiny_copy: Path, tmp_path: Path) -> None:
    base = BASE_CONFIG.replace('methods = ["gc"]', 'methods = ["gc", "pdc"]')
    cfg = _config(tmp_path, FAILING_PDC, base=base)
    run = _run(bids_tiny_copy, tmp_path / "out", cfg)
    assert (run.summary.done, run.summary.failed) == (10, 5)
    assert run.summary.exit_code == 1
    assert not list(run.root.rglob("*desc-pdc*"))
    assert len(list(run.root.rglob("*_desc-gc_conn.json"))) == 5
    assert len(list(run.root.rglob("*_desc-gc_edges.tsv"))) == 5
    assert len(list(run.root.rglob("*_desc-trgc_conn.json"))) == 5
    assert len(list(run.root.rglob("figures/*_diagnostics.json"))) == 5
    assert "run started" in (run.summary.run_dir / "dirconn.log").read_text(encoding="utf-8")


def test_gc_parameters_apply_to_its_time_reversal(bids_tiny_copy: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path, "\n[estimation.gc]\norder = 100000\n")
    units = _units(bids_tiny_copy, cfg)[:1]
    run = _run_units(bids_tiny_copy, tmp_path / "out", cfg, units)
    # the gc task and the controls task (gcrev, trgc) fail; the diagnostics come first
    assert (run.summary.done, run.summary.failed) == (0, 2)
    assert not list(run.root.rglob("*_conn.json"))
    diag = json.loads(diagnostics_path(run.root, units[0]).read_text(encoding="utf-8"))
    assert diag["task_key"] == _controls_key(units[0], cfg)


def test_fail_fast_still_writes_provenance(bids_tiny_copy: Path, tmp_path: Path) -> None:
    base = BASE_CONFIG.replace('methods = ["gc"]', 'methods = ["pdc"]')
    cfg = _config(tmp_path, "\n[execution]\nfail_fast = true\n" + FAILING_PDC, base=base)
    run = _run(bids_tiny_copy, tmp_path / "out", cfg)
    assert (run.summary.done, run.summary.failed) == (1, 1)  # first controls task, then pdc
    assert run.summary.exit_code == 1
    assert run.provenance()["tasks"] == {"done": 1, "skipped": 0, "failed": 1}


def test_workers_two_matches_workers_one(first_run: Run, tmp_path: Path) -> None:
    two = _run(first_run.bids, tmp_path / "out2", first_run.cfg, workers=2)
    assert two.summary.done == 10
    one_tables = sorted(first_run.root.rglob("*_desc-gc_edges.tsv"))
    two_tables = sorted(two.root.rglob("*_desc-gc_edges.tsv"))
    assert [p.name for p in one_tables] == [p.name for p in two_tables]
    assert len(one_tables) == 5
    for a, b in zip(one_tables, two_tables, strict=True):
        ea, eb = read_edges(a), read_edges(b)
        assert list(ea["source"]) == list(eb["source"])
        assert list(ea["band"]) == list(eb["band"])
        np.testing.assert_allclose(ea["value"], eb["value"])
        np.testing.assert_array_equal(ea["p"], eb["p"])


def test_cache_key_changes_with_the_dirconn_version(
    bids_tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    unit = _units(bids_tiny, cfg)[0]
    before = participant._prepare_key(unit, cfg)
    assert participant._prepare_key(unit, cfg) == before
    monkeypatch.setattr(participant, "DIRCONN_VERSION", "999.0.0")
    assert participant._prepare_key(unit, cfg) != before


def test_unreadable_cache_entry_is_recomputed(bids_tiny: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    unit = _units(bids_tiny, cfg)[0]
    work = tmp_path / "work"
    first = _prepared(unit, cfg, work)
    (entry,) = work.glob("prepared-*.npz")
    entry.write_bytes(b"not an npz file")
    again = _prepared(unit, cfg, work)
    np.testing.assert_array_equal(again.data, first.data)
    (entry_after,) = work.glob("prepared-*.npz")
    assert entry_after.read_bytes() != b"not an npz file"


def test_setup_logging_is_idempotent(tmp_path: Path) -> None:
    logger = setup_logging(tmp_path / "a", 1)
    assert logger.name == "dirconn"
    assert logger.level == logging.DEBUG
    assert logger.propagate is False
    n = len(logger.handlers)

    def levels() -> tuple[int, int]:
        (stream,) = [
            h
            for h in logger.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        (file,) = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        return stream.level, file.level

    assert levels() == (logging.INFO, logging.DEBUG)
    assert setup_logging(tmp_path / "a", 2) is logger
    assert len(logger.handlers) == n
    assert levels() == (logging.DEBUG, logging.DEBUG)
    setup_logging(tmp_path / "b", 0)
    assert len(logger.handlers) == n
    assert levels() == (logging.WARNING, logging.DEBUG)
    files = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert [Path(h.baseFilename) for h in files] == [tmp_path / "b" / "dirconn.log"]
    logger.getChild("x").debug("quiet on stderr, kept in the file")
    close_logging()
    assert not [h for h in logger.handlers if getattr(h, "_dirconn_handler", False)]
    text = (tmp_path / "b" / "dirconn.log").read_text(encoding="utf-8")
    assert "DEBUG dirconn.x: quiet on stderr, kept in the file" in text


def test_pipeline_sidecars_record_node_kinds_and_sampling_rate(first_run: Run) -> None:
    for unit in first_run.units:
        ts = _prepared(unit, first_run.cfg, first_run.out / "work")
        kinds = {ch.name: ch.node_kind for ch in ts.channels}
        directory = unit_dir(first_run.root, unit.entities(), unit.datatype)
        for desc in ("gc", "trgc"):
            path = directory / f"{unit.label()}_desc-{desc}_conn.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            assert meta["NodeKinds"] == [kinds[name] for name in meta["NodeLabels"]], path
            assert meta["SamplingFrequency"] == ts.sfreq, path
        assert "direct" in kinds.values()


def test_sidecars_carry_node_regions(pipeline_run: Any) -> None:
    cfg = pipeline_run.cfg
    checked = 0
    for unit in pipeline_run.units:
        raw = read_unit(
            unit.root,
            subject=unit.subject,
            session=unit.session,
            task=unit.task,
            run=unit.run,
            acquisition=unit.acquisition,
            datatype=unit.datatype,
            level=unit.level,
            description=cfg.input.description,
            node_kinds=cfg.input.node_kinds,
        )
        regions = {ch.name: ch.region for ch in raw.channels}
        hemispheres = {ch.name: ch.hemisphere for ch in raw.channels}
        assert any(r is not None for r in regions.values()), unit.label()
        assert any(h is not None for h in hemispheres.values()), unit.label()
        directory = unit_dir(pipeline_run.root, unit.entities(), unit.datatype)
        paths = sorted(directory.glob(f"{unit.label()}_desc-*_conn.json"))
        assert paths, unit.label()
        for path in paths:
            meta = json.loads(path.read_text(encoding="utf-8"))
            assert meta["NodeRegions"] == [regions[n] for n in meta["NodeLabels"]], path
            assert meta["NodeHemispheres"] == [hemispheres[n] for n in meta["NodeLabels"]], path
            assert any(h is not None for h in meta["NodeHemispheres"]), path
            assert "Design" not in meta, path
            checked += 1
    assert checked >= len(pipeline_run.units)


def _var3(seed: int = 0, n_times: int = 4000) -> TimeSeries:
    """Three-channel VAR(2): 0 drives 1 at lag 1, 1 drives 2 at lag 2."""
    rng = np.random.default_rng(seed)
    x = np.zeros((3, n_times + 100))
    e = rng.standard_normal(x.shape)
    for t in range(2, x.shape[1]):
        x[0, t] = 0.5 * x[0, t - 1] - 0.2 * x[0, t - 2] + e[0, t]
        x[1, t] = 0.3 * x[1, t - 1] + 0.4 * x[0, t - 1] + e[1, t]
        x[2, t] = 0.2 * x[2, t - 1] + 0.4 * x[1, t - 2] + e[2, t]
    return TimeSeries.from_array(x[:, 100:], 100.0)


def test_two_layer_trgc_equals_the_trgc_class() -> None:
    ts = _var3()
    cfg = EstimationConfig(order="bic", order_max=8)
    sel = select_shared_order(ts, cfg)
    assert sel is not None
    results = time_reversal_controls(ts, cfg, ControlsConfig(), sel)
    assert [desc for desc, _ in results] == ["gcrev", "trgc"]
    rev, tr = results[0][1], results[1][1]
    assert rev.full.provenance.method == "gc"
    assert {"step": "time_reversed_input"} in rev.full.provenance.history
    assert rev.full.provenance.model_order == sel.order
    assert tr.full.provenance.method == "trgc"
    assert tr.bands == {}
    expected = trgc(ts, order=sel.order).values
    assert np.array_equal(tr.full.values, expected, equal_nan=True)
    assert time_reversal_controls(ts, cfg, ControlsConfig(time_reversal=False), sel) == []


def test_default_controls_write_gcrev_and_trgc(pipeline_run: Any) -> None:
    for unit in pipeline_run.units:
        directory = unit_dir(pipeline_run.root, unit.entities(), unit.datatype)
        controls = _controls_key(unit, pipeline_run.cfg)
        for desc in ("gcrev", "trgc"):
            for suffix in ("conn.nc", "conn.json"):
                path = directory / f"{unit.label()}_desc-{desc}_{suffix}"
                assert path.is_file(), path
            assert result_task_key(directory / f"{unit.label()}_desc-{desc}_conn.json") == controls
        meta = json.loads(
            (directory / f"{unit.label()}_desc-gcrev_conn.json").read_text(encoding="utf-8")
        )
        assert meta["Estimator"] == "gcrev"
        assert (meta["Signed"], meta["Antisymmetric"]) == (False, False)


def _check_forward_fit(root: Path, cfg: PipelineConfig, units: list[InputUnit], work: Path) -> None:
    for unit in units:
        ts = _prepared(unit, cfg, work)
        sel = select_shared_order(ts, cfg.estimation)
        directory = unit_dir(root, unit.entities(), unit.datatype)
        stored = {
            desc: read_connectivity(directory / f"{unit.label()}_desc-{desc}_conn.nc")
            for desc in ("gc", "gcrev", "trgc")
        }
        refit = estimate(ts, "gc", cfg.estimation, sel).full
        assert np.array_equal(refit.values, stored["gc"].values, equal_nan=True), unit.label()
        # so the stored contrast is the contrast of the two stored layers
        contrast = time_reversed_contrast(stored["gc"], stored["gcrev"])
        assert np.array_equal(contrast.values, stored["trgc"].values, equal_nan=True)


def test_reversed_forward_fit_equals_the_method_result(first_run: Run, pipeline_run: Any) -> None:
    assert first_run.cfg.estimation.methods == ("gc",)
    _check_forward_fit(first_run.root, first_run.cfg, first_run.units, first_run.out / "work")
    # with an order selected by BIC
    _check_forward_fit(
        pipeline_run.root, pipeline_run.cfg, pipeline_run.units, pipeline_run.root.parent / "work"
    )


def test_ssgc_time_reversal_only_in_controls(pipeline_run_time_reversal: Any) -> None:
    run = pipeline_run_time_reversal
    cfg = run.cfg
    assert cfg.estimation.methods == ("gc",)
    assert run.summary.failed == 0
    for unit in run.units:
        directory = unit_dir(run.root, unit.entities(), unit.datatype)
        stem = unit.label()
        for desc in ("gcrev", "trgc", "ssgcrev", "ssgctr"):
            for suffix in ("conn.nc", "conn.json", "edges.tsv"):
                assert (directory / f"{stem}_desc-{desc}_{suffix}").is_file(), (stem, desc)
        assert not (directory / f"{stem}_desc-ssgc_conn.json").exists()
        meta = json.loads((directory / f"{stem}_desc-ssgctr_conn.json").read_text("utf-8"))
        assert meta["Signed"] is True and meta["Antisymmetric"] is True
        assert set(meta["Bands"]) == set(cfg.estimation.bands)
        assert result_task_key(directory / f"{stem}_desc-ssgctr_conn.json") == _controls_key(
            unit, cfg
        )
        edges = read_edges(directory / f"{stem}_desc-ssgctr_edges.tsv")
        value = {
            (s, t, b): v
            for s, t, b, v in zip(edges.source, edges.target, edges.band, edges.value, strict=True)
        }
        assert set(edges.band) == set(cfg.estimation.bands)
        for (s, t, b), v in value.items():
            assert value[(t, s, b)] == -v, (stem, s, t, b)
        rev = read_connectivity(directory / f"{stem}_desc-ssgcrev_conn.nc")
        assert rev.provenance.method == "ssgc"
        assert rev.provenance.parameters["check_order_stability"] is False
        assert {"step": "time_reversed_input"} in rev.provenance.history


def test_rerun_skips_the_controls_task_marked_by_the_last_contrast(
    pipeline_run_time_reversal: Any, tmp_path: Path
) -> None:
    run = pipeline_run_time_reversal
    out = tmp_path / "out"
    shutil.copytree(run.root.parent, out)  # the fixture's output stays untouched
    again = _run_units(run.bids, out, run.cfg, run.units)
    assert (again.summary.done, again.summary.skipped, again.summary.failed) == (0, 10, 0)
    # the ssgctr sidecar (last contrast) marks the controls task as done, not trgc's
    unit = run.units[0]
    directory = unit_dir(again.root, unit.entities(), unit.datatype)
    (directory / f"{unit.label()}_desc-ssgctr_conn.json").unlink()
    third = _run_units(run.bids, out, run.cfg, run.units)
    assert (third.summary.done, third.summary.skipped, third.summary.failed) == (1, 9, 0)
    marker = directory / f"{unit.label()}_desc-ssgctr_conn.json"
    assert result_task_key(marker) == _controls_key(unit, run.cfg)


def test_reversed_fit_uses_the_forward_order() -> None:
    # On these data AIC selects order 3 on the record and order 2 on its time reversal.
    ts = _var3(seed=12, n_times=600)
    cfg = EstimationConfig(order="bic", order_max=8, params={"gc": {"order": "aic"}})
    sel = select_shared_order(ts, cfg)
    forward = estimate(ts, "gc", cfg, sel).full
    assert forward.provenance.model_order == 3
    assert forward.provenance.parameters["order"] == "aic"
    results = dict(time_reversal_controls(ts, cfg, ControlsConfig(), sel))
    rev = results["gcrev"].full
    assert rev.provenance.model_order == forward.provenance.model_order
    assert rev.provenance.parameters["order"] == 3
    # the contrast is that of the unchanged forward fit (desc-gc) and the reversed fit
    expected = time_reversed_contrast(forward, rev)
    assert np.array_equal(results["trgc"].full.values, expected.values, equal_nan=True)


def _run_units(bids: Path, out: Path, cfg: PipelineConfig, units: list[InputUnit]) -> Run:
    resources = Resources(nprocs=1, omp_nthreads=1, mem_mb=None, work_dir=out / "work")
    summary = run_participant(
        cfg,
        bids_dir=bids,
        out_dir=out,
        units=units,
        resources=resources,
        argv=["dirconn"],
        verbosity=1,
    )
    return Run(bids, out, cfg, units, summary)


TIME_VARYING_CONFIG = """\
[prepare]
resample_hz = "null"
bad_segments = "ignore"

[estimation]
methods = ["adtf"]
order = 2

[estimation.bands]
beta = [13.0, 30.0]

[estimation.adtf]
n_freqs = 16
fmax = 40.0

[statistics]
n_surrogates = 2
block_seconds = 2.0

[controls]
time_reversal = false
"""


def test_time_varying_method_on_a_continuous_record_is_not_tested(
    bids_tiny_copy: Path, tmp_path: Path
) -> None:
    cfg = _config(tmp_path, base=TIME_VARYING_CONFIG)
    units = _units(bids_tiny_copy, cfg)[:1]
    run = _run_units(bids_tiny_copy, tmp_path / "out", cfg, units)
    assert (run.summary.done, run.summary.failed) == (2, 0)
    (table,) = run.root.rglob("*_desc-adtf_edges.tsv")
    edges = read_edges(table)
    assert list(edges.columns) == list(TIME_EDGE_COLUMNS)
    n_times = edges["time"].nunique()
    assert n_times > 1
    assert len(edges) == 12 * len(edges["band"].unique()) * n_times
    # block shuffling would fit the test on 2 s blocks, another time axis: not tested
    assert edges["p"].isna().all()
    (sidecar,) = run.root.rglob("*_desc-adtf_conn.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["Statistics"] == []
    assert "block shuffling" in meta["StatisticsNote"]


EPOCHED_SENSOR_CONFIG = """\
[input]
level = "sensor"
datatypes = ["eeg"]

[prepare]
resample_hz = "null"

[prepare.lock]
events = ["cue"]
tmin = -0.5
tmax = 1.0

[estimation]
methods = ["gc"]
order = 3

[statistics]
n_surrogates = 5
"""


def test_short_epochs_run_the_controls_task(bids_tiny_copy: Path, tmp_path: Path) -> None:
    cfg = _config(tmp_path, base=EPOCHED_SENSOR_CONFIG)
    units = [u for u in _units(bids_tiny_copy, cfg) if u.task == "rest"]
    assert len(units) == 1
    run = _run_units(bids_tiny_copy, tmp_path / "out", cfg, units)
    assert (run.summary.done, run.summary.failed) == (2, 0)
    diag = json.loads(diagnostics_path(run.root, units[0]).read_text(encoding="utf-8"))
    assert diag["task_key"] == _controls_key(units[0], cfg)
    assert len(list(run.root.rglob("*_desc-trgc_conn.json"))) == 1


def test_time_varying_method_on_epochs_keeps_p_values_per_time_point(
    bids_tiny_copy: Path, tmp_path: Path
) -> None:
    base = EPOCHED_SENSOR_CONFIG.replace('methods = ["gc"]', 'methods = ["wdtf"]').replace(
        "order = 3", "order = 2\n\n[estimation.wdtf]\nwindow = 0.5\nstep = 0.25"
    )
    cfg = _config(tmp_path, base=base)
    units = [u for u in _units(bids_tiny_copy, cfg) if u.task == "rest"]
    run = _run_units(bids_tiny_copy, tmp_path / "out", cfg, units)
    assert run.summary.failed == 0
    (table,) = run.root.rglob("*_desc-wdtf_edges.tsv")
    edges = read_edges(table)
    assert edges["time"].nunique() > 1
    assert edges["p"].notna().all() and edges["p_adj"].notna().all()


SIGNED_CONFIG = """[prepare]
resample_hz = "null"

[estimation]
methods = ["gc", "psi"]
order = 3

[controls]
time_reversal = true

[statistics]
test = "none"
"""


def test_signed_results_keep_their_sign_in_the_edge_tables(
    bids_tiny_copy: Path, tmp_path: Path
) -> None:
    cfg = _config(tmp_path, base=SIGNED_CONFIG)
    units = [u for u in _units(bids_tiny_copy, cfg) if u.label() == "sub-01_task-rest_run-1"]
    run = _run_units(bids_tiny_copy, tmp_path / "out", cfg, units)
    assert run.summary.failed == 0
    for desc, flags in (("trgc", (True, True)), ("psi", (True, True)), ("gc", (False, False))):
        (table,) = run.root.rglob(f"*_desc-{desc}_edges.tsv")
        meta = json.loads(
            table.with_name(table.name.replace("_edges.tsv", "_conn.json")).read_text(
                encoding="utf-8"
            )
        )
        assert (meta["Signed"], meta["Antisymmetric"]) == flags, desc
        edges = read_edges(table)
        value = {
            (s, t, b): v
            for s, t, b, v in zip(edges.source, edges.target, edges.band, edges.value, strict=True)
        }
        if flags[1]:
            assert (edges.value < 0).any(), desc
            for (s, t, b), v in value.items():
                assert value[(t, s, b)] == -v, (desc, s, t, b)
        else:
            assert (edges.value >= 0).all(), desc


def test_a_recording_with_nothing_valid_fails_alone(tmp_path: Path) -> None:
    import mne

    from dirconn import ChannelMeta, TimeSeries, write_roi_bids

    bids = tmp_path / "bids"
    rng = np.random.default_rng(0)
    channels = [ChannelMeta("a", node_kind="cortical"), ChannelMeta("b", node_kind="direct")]
    for task, description in (("rest", "rest"), ("move", "move")):
        ts = TimeSeries.from_array(rng.standard_normal((2, 3000)), 100.0, channels=channels)
        ann = mne.Annotations([1.0], [25.0], [description])
        write_roi_bids(
            ts,
            bids / "derivatives" / "roi",
            subject="01",
            task=task,
            description="DK",
            annotations=ann,
        )
    base = BASE_CONFIG.replace("[prepare]\n", '[prepare]\nkeep_annotations = ["rest"]\n')
    cfg = _config(tmp_path, base=base)
    run = _run(bids, tmp_path / "out", cfg)
    assert run.summary.failed == 2  # both tasks of sub-01_task-move
    assert run.summary.done == 2
    crashes = [p.read_text(encoding="utf-8") for p in run.summary.run_dir.glob("crash-*.txt")]
    assert len(crashes) == 2
    assert all("sub-01_task-move" in c and "no valid sample" in c for c in crashes)
