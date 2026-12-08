"""Participant-level workflow: every task of a run, from reading the inputs to the results.

`run_participant` makes sure the derivatives dataset exists (configuration, dataset description),
opens a run directory below ``logs/`` (log, progress, crash files, lock file, provenance), plans
the tasks, runs them with the idempotent executor and records the run in ``provenance.json``.

Each unit gets one task per method (`run_unit_task`: estimate, test, write ``desc-<method>``)
and one controls task (`run_controls_task`: diagnostics and the time reversal of every method of
``controls.time_reversal_methods``, written as ``desc-<m>rev`` and ``desc-<m>tr``, ``desc-trgc``
for gc), so a failing method task never takes the controls of its unit down with it. A method's
``[estimation.<m>]`` parameters apply to its time reversal too, so parameters that make the
method fail make the controls task fail as well. The sidecar of the last contrast marks the
controls task as done (the diagnostics file when ``controls.time_reversal`` is off). All tasks
of a unit share the prepared series through a cache in the work directory.

With a ``[design]`` section the recordings are first planned into pooled units
(`dirconn.workflows.design.plan_design`, in the main process, before the tasks are planned): one
design record per subject and session (`write_design_record`, a copy of every record in the run
directory's ``design.json``), and the tasks run on the `PooledUnit` of each condition instead of
on the recordings. Without it every recording is a unit of its own.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dirconn.data.result import Connectivity
from dirconn.data.timeseries import TimeSeries
from dirconn.io.annotations import AnnotationSelection
from dirconn.io.derivatives import (
    ResultFiles,
    derivative_root,
    filename,
    unit_dir,
    write_dataset_description,
    write_result,
)
from dirconn.io.readers import read_unit
from dirconn.methods.mvar import OrderSelection
from dirconn.methods.time_reversal import contrast_desc
from dirconn.workflows import executor
from dirconn.workflows._cache import load_timeseries, save_timeseries
from dirconn.workflows.config import (
    DesignConfig,
    ExcludeEntry,
    PipelineConfig,
    analysis_hash,
    config_hash,
    dump_config,
    load_config,
)
from dirconn.workflows.design import (
    DesignPlan,
    DesignPlanningError,
    PooledUnit,
    plan_design,
    pooled_entities,
    pooled_series,
)
from dirconn.workflows.executor import RunSummary, Task, task_key
from dirconn.workflows.inputs import InputUnit
from dirconn.workflows.log import close_logging, setup_logging
from dirconn.workflows.provenance import (
    DIRCONN_VERSION,
    Resources,
    run_provenance,
    write_environment_lock,
)
from dirconn.workflows.steps.control import time_reversal_controls
from dirconn.workflows.steps.diagnose import diagnose
from dirconn.workflows.steps.estimate import build_estimator, estimate, select_shared_order
from dirconn.workflows.steps.prepare import prepare
from dirconn.workflows.steps.test import test_significance, untested_reason

__all__ = [
    "CONTROLS",
    "AnalysisUnit",
    "ConfigMismatchError",
    "ControlsTask",
    "ParticipantSummary",
    "UnitTask",
    "check_existing_config",
    "design_record_path",
    "diagnostics_path",
    "events_tsv_for",
    "plan_tasks",
    "run_controls_task",
    "run_participant",
    "run_unit_task",
    "write_design_record",
]

_log = logging.getLogger("dirconn.workflows.participant")

CONFIG_FILE = "dirconn.toml"
#: Name of the per-unit controls task in task keys and labels.
CONTROLS = "controls"
#: Name of the copy of the run's design records in the run directory.
DESIGN_COPY = "design.json"

#: What a task runs on: one recording, or the pooled recordings of one condition of a design.
AnalysisUnit = InputUnit | PooledUnit


class ConfigMismatchError(RuntimeError):
    """Raised when an output directory already holds results of a different analysis."""


@dataclass(frozen=True)
class UnitTask:
    """Payload of a method task.

    Parameters
    ----------
    unit : InputUnit or PooledUnit
        The recording, or the pooled unit of a design condition.
    method : str
        Registry name of the estimator.
    """

    unit: AnalysisUnit
    method: str


@dataclass(frozen=True)
class ControlsTask:
    """Payload of the controls task of a unit (diagnostics and time-reversal controls).

    Parameters
    ----------
    unit : InputUnit or PooledUnit
        The recording, or the pooled unit of a design condition.
    """

    unit: AnalysisUnit


@dataclass(frozen=True)
class ParticipantSummary(RunSummary):
    """`RunSummary` of a participant run, plus where the run recorded itself.

    Parameters
    ----------
    run_dir : Path
        The run directory ``<dataset>/logs/run-<YYYYmmddTHHMMSS>-<pid>[-<n>]`` (start time in
        UTC; ``-<n>`` only when a run of the same process started in the same second) with
        ``dirconn.log``, ``progress.jsonl``, crash files, ``environment-lock.txt``, the run's
        effective ``dirconn.toml`` and ``provenance.json``.
    """

    run_dir: Path


def _error_text(exc: ValueError) -> str:
    """One line per problem of a failed configuration load, joined with ``"; "``."""
    errors = getattr(exc, "errors", None)
    if callable(errors):  # pydantic ValidationError
        return "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in errors()
        )
    return str(exc)


def check_existing_config(root: Path, cfg: PipelineConfig) -> None:
    """Refuse to add results of a different analysis to an existing derivatives dataset.

    Parameters
    ----------
    root : Path
        Derivatives dataset root.
    cfg : PipelineConfig
        Configuration of the new run.

    Raises
    ------
    ConfigMismatchError
        If ``root/dirconn.toml`` is not a valid configuration, or differs from ``cfg`` in any
        section that enters ``analysis_hash`` (``prepare``, ``estimation``, ``statistics``,
        ``controls``, ``design``, ``input.exclude``) or in the rest of ``input``; the message
        names each part that differs. Differences in ``output`` or ``execution`` are allowed.
    """
    path = Path(root) / CONFIG_FILE
    if not path.is_file():
        return
    try:
        stored = load_config(path)
    except ValueError as exc:  # TOML syntax and pydantic validation errors
        raise ConfigMismatchError(
            f"{path} is not a valid dirconn configuration ({_error_text(exc)}), so this run "
            "cannot be checked against the results there. Repair the file or use a new output "
            "directory."
        ) from exc
    old, new = stored.model_dump(mode="json"), cfg.model_dump(mode="json")
    differ = [
        name
        for name in ("prepare", "estimation", "statistics", "controls", "design")
        if old[name] != new[name]
    ]
    old_input, new_input = dict(old["input"]), dict(new["input"])
    if old_input.pop("exclude") != new_input.pop("exclude"):
        differ.append("input.exclude")
    if old_input != new_input:
        differ.append("input")
    if differ:
        raise ConfigMismatchError(
            f"{path} was written by a run with a different configuration of "
            f"{', '.join(differ)}. Use a new output directory, or run again with the "
            f"configuration stored in {path}."
        )


def plan_tasks(units: Sequence[AnalysisUnit], cfg: PipelineConfig) -> list[Task]:
    """Return the controls task and one task per method for every unit.

    Parameters
    ----------
    units : sequence of InputUnit or PooledUnit
        Inputs, in discovery order, or the pooled units of a design.
    cfg : PipelineConfig
        Supplies the methods (in configuration order) and the analysis hash.

    Returns
    -------
    list of Task
        Units in the given order; per unit the controls task, then the methods in
        configuration order. A method task has the key
        ``task_key(unit.sha256, analysis_hash(cfg), method, dirconn.__version__)``, the label
        ``"<unit label>:<method>"`` and a `UnitTask` payload; the controls task the same with
        ``"controls"`` in place of the method and a `ControlsTask` payload.
    """
    digest = analysis_hash(cfg)
    tasks: list[Task] = []
    for unit in units:
        tasks.append(
            Task(
                key=task_key(unit.sha256, digest, CONTROLS, DIRCONN_VERSION),
                label=f"{unit.label()}:{CONTROLS}",
                payload=ControlsTask(unit),
            )
        )
        tasks.extend(
            Task(
                key=task_key(unit.sha256, digest, method, DIRCONN_VERSION),
                label=f"{unit.label()}:{method}",
                payload=UnitTask(unit, method),
            )
            for method in cfg.estimation.methods
        )
    return tasks


def events_tsv_for(unit: InputUnit) -> Path | None:
    """Return the ``_events.tsv`` file next to the unit's data file, or ``None`` when absent.

    The name is that of the data file with its trailing ``_<suffix>.<ext>`` replaced by
    ``_events.tsv``.
    """
    data_file = Path(unit.files[0])
    base, _, _ = data_file.stem.rpartition("_")
    if not base:
        return None
    events = data_file.with_name(f"{base}_events.tsv")
    return events if events.is_file() else None


def diagnostics_path(root: Path, unit: AnalysisUnit) -> Path:
    """Return ``<unit dir>/figures/<label>_diagnostics.json`` of ``unit`` below ``root``."""
    figures = unit_dir(root, unit.entities(), unit.datatype) / "figures"
    return figures / f"{unit.label()}_diagnostics.json"


def _file_sha256(path: Path | None) -> str | None:
    return None if path is None else hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_key(unit: InputUnit, cfg: PipelineConfig) -> str:
    """Cache key of the prepared series: the unit's content and everything that shapes it."""
    material = {
        "prepare": cfg.prepare.model_dump(mode="json"),
        "node_kinds": list(cfg.input.node_kinds),
        "version": DIRCONN_VERSION,
        "events": _file_sha256(events_tsv_for(unit)),
    }
    prepare_hash = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    return hashlib.sha256((unit.sha256 + prepare_hash).encode()).hexdigest()[:16]


def _replace(source: Path, target: Path) -> None:
    """Move ``source`` onto ``target``; if another process holds ``target``, keep theirs."""
    try:
        os.replace(source, target)
    except PermissionError:
        if not target.exists():
            raise
        source.unlink(missing_ok=True)


def _write_atomic(path: Path, text: str, *, newline: str | None = None) -> None:
    """Write ``text`` to a temporary file next to ``path`` and move it into place.

    ``newline`` is passed to `Path.write_text`: ``None`` writes the platform's line ending, a
    fixed line ending gives the same bytes on every platform.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline=newline)
    _replace(tmp, path)


def design_record_path(root: Path, subject: str, session: str | None) -> Path:
    """Return ``root/sub-XX[/ses-YY]/sub-XX[_ses-YY]_design.json``, the design record."""
    path = Path(root) / f"sub-{subject}"
    name = f"sub-{subject}"
    if session:
        path = path / f"ses-{session}"
        name = f"{name}_ses-{session}"
    return path / f"{name}_design.json"


def _design_record_text(
    plans: Sequence[DesignPlan], analysis_hash: str, excluded: Sequence[ExcludeEntry]
) -> str:
    record = {
        "AnalysisHash": analysis_hash,
        "DirconnVersion": DIRCONN_VERSION,
        "Excluded": sorted(
            ({"Label": e.label(), "Reason": e.reason} for e in excluded),
            key=lambda item: (item["Label"], item["Reason"]),
        ),
        "Plans": [plan.to_dict() for plan in sorted(plans, key=lambda p: p.label)],
    }
    return json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_design_record(
    root: Path,
    plans: Sequence[DesignPlan],
    analysis_hash: str,
    excluded: Sequence[ExcludeEntry] = (),
) -> tuple[Path, str]:
    """Write the design record of one subject and session.

    Parameters
    ----------
    root : Path
        Derivatives dataset root.
    plans : sequence of DesignPlan
        Every plan of the subject and session, skipped ones included.
    analysis_hash : str
        ``analysis_hash`` of the run's configuration.
    excluded : sequence of ExcludeEntry
        The ``input.exclude`` entries of this subject and session.

    Returns
    -------
    path : Path
        The record, `design_record_path`.
    sha256 : str
        Digest of the record's bytes (the ``Design.Sha256`` of the result sidecars).

    Raises
    ------
    ValueError
        If ``plans`` is empty or its plans belong to different subjects or sessions.

    Notes
    -----
    The record is ``{"AnalysisHash", "DirconnVersion", "Excluded", "Plans"}``: ``Excluded``
    the ``{"Label", "Reason"}`` of every entry of ``excluded`` (``[]`` when none), the plans
    (`DesignPlan.to_dict`), both sorted by their label, written as JSON with sorted keys, an
    indent of 2 and LF line endings, without a time stamp: the same plans and exclusions give
    the same bytes. It is written atomically every time, also when unchanged.
    """
    keys = {(plan.subject, plan.session) for plan in plans}
    if len(keys) != 1:
        raise ValueError(
            f"A design record holds the plans of one subject and session, got {sorted(keys)}."
        )
    ((subject, session),) = keys
    text = _design_record_text(plans, analysis_hash, excluded)
    path = design_record_path(root, subject, session)
    _write_atomic(path, text, newline="\n")
    return path, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prepared(unit: InputUnit, cfg: PipelineConfig, work_dir: Path) -> TimeSeries:
    """Read and prepare ``unit``, or load the cached result of an earlier task.

    A cache entry that cannot be loaded is deleted and recomputed.
    """
    work_dir = Path(work_dir)
    cached = work_dir / f"prepared-{_prepare_key(unit, cfg)}.npz"
    sidecar = cached.with_suffix(".json")
    if cached.is_file() and sidecar.is_file():
        try:
            return load_timeseries(cached)
        except Exception:
            _log.warning("discarding unreadable cache entry %s", cached, exc_info=True)
            cached.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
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
        annotations=(
            None
            if cfg.prepare.bad_segments == "ignore"
            else AnnotationSelection(
                keep=cfg.prepare.keep_annotations, bad=cfg.prepare.bad_annotations
            )
        ),
    )
    ts = prepare(raw, cfg.prepare, events_tsv=events_tsv_for(unit))
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = work_dir / f"{cached.stem}-{os.getpid()}-tmp.npz"
    save_timeseries(ts, tmp)
    # The sidecar goes first: a cache entry counts once its .npz exists.
    _replace(tmp.with_suffix(".json"), sidecar)
    _replace(tmp, cached)
    return ts


def _series(unit: AnalysisUnit, cfg: PipelineConfig, work_dir: Path) -> TimeSeries:
    """Return the prepared series of a unit; a pooled unit concatenates its prepared members."""
    if isinstance(unit, PooledUnit):
        return pooled_series(unit, lambda member: _prepared(member, cfg, work_dir))
    return _prepared(unit, cfg, work_dir)


def _selection(unit: AnalysisUnit, ts: TimeSeries, cfg: PipelineConfig) -> OrderSelection | None:
    """Return the order selection of a unit: selected on ``ts``, the design's when pooled."""
    if isinstance(unit, PooledUnit):
        return unit.selection
    return select_shared_order(ts, cfg.estimation)


def _unit_design(unit: AnalysisUnit) -> dict[str, Any] | None:
    """Return the ``Design`` block of a unit's files, ``None`` when there is none.

    A recording has none, nor does a pooled unit whose design record was not written.
    """
    if isinstance(unit, PooledUnit):
        return dict(unit.design) or None
    return None


def _write(
    root: Path,
    unit: AnalysisUnit,
    task: Task,
    cfg: PipelineConfig,
    bids_dir: Path,
    *,
    ts: TimeSeries,
    desc: str,
    conn: Connectivity,
    bands: Mapping[str, Connectivity],
    tests: Sequence[Any],
    statistics_note: str | None = None,
) -> ResultFiles:
    """Write one result; node metadata and sampling rate come from the prepared series ``ts``.

    The node kinds, regions and hemispheres are looked up by name in the order of
    ``conn.source``; they are omitted when a node is not a channel of ``ts``. A pooled unit's
    sidecar gets its ``Design`` block.
    """
    by_name = {ch.name: ch for ch in ts.channels}
    nodes = [by_name[name] for name in conn.source] if set(conn.source) <= set(by_name) else None
    return write_result(
        root,
        unit.entities(),
        unit.datatype,
        desc=desc,
        conn=conn,
        bands=bands,
        tests=tests,
        sources=unit.files,
        bids_dir=Path(bids_dir),
        task_key=task.key,
        long_table=cfg.output.long_table,
        node_kinds=None if nodes is None else [ch.node_kind for ch in nodes],
        sfreq=ts.sfreq,
        statistics_note=statistics_note,
        node_regions=None if nodes is None else [ch.region for ch in nodes],
        node_hemispheres=None if nodes is None else [ch.hemisphere for ch in nodes],
        design=_unit_design(unit),
    )


def run_controls_task(
    task: Task,
    *,
    cfg: PipelineConfig,
    bids_dir: Path,
    out_dir: Path,
    work_dir: Path,
) -> Path:
    """Run the controls task of a unit: diagnostics and the time-reversal controls.

    Parameters
    ----------
    task : Task
        A controls task of `plan_tasks`; its payload is a `ControlsTask`.
    cfg : PipelineConfig
        Run configuration.
    bids_dir : Path
        BIDS root; the sources in the sidecars are relative to it.
    out_dir : Path
        Output directory; results go to ``derivative_root(out_dir)``.
    work_dir : Path
        Holds the prepared-series cache.

    Returns
    -------
    Path
        The diagnostics file (`diagnostics_path`), which records the task key as ``task_key``.

    Notes
    -----
    The diagnostics are written first. With ``controls.time_reversal``, then, for every method
    ``m`` of ``controls.time_reversal_methods`` in configuration order
    (`dirconn.workflows.steps.control.time_reversal_controls`): ``desc-<m>rev``, the fit on the
    time-reversed record at the record's shared order, and ``desc-<m>tr`` (``desc-trgc`` for
    gc), the time-reversed contrast, reduced to the bands for a frequency-resolved method;
    neither is tested. The sidecar ``TaskKey`` of the last contrast written marks the task as
    done; without ``controls.time_reversal`` the diagnostics file does. For a pooled unit the
    diagnostics file also records the unit's ``Design`` block as ``design``.
    """
    payload: ControlsTask = task.payload
    unit = payload.unit
    root = derivative_root(out_dir)
    ts = _series(unit, cfg, work_dir)
    selection = _selection(unit, ts, cfg)
    record = diagnose(ts, cfg).to_dict()
    record["order_selection"] = None if selection is None else selection.to_dict()
    record["task_key"] = task.key
    if isinstance(unit, PooledUnit):
        # the sidecars' Design block: without time reversal this file marks the task as done
        record["design"] = _unit_design(unit)
    path = diagnostics_path(root, unit)
    _write_atomic(path, json.dumps(record, indent=2) + "\n")
    for desc, est in time_reversal_controls(ts, cfg.estimation, cfg.controls, selection):
        _write(
            root,
            unit,
            task,
            cfg,
            bids_dir,
            ts=ts,
            desc=desc,
            conn=est.full,
            bands=est.bands,
            tests=(),
        )
    return path


def run_unit_task(
    task: Task,
    *,
    cfg: PipelineConfig,
    bids_dir: Path,
    out_dir: Path,
    work_dir: Path,
    seed: int,
) -> ResultFiles:
    """Run one ``(unit, method)`` task: estimate, test and write ``desc-<method>``.

    Parameters
    ----------
    task : Task
        A method task of `plan_tasks`; its payload is a `UnitTask`.
    cfg : PipelineConfig
        Run configuration.
    bids_dir : Path
        BIDS root; the sources in the sidecars are relative to it.
    out_dir : Path
        Output directory; results go to ``derivative_root(out_dir)``.
    work_dir : Path
        Holds the prepared-series cache ``prepared-<hash>.npz``, shared by the tasks of a unit.
    seed : int
        Run seed; the test of this task uses ``seed + int(task.key[:8], 16) % 10**6``.

    Returns
    -------
    ResultFiles
        Files of the method's result; the sidecar carries the task key.
    """
    payload: UnitTask = task.payload
    unit, method = payload.unit, payload.method
    ts = _series(unit, cfg, work_dir)
    # one order for every method of the record, and for the surrogates of its test (a pooled
    # unit has the order shared by the conditions of its design)
    selection = _selection(unit, ts, cfg)
    order = None if selection is None else selection.order
    est = estimate(ts, method, cfg.estimation, selection)
    estimator = build_estimator(method, cfg.estimation, ts, order)
    tests = test_significance(
        ts, estimator, est, cfg.statistics, seed=seed + int(task.key[:8], 16) % 10**6
    )
    return _write(
        derivative_root(out_dir),
        unit,
        task,
        cfg,
        bids_dir,
        ts=ts,
        desc=method,
        conn=est.full,
        bands=est.bands,
        tests=tests,
        statistics_note=untested_reason(ts, est, cfg.statistics),
    )


def _run_task(
    task: Task,
    *,
    cfg: PipelineConfig,
    bids_dir: Path,
    out_dir: Path,
    work_dir: Path,
    seed: int,
) -> None:
    """Executor entry point (module level, so loky can pickle it with `functools.partial`)."""
    if isinstance(task.payload, ControlsTask):
        run_controls_task(task, cfg=cfg, bids_dir=bids_dir, out_dir=out_dir, work_dir=work_dir)
    else:
        run_unit_task(
            task, cfg=cfg, bids_dir=bids_dir, out_dir=out_dir, work_dir=work_dir, seed=seed
        )


def _sidecar(root: Path, unit: AnalysisUnit, desc: str) -> Path:
    entities = unit.entities()
    name = filename(entities, desc=desc, suffix="conn", ext=".json")
    return unit_dir(root, entities, unit.datatype) / name


def _marks_done(path: Path, task: Task, key_field: str, design_field: str) -> bool:
    """Whether the JSON file ``path`` marks ``task`` as done.

    It must carry the task's key under ``key_field`` and, for a pooled unit, the unit's current
    ``Design`` block under ``design_field``.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get(key_field) != task.key:
        return False
    unit = task.payload.unit
    return not isinstance(unit, PooledUnit) or data.get(design_field) == _unit_design(unit)


def _is_done(root: Path, cfg: PipelineConfig, task: Task) -> bool:
    """Whether the file written last by ``task`` carries its key.

    For a pooled unit the file must also carry the unit's current ``Design`` block: the design
    record of its subject and session (and so ``Design.Sha256``) changes when any plan of the
    record changes, also when the unit's own recordings do not (Ruling 16).
    """
    payload = task.payload
    if isinstance(payload, ControlsTask):
        if cfg.controls.time_reversal:
            last = contrast_desc(cfg.controls.time_reversal_methods[-1])
            return _marks_done(_sidecar(root, payload.unit, last), task, "TaskKey", "Design")
        return _marks_done(diagnostics_path(root, payload.unit), task, "task_key", "design")
    return _marks_done(_sidecar(root, payload.unit, payload.method), task, "TaskKey", "Design")


def _container() -> dict[str, str | None] | None:
    tag = os.environ.get("DIRCONN_IMAGE_TAG")
    if not tag:
        return None
    return {"Type": "docker", "Tag": tag, "Revision": os.environ.get("DIRCONN_BUILD_REVISION")}


def _ensure_dataset_files(root: Path, cfg: PipelineConfig) -> None:
    """Write ``dirconn.toml`` and ``dataset_description.json`` when absent, atomically."""
    pid = os.getpid()
    config = root / CONFIG_FILE
    if not config.exists():
        tmp = root / f".{CONFIG_FILE}.{pid}.tmp"
        dump_config(cfg, tmp)
        _replace(tmp, config)
    description = root / "dataset_description.json"
    if not description.exists():
        tmp_dir = root / f".dataset_description.{pid}.tmp"
        write_dataset_description(tmp_dir, version=DIRCONN_VERSION, container=_container())
        _replace(tmp_dir / description.name, description)
        tmp_dir.rmdir()


def _make_run_dir(root: Path, started: datetime) -> Path:
    """Create ``root/logs/run-<YYYYmmddTHHMMSS>-<pid>``, with ``-<n>`` appended if taken."""
    base = f"run-{started.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        run_dir = logs / (base if n == 1 else f"{base}-{n}")
        try:
            run_dir.mkdir()
        except FileExistsError:
            n += 1
            continue
        return run_dir


def _write_design_crash(run_dir: Path, plan: str, reason: str, text: str) -> tuple[str, str]:
    """Write ``crash-design-<plan>.txt`` and return the failure ``(label, traceback)``."""
    label = f"{plan}:design"
    (run_dir / f"crash-design-{plan}.txt").write_text(
        f"{label}\n{reason}\n\n{text}", encoding="utf-8"
    )
    return label, text


def _earlier_results(
    root: Path, plan: DesignPlan, units: Mapping[str, InputUnit], design: DesignConfig
) -> list[Path]:
    """Return the sidecars of the pooled units of ``plan`` that an earlier run left in ``root``."""
    labels = [m.label for c in plan.conditions for m in c.members]
    labels += [d["label"] for c in plan.conditions for d in c.dropped]
    member = next((units[label] for label in labels if label in units), None)
    if member is None:
        return []
    pooled_away = {design.condition_entity, *design.combine_over}
    group = {k: v for k, v in member.entities().items() if k not in pooled_away}
    found: list[Path] = []
    for condition in design.conditions:
        entities = pooled_entities(group, design, condition)
        pattern = filename(entities, desc="*", suffix="conn", ext=".json")
        found.extend(sorted(unit_dir(root, entities, member.datatype).glob(pattern)))
    return found


def _apply_design(
    units: Sequence[InputUnit],
    cfg: PipelineConfig,
    root: Path,
    run_dir: Path,
    work_dir: Path,
) -> tuple[list[PooledUnit], dict[str, Any], tuple[tuple[str, str], ...]]:
    """Plan the design, write its records and return the pooled units and the run's design info.

    The members are prepared into the prepared-series cache of ``work_dir``, which the tasks
    reuse. One record per subject and session goes to `design_record_path` (skipped plans
    included), a copy of all of them to ``run_dir/design.json`` (``{path relative to root:
    record}``). Each pooled unit gets its sidecar ``Design`` block. A plan skipped with an
    ``"error: "`` reason leaves ``crash-design-<plan label>.txt`` in ``run_dir``. A skipped plan
    whose pooled units have sidecars from an earlier run is logged as a warning naming them;
    they are left in place.

    Returns
    -------
    units : list of PooledUnit
        The pooled units, in the order of `plan_design`, with ``design`` filled.
    info : dict
        ``{"records": [...], "skipped": [{"plan", "reason"}, ...], "ignored": [...], "units":
        [{"Label", "Plan", "Sha256", "Members"}, ...]}`` for the run provenance: record paths
        relative to ``root`` (sorted), the skipped plans (sorted by label), the recordings
        outside the design, and the pooled units (sorted by label) with their plan, digest and
        the labels of the recordings they concatenate (discovery order).
    failures : tuple of (str, str)
        ``("<plan label>:design", traceback text)`` of every plan skipped with an error.

    Raises
    ------
    DesignPlanningError
        With ``execution.fail_fast``, from `plan_design`; nothing is written then.
    """
    design = cfg.design
    if design is None:
        raise ValueError("_apply_design needs a [design] section in the configuration.")
    result = plan_design(units, cfg, prepared=lambda unit: _prepared(unit, cfg, work_dir))
    digest = analysis_hash(cfg)

    by_record: dict[tuple[str, str], list[DesignPlan]] = {}
    for plan in result.plans:
        by_record.setdefault((plan.subject, plan.session or ""), []).append(plan)
    written: dict[str, tuple[str, str]] = {}  # plan label -> (record path, sha256)
    copies: dict[str, Any] = {}
    for key in sorted(by_record):
        subject, session = key
        excluded = [e for e in cfg.input.exclude if e.sub == subject and (e.ses or "") == session]
        path, sha = write_design_record(root, by_record[key], digest, excluded)
        rel = path.relative_to(root).as_posix()
        copies[rel] = json.loads(path.read_text(encoding="utf-8"))
        for plan in by_record[key]:
            written[plan.label] = (rel, sha)
    _write_atomic(run_dir / DESIGN_COPY, json.dumps(copies, sort_keys=True, indent=2) + "\n")

    plan_of = {
        member.label: plan
        for plan in result.plans
        for condition in plan.conditions
        for member in condition.members
    }
    pooled = []
    for unit in result.units:
        plan = plan_of[unit.members[0].label()]
        rel, sha = written[plan.label]
        block = {
            "Conditions": list(design.conditions),
            "Condition": unit.condition,
            "Plan": plan.label,
            "File": rel,
            "Sha256": sha,
            "SharedOrder": int(unit.shared_order),
            "NKeep": int(unit.n_keep),
        }
        pooled.append(dataclasses.replace(unit, design=block))

    skipped = sorted(
        ({"plan": p.label, "reason": p.skipped} for p in result.plans if p.skipped is not None),
        key=lambda item: item["plan"],
    )
    reasons = {item["plan"]: item["reason"] for item in skipped}
    failures = tuple(
        _write_design_crash(run_dir, label, reasons[label], text) for label, text in result.errors
    )
    by_label = {unit.label(): unit for unit in units}
    for plan in result.plans:
        if plan.skipped is None:
            continue
        earlier = _earlier_results(root, plan, by_label, design)
        if earlier:
            _log.warning(
                "design %s skipped (%s), but %d result(s) of its pooled units from an earlier "
                "run are in place; their Design.Sha256 no longer matches the design record %s. "
                "They are left untouched: %s",
                plan.label,
                plan.skipped,
                len(earlier),
                written[plan.label][0],
                ", ".join(path.relative_to(root).as_posix() for path in earlier),
            )
    _log.info(
        "design: %d group(s) planned, %d skipped, %d recording(s) outside the design, "
        "%d record(s) written",
        len(result.plans) - len(skipped),
        len(skipped),
        len(result.ignored),
        len(copies),
    )
    info = {
        "records": sorted(copies),
        "skipped": skipped,
        "ignored": [dict(item) for item in result.ignored],
        "units": sorted(
            (
                {
                    "Label": unit.label(),
                    "Plan": unit.design["Plan"],
                    "Sha256": unit.sha256,
                    "Members": [member.label() for member in unit.members],
                }
                for unit in pooled
            ),
            key=lambda item: item["Label"],
        ),
    }
    return pooled, info, failures


def _run_tasks(
    units: Sequence[AnalysisUnit],
    cfg: PipelineConfig,
    bids_dir: Path,
    out_dir: Path,
    root: Path,
    run_dir: Path,
    resources: Resources,
) -> RunSummary:
    """Plan the tasks of ``units`` and run them; a fail_fast stop returns the partial summary."""
    tasks = plan_tasks(units, cfg)
    _log.info(
        "run started: dirconn %s, %d units, %d tasks, %d worker(s), output %s, run dir %s",
        DIRCONN_VERSION,
        len(units),
        len(tasks),
        resources.nprocs,
        root,
        run_dir,
    )
    fn = functools.partial(
        _run_task,
        cfg=cfg,
        bids_dir=Path(bids_dir),
        out_dir=Path(out_dir),
        work_dir=Path(resources.work_dir),
        seed=cfg.execution.seed,
    )
    try:
        return executor.run(
            tasks,
            fn,
            workers=resources.nprocs,
            fail_fast=cfg.execution.fail_fast,
            log_dir=run_dir,
            is_done=lambda t: _is_done(root, cfg, t),
        )
    except RuntimeError as exc:
        partial = getattr(exc, "summary", None)
        if not isinstance(partial, RunSummary):
            raise
        _log.error("%s", exc)
        return partial


def run_participant(
    cfg: PipelineConfig,
    *,
    bids_dir: Path,
    out_dir: Path,
    units: Sequence[InputUnit],
    resources: Resources,
    argv: Sequence[str],
    verbosity: int,
) -> ParticipantSummary:
    """Run the participant level over ``units`` and write the derivatives dataset.

    Parameters
    ----------
    cfg : PipelineConfig
        Run configuration.
    bids_dir : Path
        BIDS root of the inputs.
    out_dir : Path
        Output directory; the dataset is ``out_dir/dirconn``.
    units : sequence of InputUnit
        Inputs (from `dirconn.workflows.inputs.discover`). With ``cfg.design`` they must hold
        every recording of each subject and session they include: a partial list would pool
        fewer recordings into the same pooled files (the CLI refuses task, acquisition and run
        filters for this reason).
    resources : Resources
        ``nprocs`` worker processes; ``work_dir`` holds the prepared-series cache.
    argv : sequence of str
        Command line, recorded in the provenance.
    verbosity : int
        Level of the stderr log, see `dirconn.workflows.log.setup_logging`.

    Returns
    -------
    ParticipantSummary
        Task counts and the run directory. Tasks whose last file already carries their key (and,
        on a pooled unit, the unit's current ``Design`` block) are skipped; failed tasks leave a
        crash file in the run directory. A design plan skipped with an ``"error: "`` reason
        counts as one failed task, labelled ``"<plan label>:design"``, with the crash file
        ``crash-design-<plan label>.txt``. With ``execution.fail_fast`` the counts cover the
        tasks run before the stop.

    Raises
    ------
    ConfigMismatchError
        If the dataset holds results of a different analysis or input configuration
        (`check_existing_config`); nothing is written then.

    Notes
    -----
    ``dirconn.toml`` and ``dataset_description.json`` are written only when absent. Every run
    gets its own directory below ``logs/`` (see `ParticipantSummary`). The log handlers are
    removed when the function returns.

    With ``cfg.design`` the recordings are planned into pooled units first
    (`dirconn.workflows.design.plan_design`, in this process, preparing every member into the
    cache of ``resources.work_dir``); the design record of each subject and session is written
    (`write_design_record`), copied to the run directory's ``design.json`` and recorded under
    ``design`` in ``provenance.json`` with the skipped plans, the recordings outside the
    design and the recordings of each pooled unit; the tasks then run on the pooled units. A
    change of a design record reruns every pooled unit of that record. With
    ``execution.fail_fast`` an error of the planning stops the run before any task and before
    any record is written, like a failed task stops the executor: the error is logged, its
    crash file and ``provenance.json`` are written, and the summary counts one failed task.
    """
    started = datetime.now(timezone.utc)
    root = derivative_root(out_dir)
    check_existing_config(root, cfg)

    root.mkdir(parents=True, exist_ok=True)
    run_dir = _make_run_dir(root, started)
    setup_logging(run_dir, verbosity)
    try:
        Path(resources.work_dir).mkdir(parents=True, exist_ok=True)
        _ensure_dataset_files(root, cfg)
        write_environment_lock(run_dir)
        # execution/output may differ between runs; each run records its own configuration.
        dump_config(cfg, run_dir / CONFIG_FILE)

        run_units: Sequence[AnalysisUnit] = units
        design: dict[str, Any] | None = None
        design_failures: tuple[tuple[str, str], ...] = ()
        stopped: RunSummary | None = None
        if cfg.design is not None:
            try:
                run_units, design, design_failures = _apply_design(
                    units, cfg, root, run_dir, Path(resources.work_dir)
                )
            except DesignPlanningError as exc:
                # execution.fail_fast: stop like the executor after a failed task
                failure = _write_design_crash(run_dir, exc.plan, exc.reason, exc.traceback)
                _log.error("design %s failed; stopping (fail_fast): %s", exc.plan, exc.reason)
                stopped = RunSummary(0, 0, 1, (failure,))
                design = {
                    "records": [],
                    "skipped": [{"plan": exc.plan, "reason": exc.reason}],
                    "ignored": exc.ignored,
                    "units": [],
                }
        if stopped is not None:
            summary = stopped
        else:
            summary = _run_tasks(run_units, cfg, bids_dir, out_dir, root, run_dir, resources)
            # a plan skipped with an error counts as a failed task (Ruling 18)
            summary = RunSummary(
                done=summary.done,
                skipped=summary.skipped,
                failed=summary.failed + len(design_failures),
                failures=design_failures + summary.failures,
            )

        for label, _ in summary.failures:
            _log.warning("task %s failed; see the crash file in %s", label, run_dir)
        _log.info(
            "run finished: done %d, skipped %d, failed %d",
            summary.done,
            summary.skipped,
            summary.failed,
        )
        record = run_provenance(
            argv=argv,
            cfg_hash=config_hash(cfg),
            analysis_hash=analysis_hash(cfg),
            units=units,
            started=started,
            finished=datetime.now(timezone.utc),
            resources=resources,
            summary=summary,
            excluded=[{"label": e.label(), "reason": e.reason} for e in cfg.input.exclude],
            design=design,
        )
        (run_dir / "provenance.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        close_logging()
    return ParticipantSummary(
        done=summary.done,
        skipped=summary.skipped,
        failed=summary.failed,
        failures=summary.failures,
        run_dir=run_dir,
    )
