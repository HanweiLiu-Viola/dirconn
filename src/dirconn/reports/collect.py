"""Collect one subject's outputs from a ``dirconn`` derivatives dataset.

Units are enumerated from the ``*_conn.json`` sidecars, which mark a result as complete. Run
directories below ``logs/`` supply the provenance and the task progress from which failures are
derived, and, with ``[design]``, the outcome of each design plan (``design`` in the provenance,
``crash-design-<plan>.txt``) and the recordings of each pooled unit. Nothing here imports
:mod:`dirconn.workflows`; file names follow the layout written by the participant pipeline.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dirconn.data.result import Connectivity
from dirconn.io.derivatives import read_edges
from dirconn.io.netcdf import read_connectivity
from dirconn.methods.registry import REGISTRY
from dirconn.methods.time_reversal import contrast_desc, reversed_desc

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

__all__ = [
    "MethodOutput",
    "RunRecord",
    "SkippedPlan",
    "SubjectOutputs",
    "TaskFailure",
    "UnitInputs",
    "UnitOutputs",
    "collect_subject",
    "list_subjects",
    "selected_order",
]

CONTROL_DESC = "trgc"
#: ``desc`` values of the time-reversal outputs: ``<m>rev`` and the contrast (``<m>tr``,
#: ``trgc`` for gc) of every method that supports time reversal.
TIME_REVERSAL_DESCS = frozenset(
    desc
    for name, cls in REGISTRY.items()
    if cls.info.supports_time_reversal
    for desc in (reversed_desc(name), contrast_desc(name))
)
_SIDECAR_SUFFIX = "_conn.json"
_DESIGN_CRASH = "crash-design-"
_DESIGN_TASK = ":design"
_ERROR = "error: "


@dataclass(frozen=True)
class MethodOutput:
    """The files of one method's result for one unit.

    Parameters
    ----------
    desc : str
        Value of the ``desc`` entity (the method name).
    sidecar : dict
        Parsed JSON sidecar.
    nc : Path
        The NetCDF file.
    edges : Path or None
        The ``_edges.tsv`` table, ``None`` when it is missing.
    """

    desc: str
    sidecar: dict[str, Any]
    nc: Path
    edges: Path | None

    def connectivity(self) -> Connectivity:
        """Read the NetCDF result (not cached)."""
        return read_connectivity(self.nc)

    def edge_table(self) -> pd.DataFrame | None:
        """Return the edge table, with its ``time`` column for time-resolved results."""
        return None if self.edges is None else read_edges(self.edges)

    @property
    def signed(self) -> bool:
        """Whether the sign of a value carries meaning (``Signed``; false when not recorded)."""
        return self.sidecar.get("Signed") is True

    @property
    def antisymmetric(self) -> bool:
        """Whether ``value(j, i) = -value(i, j)`` (``Antisymmetric``; false when not recorded)."""
        return self.sidecar.get("Antisymmetric") is True

    @property
    def statistics_note(self) -> str | None:
        """Why the result is untested (``StatisticsNote`` of the sidecar), if recorded."""
        note = self.sidecar.get("StatisticsNote")
        return note if isinstance(note, str) else None

    @cached_property
    def time_resolved(self) -> bool:
        """Whether the edge table has a ``time`` column or the NetCDF time axis has > 1 entry.

        Read once per object.
        """
        if self.edges is not None:
            return "time" in read_edges(self.edges).columns
        return int(self.connectivity().times.shape[0]) > 1


@dataclass(frozen=True)
class UnitOutputs:
    """All results of one unit (recording).

    Parameters
    ----------
    label : str
        Unit label, the file-name part before ``_desc-``.
    entities : dict of str to str
        ``sub``, ``ses``, ``task``, ``run`` and any other key-value parts of the label.
    datatype : str
        Name of the directory holding the files (``"eeg"``, ``"roi"``, ...).
    figures_dir : Path
        ``<unit dir>/figures``.
    methods : dict of str to MethodOutput
        Results by method; the time-reversal outputs (``trgc`` included) are not.
    control : MethodOutput or None
        The ``desc-trgc`` result.
    diagnostics : dict or None
        Parsed ``<label>_diagnostics.json`` (``order_selection`` is ``None`` for a fixed order).
    time_reversal : dict of str to MethodOutput
        The time-reversal outputs by ``desc`` (`TIME_REVERSAL_DESCS`): the fits on the
        time-reversed record (``gcrev``, ``ssgcrev``) and the contrasts (``trgc``, ``ssgctr``).
        ``trgc`` is also the ``control``.
    """

    label: str
    entities: dict[str, str]
    datatype: str
    figures_dir: Path
    methods: dict[str, MethodOutput]
    control: MethodOutput | None
    diagnostics: dict[str, Any] | None
    time_reversal: dict[str, MethodOutput] = field(default_factory=dict)


@dataclass(frozen=True)
class RunRecord:
    """One run directory below ``logs/``.

    Parameters
    ----------
    run_dir : Path
        The run directory.
    provenance : dict or None
        Parsed ``provenance.json``; ``None`` when missing or unreadable.
    progress : list of dict
        Rows of ``progress.jsonl``.
    bad_lines : int
        Number of unparsable lines of ``progress.jsonl`` that were skipped.
    """

    run_dir: Path
    provenance: dict[str, Any] | None
    progress: list[dict[str, Any]]
    bad_lines: int


@dataclass(frozen=True)
class TaskFailure:
    """A task whose last progress row (over all runs) is ``failed``, or a failed design plan.

    Parameters
    ----------
    label : str
        Task label, ``"<unit label>:<method>"``; ``"<plan label>:design"`` for a design plan
        whose last recorded outcome is a skip with an ``"error: "`` reason.
    crash_file : Path or None
        The crash file in the run directory, ``None`` if not recorded or missing.
    run_dir : Path
        The run directory of the failing row.
    reason : str or None
        The reason of a failed design plan (``"error: <type>: <message>"``); ``None`` for a
        task.
    """

    label: str
    crash_file: Path | None
    run_dir: Path
    reason: str | None = None


@dataclass(frozen=True)
class SkippedPlan:
    """A design plan whose last recorded outcome is a skip without an error.

    Parameters
    ----------
    plan : str
        The plan label, for example ``"sub-02_datatype-eeg"``.
    reason : str
        Why it was skipped (``"missing condition ..."``, ``"too little valid data: ..."``).
    run_dir : Path
        The run directory that recorded it.
    """

    plan: str
    reason: str
    run_dir: Path


@dataclass(frozen=True)
class UnitInputs:
    """The inputs of a unit as recorded by the newest run that ran it.

    Parameters
    ----------
    run : RunRecord
        That run.
    files : tuple of str
        The input files (``/`` separated); for a pooled unit those of its recordings, in
        their order.
    sha256 : str or None
        The digest of the recording, or of the pooled unit (``design.units[].Sha256``).
    members : tuple of str
        The labels of the recordings of a pooled unit; empty for a recording.
    """

    run: RunRecord
    files: tuple[str, ...]
    sha256: str | None
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class SubjectOutputs:
    """Everything on disk for one subject.

    Parameters
    ----------
    root : Path
        Dataset root (``<out>/dirconn``).
    subject : str
        Subject label without ``sub-``.
    units : tuple of UnitOutputs
        Units of this subject, sorted by label.
    runs : tuple of RunRecord
        All run directories, sorted by name (names start with the UTC time).
    failures : tuple of TaskFailure
        This subject's tasks that still fail, and its design plans that failed.
    config : dict or None
        Parsed ``dirconn.toml`` of the dataset.
    skipped_plans : tuple of SkippedPlan
        This subject's design plans whose last recorded outcome is a skip without an error,
        sorted by plan label.
    """

    root: Path
    subject: str
    units: tuple[UnitOutputs, ...]
    runs: tuple[RunRecord, ...]
    failures: tuple[TaskFailure, ...]
    config: dict[str, Any] | None
    skipped_plans: tuple[SkippedPlan, ...] = ()

    def latest_run_for(self, label: str) -> RunRecord | None:
        """Return the newest run that ran unit ``label``, else ``None``.

        That is the newest run whose provenance ``inputs`` (recordings) or ``design.units``
        (pooled units) contain ``label``.
        """
        found = self.inputs_of(label)
        return None if found is None else found.run

    def inputs_of(self, label: str) -> UnitInputs | None:
        """Return the inputs of unit ``label`` as recorded by the newest run that ran it.

        A recording is looked up in the provenance ``inputs``; a pooled unit in
        ``design.units``, its files being those of its recordings in that run's ``inputs``.
        ``None`` when no run records the unit.
        """
        for run in reversed(self.runs):
            provenance = run.provenance or {}
            inputs = [i for i in provenance.get("inputs") or [] if isinstance(i, dict)]
            entry = next((i for i in inputs if i.get("label") == label), None)
            if entry is not None:
                files = tuple(str(f) for f in entry.get("files") or [])
                return UnitInputs(run, files, _text(entry.get("sha256")))
            design = provenance.get("design")
            units = design.get("units") if isinstance(design, dict) else None
            pooled = next(
                (u for u in units or [] if isinstance(u, dict) and u.get("Label") == label), None
            )
            if pooled is not None:
                members = tuple(str(m) for m in pooled.get("Members") or [])
                by_label = {i.get("label"): i for i in inputs}
                files = tuple(
                    str(f) for m in members for f in (by_label.get(m) or {}).get("files") or []
                )
                return UnitInputs(run, files, _text(pooled.get("Sha256")), members)
        return None


def _text(value: Any) -> str | None:
    return str(value) if value else None


def list_subjects(root: Path) -> list[str]:
    """Return the subjects below ``root`` (``sub-*`` directories, prefix removed), sorted."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name[4:] for p in root.iterdir() if p.is_dir() and p.name.startswith("sub-"))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _parse_label(label: str) -> dict[str, str]:
    entities: dict[str, str] = {}
    for part in label.split("_"):
        key, sep, value = part.partition("-")
        if sep:
            entities[key] = value
    return entities


def _method_output(sidecar_path: Path, desc: str) -> MethodOutput | None:
    stem = sidecar_path.name[: -len(".json")]
    nc = sidecar_path.with_name(stem + ".nc")
    sidecar = _read_json(sidecar_path)
    if sidecar is None or not nc.is_file():
        return None
    edges = sidecar_path.with_name(stem[: -len("_conn")] + "_edges.tsv")
    return MethodOutput(desc, sidecar, nc, edges if edges.is_file() else None)


def _collect_units(root: Path, subject: str) -> tuple[UnitOutputs, ...]:
    base = root / f"sub-{subject}"
    groups: dict[tuple[Path, str], dict[str, Path]] = {}
    for sidecar in sorted(base.rglob(f"*{_SIDECAR_SUFFIX}")):
        label, sep, desc = sidecar.name[: -len(_SIDECAR_SUFFIX)].partition("_desc-")
        if sep:
            groups.setdefault((sidecar.parent, label), {})[desc] = sidecar
    units = []
    for (directory, label), by_desc in groups.items():
        outputs = {
            desc: out
            for desc, path in sorted(by_desc.items())
            if (out := _method_output(path, desc)) is not None
        }
        if not outputs:
            continue
        figures = directory / "figures"
        units.append(
            UnitOutputs(
                label=label,
                entities=_parse_label(label),
                datatype=directory.name,
                figures_dir=figures,
                methods={d: o for d, o in outputs.items() if d not in TIME_REVERSAL_DESCS},
                control=outputs.get(CONTROL_DESC),
                diagnostics=_read_json(figures / f"{label}_diagnostics.json"),
                time_reversal={d: o for d, o in outputs.items() if d in TIME_REVERSAL_DESCS},
            )
        )
    return tuple(sorted(units, key=lambda u: u.label))


def _read_run(run_dir: Path) -> RunRecord:
    provenance = _read_json(run_dir / "provenance.json")
    rows: list[dict[str, Any]] = []
    bad = 0
    try:
        text = (run_dir / "progress.jsonl").read_text(encoding="utf-8")
    except OSError:
        text = ""
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return RunRecord(run_dir, provenance, rows, bad)


def _failures(runs: tuple[RunRecord, ...], subject: str) -> tuple[TaskFailure, ...]:
    prefix = f"sub-{subject}_"
    last: dict[str, tuple[dict[str, Any], Path]] = {}
    for run in runs:
        for row in run.progress:
            key = row.get("key")
            if isinstance(key, str):
                last[key] = (row, run.run_dir)
    failures = []
    for row, run_dir in last.values():
        label = row.get("label")
        if row.get("status") != "failed" or not isinstance(label, str):
            continue
        if not label.startswith(prefix):
            continue
        crash = row.get("crash")
        crash_file = run_dir / crash if isinstance(crash, str) else None
        if crash_file is not None and not crash_file.is_file():
            crash_file = None
        failures.append(TaskFailure(label, crash_file, run_dir))
    return tuple(sorted(failures, key=lambda f: f.label))


def _crash_designs(run_dir: Path) -> dict[str, str]:
    """Return plan label to reason from the ``crash-design-<plan>.txt`` files of a run dir.

    The file starts with ``<plan>:design`` and the reason on the next line.
    """
    found: dict[str, str] = {}
    for path in sorted(run_dir.glob(f"{_DESIGN_CRASH}*.txt")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        plan = path.name[len(_DESIGN_CRASH) : -len(".txt")]
        found[plan] = (
            lines[1] if len(lines) > 1 and lines[1].strip() else _ERROR + "see the crash file"
        )
    return found


def _design_outcomes(
    runs: tuple[RunRecord, ...], subject: str
) -> tuple[tuple[TaskFailure, ...], tuple[SkippedPlan, ...]]:
    """Return the failed and the skipped design plans of ``subject`` (last outcome wins).

    A run records a plan as planned (``design.units`` of its provenance), skipped
    (``design.skipped``; an ``"error: "`` reason is a failure) or, when it has no provenance
    with a ``design`` block, failed (``crash-design-<plan>.txt``). The newest run that names a
    plan decides.
    """
    prefix = f"sub-{subject}_"
    last: dict[str, tuple[str | None, Path]] = {}  # plan -> (skip reason or None, run dir)
    for run in runs:
        design = (run.provenance or {}).get("design")
        if not isinstance(design, dict):
            for plan, reason in _crash_designs(run.run_dir).items():
                last[plan] = (reason, run.run_dir)
            continue
        for unit in design.get("units") or []:
            if isinstance(unit, dict) and isinstance(unit.get("Plan"), str):
                last[unit["Plan"]] = (None, run.run_dir)
        for item in design.get("skipped") or []:
            if isinstance(item, dict) and isinstance(item.get("plan"), str):
                last[item["plan"]] = (str(item.get("reason") or ""), run.run_dir)
    failures: list[TaskFailure] = []
    skipped: list[SkippedPlan] = []
    for label, (why, run_dir) in sorted(last.items()):
        if why is None or not label.startswith(prefix):
            continue
        if why.startswith(_ERROR):
            crash = run_dir / f"{_DESIGN_CRASH}{label}.txt"
            failures.append(
                TaskFailure(
                    f"{label}{_DESIGN_TASK}", crash if crash.is_file() else None, run_dir, why
                )
            )
        else:
            skipped.append(SkippedPlan(label, why, run_dir))
    return tuple(failures), tuple(skipped)


def collect_subject(root: Path, subject: str) -> SubjectOutputs:
    """Gather the units, runs, failures and configuration of ``subject`` below ``root``.

    Parameters
    ----------
    root : Path
        Dataset root (``<out_dir>/dirconn``).
    subject : str
        Subject label without the ``sub-`` prefix.

    Returns
    -------
    SubjectOutputs
        Results are listed only when both the sidecar and the NetCDF file exist.
    """
    root = Path(root)
    logs = root / "logs"
    run_dirs = (
        sorted((p for p in logs.glob("run-*") if p.is_dir()), key=lambda p: p.name)
        if logs.is_dir()
        else []
    )
    runs = tuple(_read_run(p) for p in run_dirs)
    config_path = root / "dirconn.toml"
    config = None
    if config_path.is_file():
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    design_failures, skipped_plans = _design_outcomes(runs, subject)
    return SubjectOutputs(
        root=root,
        subject=subject,
        units=_collect_units(root, subject),
        runs=runs,
        failures=tuple(
            sorted((*_failures(runs, subject), *design_failures), key=lambda f: f.label)
        ),
        config=config,
        skipped_plans=skipped_plans,
    )


def selected_order(selection: Mapping[str, Any]) -> int:
    """Return the model order picked by an ``order_selection`` record.

    Parameters
    ----------
    selection : mapping
        ``OrderSelection.to_dict()`` (``criterion``, ``orders`` and one curve per criterion).

    Returns
    -------
    int
        ``orders[argmin(curve)]``, ignoring NaN entries of the curve.

    Raises
    ------
    ValueError
        If the criterion is unknown or the curve is empty, all NaN or not matching ``orders``.
    """
    criterion = selection.get("criterion")
    curve_raw = selection.get(criterion) if isinstance(criterion, str) else None
    if criterion not in ("aic", "bic", "hqc", "cv") or curve_raw is None:
        raise ValueError(f"unknown order criterion {criterion!r}")
    curve = np.asarray(curve_raw, dtype=float)
    orders = list(selection.get("orders", ()))
    if curve.size == 0 or np.all(np.isnan(curve)):
        raise ValueError(f"the {criterion} curve is empty")
    if len(orders) != curve.size:
        raise ValueError("orders and the criterion curve differ in length")
    return int(orders[int(np.nanargmin(curve))])
