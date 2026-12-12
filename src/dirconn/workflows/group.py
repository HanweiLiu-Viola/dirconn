"""The group-level run: tests on the participant results, written to ``OUTPUT_DIR/dirconn/group``.

`run_group` reads the ``[group]`` configuration, finds the participant results
(`dirconn.workflows.group_inputs.collect_group_inputs`), computes the subject tables, the family
tests and the matrix panels (`dirconn.workflows.group_stats`) and writes them, with a
``provenance.json``, into ``group/``. A rerun replaces ``group/`` whole (plan R17): every output
is written into ``group.tmp-<pid>/`` first, and only a complete directory takes the place of the
old one, so ``group/`` never mixes files of two configurations. Each run also gets its own
directory ``logs/group-run-<UTC time>-<pid>/`` with ``group.log``, a copy of ``provenance.json``
and a copy of the configuration file.

The group level reads only ``OUTPUT_DIR/dirconn``; it never writes below ``sub-*`` and never
writes ``dirconn.toml``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from dirconn.io.derivatives import derivative_root
from dirconn.workflows.group_config import (
    GroupConfig,
    TestSpec,
    exclude_nodes_path,
    group_config_hash,
    parse_test,
)
from dirconn.workflows.group_inputs import GroupInputError, GroupInputs, collect_group_inputs
from dirconn.workflows.group_stats import (
    family_stats,
    matrix_panels,
    read_exclusions,
    region_values,
    subject_table,
)
from dirconn.workflows.log import close_logging, setup_logging
from dirconn.workflows.measures import Measure, parse_measure
from dirconn.workflows.provenance import DIRCONN_VERSION

__all__ = ["GROUP_DIR", "GroupSummary", "run_group"]

#: Name of the output directory below the derivatives root.
GROUP_DIR = "group"
#: Name of the log file in the run directory.
LOG_FILE = "group.log"
#: Name of the copy of the configuration file in the run directory.
CONFIG_COPY = "group_config.toml"
PROVENANCE_FILE = "provenance.json"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroupSummary:
    """The outcome of a group-level run.

    Parameters
    ----------
    exit_code : int
        ``0``: the run wrote ``group/``. Also ``0`` when no hypothesis had five subjects, so no
        test has a p-value (``n_tests == 0``); the log then holds a warning. Errors are raised,
        not returned.
    run_dir : Path
        The run directory ``logs/group-run-<YYYYmmddTHHMMSSZ>-<pid>[-<n>]``.
    group_dir : Path
        The output directory ``OUTPUT_DIR/dirconn/group``.
    n_subjects : int
        Number of subjects found by the group level (after ``participant_labels`` and
        ``session_ids``), including subjects whose plans were all skipped.
    n_tests : int
        Number of tests with a p-value: family rows and matrix cells ``i < j`` that enter their
        correction family.
    """

    exit_code: int
    run_dir: Path
    group_dir: Path
    n_subjects: int
    n_tests: int


def _make_run_dir(root: Path, started: datetime) -> Path:
    """Create ``root/logs/group-run-<YYYYmmddTHHMMSSZ>-<pid>``, with ``-<n>`` if taken."""
    base = f"group-run-{started.strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _write_tsv(path: Path, table: pd.DataFrame) -> None:
    """Write a group table: tab-separated, ``n/a`` for missing values, LF line endings.

    Floats keep pandas' default format, the shortest text that reads back to the same bits.
    """
    table.to_csv(path, sep="\t", index=False, na_rep="n/a", lineterminator="\n", encoding="utf-8")


def _measures(gcfg: GroupConfig) -> list[Measure]:
    """Return every measure of the configuration once, in configuration order."""
    texts = [text for family in gcfg.family for text in family.measures]
    texts += [matrix.measure for matrix in gcfg.matrix]
    return [parse_measure(text) for text in dict.fromkeys(texts)]


def _input_reasons(inputs: GroupInputs, desc: str, test: TestSpec) -> dict[str, str]:
    """Return the subjects without values for ``test`` and why (Ruling 10).

    A skipped plan gives its ``design_skipped: ...`` text; a needed condition without a valid
    result of ``desc`` gives ``missing_result`` or ``stale_result`` (condition ``a`` first).
    """
    needed = [test.a] if test.b is None else [test.a, test.b]
    reasons: dict[str, str] = {}
    for subject in inputs.subjects:
        pid = f"sub-{subject.participant}"
        if subject.skipped is not None:
            reasons[pid] = subject.skipped
            continue
        absent = [c for c in needed if (c, desc) not in subject.results]
        if absent:
            reasons[pid] = subject.problems.get((absent[0], desc), "missing_result")
    return reasons


def _inputs_provenance(inputs: GroupInputs) -> list[dict[str, Any]]:
    root = inputs.root
    entries = []
    for subject in inputs.subjects:
        for (condition, desc), ref in sorted(subject.results.items()):
            entries.append(
                {
                    "Participant": f"sub-{subject.participant}",
                    "Session": None if subject.session is None else f"ses-{subject.session}",
                    "Condition": condition,
                    "Desc": desc,
                    "Sidecar": ref.sidecar.relative_to(root).as_posix(),
                    "Sha256": ref.sidecar_sha256,
                    "Edges": ref.edges.relative_to(root).as_posix(),
                    "EdgesSha256": ref.edges_sha256,
                    "TaskKey": ref.task_key,
                }
            )
    return entries


def _excluded_provenance(
    inputs: GroupInputs, exclusions: pd.DataFrame, tests: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    results = [
        {
            "Participant": f"sub-{subject.participant}",
            "Condition": condition,
            "Desc": desc,
            "Reason": reason,
        }
        for subject in inputs.subjects
        for (condition, desc), reason in sorted(subject.problems.items())
    ]
    by_test: dict[str, set[str]] = {}
    for entry in tests:
        for pid, reason in entry["Excluded"].items():
            by_test.setdefault(pid, set()).add(reason)
    return {
        "Subjects": {
            f"sub-{s.participant}": s.skipped for s in inputs.subjects if s.skipped is not None
        },
        "Results": results,
        "Nodes": [
            {"Participant": str(pid), "Node": str(node), "Reason": str(reason)}
            for pid, node, reason in zip(
                exclusions["participant_id"],
                exclusions["node"],
                exclusions["reason"],
                strict=True,
            )
        ],
        "Tests": {pid: sorted(reasons) for pid, reasons in sorted(by_test.items())},
    }


def _versions() -> dict[str, str]:
    versions = {"dirconn": DIRCONN_VERSION, "python": platform.python_version()}
    for name in ("numpy", "scipy", "pandas"):
        versions[name] = metadata.version(name)
    return versions


def _write_outputs(
    gcfg: GroupConfig, inputs: GroupInputs, exclusions: pd.DataFrame, out: Path
) -> tuple[list[dict[str, Any]], int]:
    """Write the group tables into ``out``; return the ``Tests`` entries and the test count."""
    tables: dict[str, pd.DataFrame] = {}
    for measure in _measures(gcfg):
        table = subject_table(inputs, measure, exclusions)
        _write_tsv(out / f"desc-{measure.label}_subjects.tsv", table)
        tables[measure.text] = table

    tests: list[dict[str, Any]] = []
    n_tests = 0
    for family in gcfg.family:
        # region_values takes the subject table unchanged: its row order sets the order of the
        # node pairs with hemispheres = "none".
        values = {text: region_values(tables[text], family) for text in family.measures}
        stats, entries = family_stats(values, family)
        for entry, measure_text, test_text in zip(
            entries, stats["measure"], stats["test"], strict=True
        ):
            desc = parse_measure(str(measure_text)).desc
            test = parse_test(str(test_text), gcfg.conditions)
            missing = _input_reasons(inputs, desc, test)
            entry["Excluded"] = dict(sorted({**missing, **entry["Excluded"]}.items()))
        tests.extend(entries)
        n_tests += int(stats["p"].notna().sum())
        _write_tsv(out / f"desc-{family.name}_stats.tsv", stats)
        pooled = pd.concat(
            [frame.assign(measure=text) for text, frame in values.items()], ignore_index=True
        )
        columns = ["measure", *[c for c in pooled.columns if c != "measure"]]
        _write_tsv(out / f"desc-{family.name}_values.tsv", pooled.loc[:, columns])

    for matrix in gcfg.matrix:
        panels, entries, _ = matrix_panels(inputs, matrix, exclusions)
        tests.extend(entries)
        for label, panel in panels.items():
            n_tests += int(panel.loc[panel["i"] < panel["j"], "p"].notna().sum())
            _write_tsv(out / f"desc-{matrix.name}_{label}_matrix.tsv", panel)
    return tests, n_tests


def _check_leftovers(root: Path, group_dir: Path, tmp: Path, old: Path) -> None:
    """Handle the ``group.tmp-*`` and ``group.old-*`` directories of earlier runs (plan R17).

    Raises `GroupInputError` when ``group_dir`` is missing and a ``group.old-*`` exists: an
    earlier run stopped between its two renames, and that directory may be the only complete
    copy. Otherwise deletes ``tmp`` and ``old`` (this process id) and logs a warning for the
    directories of other process ids, which stay.
    """
    olds = sorted(p for p in root.glob(f"{GROUP_DIR}.old-*") if p.is_dir())
    if olds and not group_dir.exists():
        names = ", ".join(str(p) for p in olds)
        raise GroupInputError(
            f"{group_dir} does not exist, but {names} does: an earlier group run stopped while "
            f"it replaced {GROUP_DIR}/, and that directory may be the only complete copy of the "
            f"outputs. Rename it back to {GROUP_DIR}/ or delete it, and run again."
        )
    for leftover in (tmp, old):  # from an earlier process with the same id
        if leftover.exists():
            shutil.rmtree(leftover)
    others = sorted(
        p for pattern in (f"{GROUP_DIR}.tmp-*", f"{GROUP_DIR}.old-*") for p in root.glob(pattern)
    )
    for path in others:
        _log.warning(
            "%s is left from an earlier group run that did not finish; it is not used and may "
            "be deleted.",
            path,
        )


def _swap(new: Path, target: Path, old: Path) -> None:
    """Put the directory ``new`` in the place of ``target``; delete the previous ``target``."""
    had_target = target.exists()
    if had_target:
        os.replace(target, old)
    try:
        os.replace(new, target)
    except OSError:
        if had_target:
            os.replace(old, target)
        raise
    if had_target:
        try:
            shutil.rmtree(old)
        except OSError as exc:  # pragma: no cover - a file of the old directory is held open
            _log.warning("could not delete the previous group directory %s: %s", old, exc)


def run_group(
    gcfg: GroupConfig,
    *,
    out_dir: Path,
    config_path: Path,
    ignored_sections: Sequence[str] = (),
    participant_labels: Sequence[str] | None = None,
    session_ids: Sequence[str] | None = None,
    argv: Sequence[str] = (),
    verbosity: int = 0,
) -> GroupSummary:
    """Run the group level and write ``OUTPUT_DIR/dirconn/group``.

    Parameters
    ----------
    gcfg : GroupConfig
        The ``[group]`` section (`dirconn.workflows.group_config.load_group_config`).
    out_dir : Path
        Output directory; the derivatives root is ``out_dir/dirconn``.
    config_path : Path
        The configuration file ``gcfg`` was loaded from. A relative ``exclude_nodes`` path is
        resolved against its directory, and the file is copied to the run directory.
    ignored_sections : sequence of str, optional
        The other top-level sections of the configuration file; they are logged and recorded.
    participant_labels, session_ids : sequence of str, optional
        Filters of `dirconn.workflows.group_inputs.collect_group_inputs`.
    argv : sequence of str, optional
        The command line, recorded in the provenance.
    verbosity : int, optional
        Level of the stderr log, see `dirconn.workflows.log.setup_logging`.

    Returns
    -------
    GroupSummary
        The run directory, the output directory and the counts. ``exit_code`` is always ``0``;
        a run in which no test has a p-value (fewer than five subjects with values, or every
        difference zero, everywhere) logs a warning.

    Raises
    ------
    GroupInputError
        If the participant output cannot be used, or a data check of
        `dirconn.workflows.group_stats` fails; if ``group/`` is missing while a
        ``group.old-*`` directory exists (an earlier run stopped between its two renames:
        that directory may be the only complete copy, so it is neither deleted nor
        replaced). Not caught here: the command line maps it to exit code 2. It is raised
        before the run directory is made when the inputs cannot be collected; later, the run
        directory and ``group.log`` (with the traceback at DEBUG level) stay.
    OSError
        If ``group/`` cannot be replaced, for example because a program holds a file in it
        open (Windows). ``group.log`` then holds an ERROR naming ``group/`` and the
        ``group.tmp-<pid>/`` directory with the new outputs; the old ``group/`` is unchanged.

    Notes
    -----
    ``group/`` holds, with each name a BIDS label of the configuration (never a ``family_id``):

    - ``desc-<measure label>_subjects.tsv`` for every measure of the families and matrices
      (`dirconn.workflows.group_stats.subject_table`);
    - ``desc-<family>_stats.tsv``: the rows of every (measure, test) of the block, measures
      then tests in configuration order (`dirconn.workflows.group_stats.family_stats`);
    - ``desc-<family>_values.tsv``: the pooled subject values (plan R10), a ``measure``
      column (the measure as written) followed by the columns of
      `dirconn.workflows.group_stats.region_values`;
    - ``desc-<matrix>_<test label>_matrix.tsv`` for every matrix and test
      (`dirconn.workflows.group_stats.matrix_panels`);
    - ``provenance.json``.

    The tables are tab-separated with ``n/a`` for missing values and LF line endings;
    floats are written in their shortest round-trip form.

    ``provenance.json`` (``json.dumps(sort_keys=True, indent=2, allow_nan=False)``) has the
    keys:

    - ``Inputs``: every valid result, ``{"Participant", "Session", "Condition", "Desc",
      "Sidecar", "Sha256", "Edges", "EdgesSha256", "TaskKey"}``, paths relative to the
      derivatives root;
    - ``AnalysisHash``: the hash shared by every design record;
    - ``DesignRecords``: one per subject, ``{"Participant", "Plan", "Path", "Sha256"}``;
    - ``GroupConfigHash``: `dirconn.workflows.group_config.group_config_hash`;
    - ``ExcludeNodes``: ``{"Path", "Written", "Sha256"}`` or null. ``Path`` is the resolved
      path of the table (machine-specific, absolute), ``Written`` the path as written in the
      configuration, ``Sha256`` the digest of the table's bytes;
    - ``Versions``: dirconn, python, numpy, scipy, pandas;
    - ``Tests``: the entries of `dirconn.workflows.group_stats.family_stats` (families in
      configuration order) and then of `dirconn.workflows.group_stats.matrix_panels`. Each
      family entry's ``Excluded`` also lists the subjects without values for the test's
      conditions: a skipped plan (``design_skipped: ...``) or a needed condition with a
      ``missing_result`` or ``stale_result`` (condition ``a`` first);
    - ``Excluded``: ``{"Subjects": {participant: design_skipped text}, "Results": [{"Participant",
      "Condition", "Desc", "Reason"}] (missing and stale results), "Nodes": [{"Participant",
      "Node", "Reason"}] (the ``exclude_nodes`` rows used), "Tests": {participant: [reasons]}
      (the distinct reasons with which the participant was left out of some test)}``;
    - ``IgnoredSections``, ``Argv``, ``Started``, ``Finished`` (ISO 8601, UTC).

    The run directory ``logs/group-run-<UTC %Y%m%dT%H%M%SZ>-<pid>[-<n>]/`` holds ``group.log``,
    a copy of ``provenance.json`` and ``group_config.toml``, the bytes of ``config_path``.

    ``group/`` is replaced whole (plan R17): the outputs are written into
    ``group.tmp-<pid>/``; then the old ``group/`` is renamed ``group.old-<pid>/``, the new
    directory is renamed ``group/`` and the old one is deleted. If anything fails before the
    swap, the old ``group/`` is not touched and ``group.tmp-<pid>/`` stays for inspection. If
    the second rename fails, the old directory is renamed back to ``group/``. Before it
    computes, a run deletes the ``group.tmp-<pid>/`` and ``group.old-<pid>/`` of its own
    process id (left by an earlier process with the same id; ``group/`` exists then) and logs a
    WARNING for those of other process ids, which it leaves in place (they may be deleted).
    Two group runs on one output directory at the same time are not supported. ``group.html``
    is not written here. Nothing below ``sub-*`` and no ``dirconn.toml`` is written.
    """
    started = datetime.now(timezone.utc)
    root = derivative_root(out_dir)
    config_path = Path(config_path)
    measures = _measures(gcfg)
    inputs = collect_group_inputs(
        root,
        gcfg,
        [m.desc for m in measures],
        participant_labels=participant_labels,
        session_ids=session_ids,
    )

    pid = os.getpid()
    group_dir = root / GROUP_DIR
    tmp = root / f"{GROUP_DIR}.tmp-{pid}"
    old = root / f"{GROUP_DIR}.old-{pid}"
    run_dir = _make_run_dir(root, started)
    setup_logging(run_dir, verbosity, filename=LOG_FILE)
    try:
        _log.info("group run started: %d subjects in %s", len(inputs.subjects), root)
        if ignored_sections:
            _log.info(
                "the group level reads only [group]; it ignores the sections: %s",
                ", ".join(ignored_sections),
            )
        shutil.copyfile(config_path, run_dir / CONFIG_COPY)
        _check_leftovers(root, group_dir, tmp, old)
        written = gcfg.exclude_nodes
        table_path = exclude_nodes_path(gcfg, config_path)
        exclusions = read_exclusions(table_path, inputs)
        # The digest of the bytes just read, not of a file that may change during the run.
        table_sha256 = None if table_path is None else _sha256(table_path)

        tmp.mkdir()
        tests, n_tests = _write_outputs(gcfg, inputs, exclusions, tmp)
        if n_tests == 0:
            _log.warning(
                "no test has a p-value: every hypothesis has fewer than five subjects with "
                "values, or every difference is zero; the tables hold no p-values."
            )

        record = {
            "Inputs": _inputs_provenance(inputs),
            "AnalysisHash": inputs.analysis_hash,
            "DesignRecords": [
                {
                    "Participant": f"sub-{s.participant}",
                    "Plan": s.plan,
                    "Path": s.record.relative_to(root).as_posix(),
                    "Sha256": s.record_sha256,
                }
                for s in inputs.subjects
            ],
            "GroupConfigHash": group_config_hash(gcfg),
            "ExcludeNodes": (
                None
                if table_path is None or written is None
                else {
                    "Path": table_path.as_posix(),
                    "Written": written.as_posix(),
                    "Sha256": table_sha256,
                }
            ),
            "Versions": _versions(),
            "Tests": tests,
            "Excluded": _excluded_provenance(inputs, exclusions, tests),
            "IgnoredSections": list(ignored_sections),
            "Argv": list(argv),
            "Started": _iso(started),
            "Finished": _iso(datetime.now(timezone.utc)),
        }
        text = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
        (tmp / PROVENANCE_FILE).write_text(text, encoding="utf-8", newline="\n")
        try:
            _swap(tmp, group_dir, old)
        except OSError as exc:
            _log.error(
                "cannot replace %s (%s). Close the files in it (and any program or shell "
                "that uses it) and run again. The new outputs are in %s.",
                group_dir,
                exc,
                tmp,
            )
            raise
        (run_dir / PROVENANCE_FILE).write_text(text, encoding="utf-8", newline="\n")
        _log.info(
            "group run finished: %d subjects, %d tests; %s",
            len(inputs.subjects),
            n_tests,
            group_dir,
        )
    except BaseException:
        _log.debug("group run failed", exc_info=True)
        raise
    finally:
        close_logging()
    return GroupSummary(
        exit_code=0,
        run_dir=run_dir,
        group_dir=group_dir,
        n_subjects=len(inputs.subjects),
        n_tests=n_tests,
    )
