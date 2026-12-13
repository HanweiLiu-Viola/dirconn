"""Entry point of the ``dirconn-bids`` command.

``dirconn-bids BIDS_DIR OUTPUT_DIR participant [options]`` runs the participant level:
configuration (``--config`` and ``--set``), optional BIDS validation, input discovery and
`dirconn.workflows.participant.run_participant`. ``dirconn-bids validate-config FILE`` and
``dirconn-bids list-methods`` are subcommands (`dirconn.cli.tools`). After the tasks of a
participant run, the report of every subject of the run (``sub-XX.html``) and the methods
boilerplate (``logs/CITATION.*``) are written; a report that cannot be written leaves
``crash-report-<subject>.txt`` in the run directory and the exit code 1. ``--reports-only``
rebuilds the reports and ``--boilerplate-only`` the boilerplate from an existing output dataset,
without reading the BIDS dataset or the configuration.

``dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE`` runs the group level: the ``[group]``
section of ``FILE``, `dirconn.workflows.group.run_group` and the group report
``group.html``. It reads ``OUTPUT_DIR/dirconn`` only; ``BIDS_DIR`` is not read and not
validated, and the options that only the participant level uses are ignored with a warning.

The module imports with the core dependencies only, so ``--version`` and ``--help`` work
without the ``app`` extra; the pipeline and report modules are imported once a run needs them.

Exit codes: 0 every task succeeded; 1 at least one task failed or a report could not be written;
2 invalid arguments, configuration, inputs or output location, a missing ``app`` extra, or a
file system error of the run's own files; 3 BIDS validation failed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from dirconn.cli.parser import PROG, SUBCOMMANDS, build_parser, build_subparser
from dirconn.cli.tools import (
    config_errors,
    error,
    list_methods,
    load_or_report,
    require_app,
    validate_config,
)

__all__ = ["THREAD_VARIABLES", "main"]

#: Environment variables set from ``--omp-nthreads``.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _warn(message: str) -> None:
    print(f"{PROG}: warning: {message}", file=sys.stderr)


def _crash(crash_dir: Callable[[], Path], name: str, what: str) -> None:
    """Report the exception being handled and keep its traceback in ``crash_dir()/name``."""
    text = traceback.format_exc()
    last = text.strip().splitlines()[-1]
    try:
        path = crash_dir() / name
        path.write_text(text, encoding="utf-8")
        error(f"{what} failed ({last}); traceback in {path}")
    except OSError as exc:
        error(f"{what} failed ({last}); cannot write {name}: {exc}")


def _write_reports(root: Path, subjects: Sequence[str], crash_dir: Callable[[], Path]) -> bool:
    """Write the report of each subject, then the methods boilerplate of the dataset.

    A failure is reported, its traceback is written to ``crash_dir()`` and the other steps go on.

    Parameters
    ----------
    root : Path
        Dataset root (``<out_dir>/dirconn``).
    subjects : sequence of str
        Subject labels without ``sub-``; may be empty (boilerplate only).
    crash_dir : callable
        Returns the directory for the crash files; called only when a failure needs it.

    Returns
    -------
    bool
        ``True`` when every step succeeded.
    """
    from dirconn.reports import assemble, boilerplate

    ok = True
    for subject in subjects:
        try:
            path = assemble.build_participant_report(root, subject)
        except Exception:
            ok = False
            _crash(crash_dir, f"crash-report-{subject}.txt", f"the report of sub-{subject}")
        else:
            print(f"{PROG}: report {path}", file=sys.stderr)
    try:
        files = boilerplate.write_citation_files(root)
    except Exception:
        ok = False
        _crash(crash_dir, "crash-report-citation.txt", "the methods boilerplate")
    else:
        print(f"{PROG}: methods boilerplate {files[0].parent / 'CITATION.*'}", file=sys.stderr)
    return ok


def _reports_mode(args: argparse.Namespace) -> int:
    """Run ``--reports-only`` or ``--boilerplate-only`` on an existing output dataset."""
    from dirconn.io.derivatives import derivative_root
    from dirconn.reports.collect import list_subjects

    flag = "--reports-only" if args.reports_only else "--boilerplate-only"
    for option, given in (
        ("--config", args.config is not None),
        ("--set", bool(args.overrides)),
        ("--session-id", args.session_id is not None),
        ("--task-id", args.task_id is not None),
        ("--run-id", args.run_id is not None),
        ("--bids-filter-file", args.bids_filter_file is not None),
        ("--participant-label", args.boilerplate_only and args.participant_label is not None),
    ):
        if given:
            _warn(f"{option} is ignored with {flag}")
    root = derivative_root(args.out_dir.resolve())
    if not (root / "dirconn.toml").is_file():
        error(f"{root} is not an output dataset of dirconn-bids (no dirconn.toml); {flag} needs it")
        return 2
    subjects: list[str] = []
    if args.reports_only:
        if args.participant_label:
            subjects = sorted({label.removeprefix("sub-") for label in args.participant_label})
            missing = [s for s in subjects if not (root / f"sub-{s}").is_dir()]
            if missing:
                error(f"no results for {', '.join(f'sub-{s}' for s in missing)} in {root}")
                return 2
        else:
            subjects = list_subjects(root)
            if not subjects:
                error(f"no subject results (sub-*) in {root}")
                return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def crash_dir() -> Path:
        path = root / "logs" / f"reports-{stamp}-{os.getpid()}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    return 0 if _write_reports(root, subjects, crash_dir) else 1


def _subcommand(argv: Sequence[str]) -> int:
    args = build_subparser().parse_args(argv)
    if args.command == "validate-config":
        return validate_config(args.config)
    return list_methods()


def _bids_validation(bids_dir: Path) -> int | None:
    """Run ``bids-validator`` when installed; return 3 if it rejects the dataset, 2 on OSError."""
    exe = shutil.which("bids-validator")
    if exe is None:
        _warn("bids-validator not found; the dataset is not validated")
        return None
    try:
        returncode = subprocess.run([exe, str(bids_dir)], check=False).returncode
    except OSError as exc:
        error(f"cannot run bids-validator ({exe}): {exc}")
        return 2
    if returncode != 0:
        error(f"bids-validator rejected {bids_dir} (use --skip-bids-validation to skip)")
        return 3
    return None


def _output_location_error(bids_dir: Path, out_dir: Path) -> str | None:
    """Return why ``out_dir`` may not be used with ``bids_dir``, or ``None`` (resolved paths)."""
    if out_dir == bids_dir:
        return f"the output directory {out_dir} is the BIDS directory"
    derivatives = bids_dir / "derivatives"
    if out_dir.is_relative_to(bids_dir) and not out_dir.is_relative_to(derivatives):
        return (
            f"the output directory {out_dir} lies inside the BIDS directory {bids_dir}; "
            f"use a directory outside it or below {derivatives}"
        )
    return None


#: Keys of ``--bids-filter-file`` that select recordings within a subject and session.
_WITHIN_SUBJECT_KEYS = ("task", "acquisition", "run")


def _design_filter_error(args: argparse.Namespace) -> str | None:
    """Return why the input filters may not be used with ``[design]``, or ``None``.

    A design pools a subject's recordings over task, acquisition and run; a filter on them would
    write a different pooling to the same pooled files. A filter file that cannot be read is
    left to the input discovery, which reports it.
    """
    given = [
        option
        for option, value in (("--task-id", args.task_id), ("--run-id", args.run_id))
        if value is not None
    ]
    if args.bids_filter_file is not None:
        try:
            data = json.loads(Path(args.bids_filter_file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            given += [
                f"{key!r} in --bids-filter-file" for key in _WITHIN_SUBJECT_KEYS if key in data
            ]
    if not given:
        return None
    return (
        f"{', '.join(given)} cannot be used with a [design] section: the design pools the "
        "recordings of each subject and session over task, acquisition and run, and a filter "
        "on them would change what is pooled into the same files. Select inputs with "
        "--participant-label, --session-id or the subject and session keys of "
        "--bids-filter-file."
    )


def _participant(args: argparse.Namespace, argv: Sequence[str]) -> int:
    """Run the participant level; requires the ``app`` extra."""
    from dirconn.io.derivatives import derivative_root
    from dirconn.workflows.config import apply_overrides
    from dirconn.workflows.inputs import InputDiscoveryError, discover
    from dirconn.workflows.participant import ConfigMismatchError, run_participant
    from dirconn.workflows.provenance import Resources

    cfg = load_or_report(args.config)
    if cfg is None:
        return 2
    try:
        cfg = apply_overrides(cfg, args.overrides)
    except ValueError as exc:
        for message in config_errors(exc):
            error(f"--set: {message}")
        return 2
    if cfg.design is not None:
        problem = _design_filter_error(args)
        if problem is not None:
            error(problem)
            return 2

    bids_dir = args.bids_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not bids_dir.is_dir():
        error(f"BIDS directory {bids_dir} does not exist")
        return 2
    problem = _output_location_error(bids_dir, out_dir)
    if problem is not None:
        error(problem)
        return 2
    if args.resource_monitor:
        _warn("--resource-monitor is not implemented; ignored")
    if not args.skip_bids_validation:
        code = _bids_validation(bids_dir)
        if code is not None:
            return code

    try:
        units = discover(
            bids_dir,
            level=cfg.input.level,
            datatypes=cfg.input.datatypes,
            description=cfg.input.description,
            participant_labels=args.participant_label,
            session_ids=args.session_id,
            task_ids=args.task_id,
            run_ids=args.run_id,
            filter_file=args.bids_filter_file,
            exclude=derivative_root(out_dir),
            excluded_recordings=cfg.input.exclude,
        )
    except InputDiscoveryError as exc:
        error(str(exc))
        return 2

    work_dir = (args.work_dir if args.work_dir is not None else out_dir / "work").resolve()
    resources = Resources(
        nprocs=args.nprocs, omp_nthreads=args.omp_nthreads, mem_mb=args.mem_mb, work_dir=work_dir
    )
    try:
        summary = run_participant(
            cfg,
            bids_dir=bids_dir,
            out_dir=out_dir,
            units=units,
            resources=resources,
            argv=[PROG, *argv],
            verbosity=args.verbose,
        )
    except ConfigMismatchError as exc:
        error(str(exc))
        return 2
    except OSError as exc:
        # Task errors stay inside the executor; an OSError here comes from the run's own files
        # (setting up, logging, provenance), before or while the tasks run.
        error(f"the run stopped: {exc}")
        return 2
    print(
        f"{PROG}: done {summary.done}, skipped {summary.skipped}, failed {summary.failed}; "
        f"run directory {summary.run_dir}",
        file=sys.stderr,
    )
    subjects = sorted({unit.subject for unit in units})
    reports_ok = _write_reports(derivative_root(out_dir), subjects, lambda: summary.run_dir)
    return summary.exit_code if reports_ok else max(summary.exit_code, 1)


#: Marker of an argument that was not given; see `_ignored_group_options`.
_UNSET = object()


def _ignored_group_options(args: argparse.Namespace, argv: Sequence[str]) -> list[str]:
    """Return the options the group level does not use and that were given (plan R13).

    ``--nprocs`` and ``--omp-nthreads`` have a default value, so the namespace cannot tell a
    given ``--nprocs 1`` from no ``--nprocs`` at all. ``argv`` is therefore parsed a second
    time into a namespace that already holds `_UNSET` for those two: argparse fills a default
    only for an attribute that is absent, so what stays is what was given. The second parse
    cannot fail, because ``argv`` was parsed once already.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of a group-level run.
    argv : sequence of str
        The same arguments as given on the command line.

    Returns
    -------
    list of str
        The option strings, in the order of the parser, each at most once.
    """
    probe = argparse.Namespace(nprocs=_UNSET, omp_nthreads=_UNSET)
    build_parser().parse_args(list(argv), namespace=probe)
    return [
        option
        for option, given in (
            ("--task-id", args.task_id is not None),
            ("--run-id", args.run_id is not None),
            ("--bids-filter-file", args.bids_filter_file is not None),
            ("--set", bool(args.overrides)),
            ("--work-dir", args.work_dir is not None),
            ("--nprocs", probe.nprocs is not _UNSET),
            ("--omp-nthreads", probe.omp_nthreads is not _UNSET),
            ("--mem-mb", args.mem_mb is not None),
            ("--resource-monitor", args.resource_monitor),
            ("--skip-bids-validation", args.skip_bids_validation),
        )
        if given
    ]


def _group(args: argparse.Namespace, argv: Sequence[str]) -> int:
    """Run the group level and write the group report; requires the ``app`` extra.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments; ``--config`` is required and only ``--participant-label``,
        ``--session-id`` and ``--verbose`` are used besides it.
    argv : sequence of str
        The arguments as given, recorded in the provenance of the run.

    Returns
    -------
    int
        0 the run wrote ``group/`` and ``group.html``; 1 the report could not be written;
        2 the configuration or the participant output cannot be used, or the run hit a file
        system error of its own files (Ruling 20), in which case ``group/`` is unchanged.
    """
    from dirconn.io.derivatives import derivative_root
    from dirconn.reports.group import build_group_report
    from dirconn.workflows.group import run_group
    from dirconn.workflows.group_config import GroupConfigError, load_group_config
    from dirconn.workflows.group_inputs import GroupInputError

    for option in _ignored_group_options(args, argv):
        _warn(f"{option} is ignored at the group level")
    if args.config is None:
        error("the group level needs --config FILE, a configuration with a [group] section")
        return 2
    try:
        gcfg, ignored = load_group_config(args.config)
    except OSError as exc:
        error(f"cannot read configuration {args.config}: {exc.strerror or exc}")
        return 2
    except GroupConfigError as exc:  # the message names the file and [group]
        error(str(exc))
        return 2
    except ValueError as exc:  # includes TOML syntax and pydantic validation errors
        for message in config_errors(exc):
            error(f"configuration {args.config}: [group] {message}")
        return 2

    out_dir = args.out_dir.resolve()
    try:
        summary = run_group(
            gcfg,
            out_dir=out_dir,
            config_path=args.config,
            ignored_sections=ignored,
            participant_labels=args.participant_label,
            session_ids=args.session_id,
            argv=[PROG, *argv],
            verbosity=args.verbose,
        )
    except GroupInputError as exc:
        error(str(exc))
        return 2
    except OSError as exc:
        # A file system error of the run's own files, as in `_participant`: ``group/`` holds no
        # new result. After a blocked swap the new tables wait in ``group.tmp-<pid>/`` and
        # ``group.log`` says what to do (Ruling 20).
        error(f"the group run stopped: {exc}")
        return 2
    try:
        path = build_group_report(derivative_root(out_dir))
    except Exception:
        _crash(lambda: summary.run_dir, "crash-report-group.txt", "the group report")
        return 1
    print(f"{PROG}: group report {path}", file=sys.stderr)
    print(
        f"{PROG}: group done; {summary.n_subjects} subjects, {summary.n_tests} tests; "
        f"{summary.group_dir}",
        file=sys.stderr,
    )
    return summary.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``dirconn-bids`` command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Command line arguments without the program name; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        The exit code: 0 every task succeeded; 1 at least one task failed or a report could
        not be written; 2 invalid arguments, configuration or inputs, an output location the
        participant level refuses (``OUTPUT_DIR`` may not be ``BIDS_DIR`` or lie inside it
        outside ``BIDS_DIR/derivatives``; the group level does not check it, it only reads an
        output that a participant run made), a missing ``app`` extra, or a file system error of
        the run's own files; 3 BIDS validation failed.
        argparse errors exit with 2 through ``SystemExit``.

    Notes
    -----
    After a participant run the report of each subject of the run and the methods boilerplate
    are written (`dirconn.reports`); the run's task results are never touched by a report
    failure, which is written to ``crash-report-<subject>.txt`` in the run directory.
    ``--reports-only`` rebuilds the reports of ``--participant-label`` (default every subject
    of the output dataset) and the boilerplate; ``--boilerplate-only`` only the boilerplate.
    Both read the existing ``OUTPUT_DIR/dirconn`` only: no input discovery, no
    ``bids-validator``, no configuration check (``--config``, ``--set`` and the input filters
    are ignored with a warning), exit code 2 when the dataset does not exist, and failures leave
    crash files in ``logs/reports-<UTC time>-<pid>/``. Giving both exits with 2, and giving
    either one with the group level as well.

    The group level needs ``--config FILE`` with a ``[group]`` section and uses, besides it,
    only ``--participant-label``, ``--session-id`` and ``--verbose``; every other option of a
    run is ignored with one warning each, given value or not (plan R13). It reads
    ``OUTPUT_DIR/dirconn`` only: ``BIDS_DIR`` is neither read nor validated, the output
    location is not checked and `THREAD_VARIABLES` is not written. After
    `dirconn.workflows.group.run_group` the group report is written
    (`dirconn.reports.group.build_group_report`); a report failure leaves
    ``crash-report-group.txt`` in the run directory and gives the exit code 1, while a file
    system error of the run itself gives 2 and leaves ``group/`` unchanged (after a blocked
    replacement the new tables wait in ``group.tmp-<pid>/``, see ``group.log``). The last
    stderr line of a finished run is
    ``dirconn-bids: group done; <n> subjects, <m> tests; <group directory>``.

    At the participant level ``--omp-nthreads`` is written to `THREAD_VARIABLES` for the worker
    processes. The thread pools of this process are already set up (numpy is imported with
    dirconn), so with ``--nprocs 1`` it applies only to libraries that read the variables later.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        return _subcommand(argv)
    args = build_parser().parse_args(argv)

    if args.analysis_level != "group":  # the group level starts no workers (plan R13)
        for name in THREAD_VARIABLES:
            os.environ[name] = str(args.omp_nthreads)

    if args.reports_only and args.boilerplate_only:
        error("--reports-only and --boilerplate-only exclude each other")
        return 2
    if args.analysis_level == "group" and (args.reports_only or args.boilerplate_only):
        flag = "--reports-only" if args.reports_only else "--boilerplate-only"
        error(
            f"{flag} rebuilds the participant reports and the boilerplate; it cannot be used "
            "with the group level, which writes group.html on every run"
        )
        return 2
    if not require_app():
        return 2
    if args.analysis_level == "group":
        return _group(args, argv)
    if args.reports_only or args.boilerplate_only:
        return _reports_mode(args)
    return _participant(args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
