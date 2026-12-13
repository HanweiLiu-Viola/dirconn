"""The group-level run of ``dirconn.workflows.group.run_group``: output files, provenance, the
run directory below ``logs/`` and the whole replacement of ``group/`` (plan R17)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
import pytest

from dirconn.io.derivatives import read_edges
from dirconn.workflows import group as group_module
from dirconn.workflows.group import GroupSummary, run_group
from dirconn.workflows.group_config import (
    exclude_nodes_path,
    group_config_hash,
    load_group_config,
)
from dirconn.workflows.group_inputs import GroupInputError, collect_group_inputs
from dirconn.workflows.group_stats import (
    family_stats,
    matrix_panels,
    read_exclusions,
    region_values,
    subject_table,
)
from dirconn.workflows.log import close_logging
from dirconn.workflows.measures import parse_measure
from tests.workflows._group_fixture import (
    CONDITIONS,
    NODES,
    SubjectSpec,
    make_group_output,
    result_files,
)

N_SUBJECTS = 6

FAMILY = """
[[group.family]]
name = "direction"
measures = {measures}
band = "beta"
sources = ["M1"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["zero:MedOff", "MedOn-MedOff"]
correction = "fdr_bh"
exploratory = false
"""

# The measure of the matrix is in no family (the default family measure is ssgctr), so the
# subject table of net(ssgc) exists only because run_group collects the matrix measures too.
MATRIX = """
[[group.matrix]]
name = "trgcMatrix"
measure = "net(ssgc)"
band = "beta"
nodes = "all"
tests = ["zero:MedOff", "MedOn-MedOff"]
correction = "fdr_bh"
exploratory = true
"""

PROVENANCE_KEYS = {
    "AnalysisHash",
    "Argv",
    "DesignRecords",
    "ExcludeNodes",
    "Excluded",
    "Finished",
    "GroupConfigHash",
    "IgnoredSections",
    "Inputs",
    "Started",
    "Tests",
    "Versions",
}


@pytest.fixture(autouse=True)
def _close_logging():
    yield
    close_logging()


def _values(seed: int) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Random band values of one subject: ``ssgc`` positive, ``ssgctr`` antisymmetric."""
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    n = len(NODES)
    for condition in CONDITIONS:
        plain = rng.uniform(0.1, 1.0, (n, n))
        np.fill_diagonal(plain, 0.0)
        contrast = rng.normal(0.0, 1.0, (n, n))
        contrast = contrast - contrast.T
        out[(condition, "ssgc")] = {"beta": plain}
        out[(condition, "ssgctr")] = {"beta": contrast}
    return out


def _subjects(n: int = N_SUBJECTS, **extra: SubjectSpec) -> dict[str, SubjectSpec]:
    subjects = {f"{k:02d}": SubjectSpec(values=_values(k)) for k in range(1, n + 1)}
    subjects.update(extra)
    return subjects


def _config(
    path: Path,
    *,
    measures: tuple[str, ...] = ("ssgctr",),
    matrix: bool = True,
    exclusions: str | None = None,
) -> Path:
    """Write a configuration file with a participant section and a ``[group]`` section."""
    lines = ['[estimation]\nmethods = ["gc"]\n\n[group]\nconditions = ["MedOff", "MedOn"]\n']
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusions is not None:
        (path.parent / "exclusions.tsv").write_text(exclusions, encoding="utf-8", newline="\n")
        lines.append('exclude_nodes = "exclusions.tsv"\n')
    lines.append(FAMILY.format(measures=json.dumps(list(measures))))
    if matrix:
        lines.append(MATRIX)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


def _run(out: Path, config: Path, **kwargs) -> GroupSummary:
    gcfg, ignored = load_group_config(config)
    return run_group(
        gcfg,
        out_dir=out,
        config_path=config,
        ignored_sections=ignored,
        argv=["dirconn-bids", "bids", str(out), "group", "--config", str(config)],
        **kwargs,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_relative_posix(*paths: str) -> None:
    """Assert provenance paths are relative to the derivatives root and use ``/``."""
    for path in paths:
        assert "\\" not in path, path
        assert not PurePosixPath(path).is_absolute(), path
        assert not PureWindowsPath(path).is_absolute(), path
        assert not PureWindowsPath(path).drive, path


def _text_table(path: Path) -> pd.DataFrame:
    """Read a TSV with every cell as written (``n/a`` stays text)."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def test_outputs_and_provenance(tmp_path):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    config = _config(tmp_path / "cfg" / "group.toml", exclusions="participant_id\tnode\treason\n")
    summary = _run(out, config)

    assert summary.exit_code == 0
    assert summary.group_dir == root / "group"
    assert summary.n_subjects == N_SUBJECTS
    assert {p.name for p in summary.group_dir.iterdir()} == {
        "desc-ssgctr_subjects.tsv",
        # The matrix measure net(ssgc) is in no family; its subject table is written all the same.
        "desc-ssgcNet_subjects.tsv",
        "desc-direction_stats.tsv",
        "desc-direction_values.tsv",
        "desc-trgcMatrix_zeroMedOff_matrix.tsv",
        "desc-trgcMatrix_MedOnMinusMedOff_matrix.tsv",
        "provenance.json",
    }
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov) == PROVENANCE_KEYS

    # Every result of every subject, condition and desc; relative paths; digests of the bytes.
    # Two descs: ssgctr of the family and ssgc of the matrix measure net(ssgc).
    assert len(prov["Inputs"]) == N_SUBJECTS * len(CONDITIONS) * 2
    assert {entry["Desc"] for entry in prov["Inputs"]} == {"ssgc", "ssgctr"}
    for entry in prov["Inputs"]:
        assert set(entry) >= {"Sidecar", "Sha256", "Edges", "EdgesSha256", "TaskKey"}
        assert entry["Sha256"] == _sha256(root / entry["Sidecar"])
        assert entry["EdgesSha256"] == _sha256(root / entry["Edges"])
        assert entry["TaskKey"].endswith(f":{entry['Condition']}:{entry['Desc']}")
        assert entry["Session"] is None
        _assert_relative_posix(entry["Sidecar"], entry["Edges"])
    assert len(prov["DesignRecords"]) == N_SUBJECTS
    for entry in prov["DesignRecords"]:
        assert entry["Sha256"] == _sha256(root / entry["Path"])
        _assert_relative_posix(entry["Path"])

    gcfg, ignored = load_group_config(config)
    assert prov["GroupConfigHash"] == group_config_hash(gcfg)
    assert prov["IgnoredSections"] == ignored == ["estimation"]
    assert prov["Argv"][-2:] == ["--config", str(config)]
    assert set(prov["Versions"]) == {"dirconn", "python", "numpy", "scipy", "pandas"}
    # Ruling 6: the resolved path (machine-specific), the path as written, the table's digest.
    exclusions = exclude_nodes_path(gcfg, config)
    assert exclusions is not None
    assert prov["ExcludeNodes"] == {
        "Path": exclusions.as_posix(),
        "Written": "exclusions.tsv",
        "Sha256": _sha256(exclusions),
    }
    assert "\\" not in prov["ExcludeNodes"]["Path"]
    # 2 family tests x 1 hypothesis, then one entry per matrix test.
    assert [t.get("FamilyId", t.get("Matrix")) for t in prov["Tests"]] == [
        "direction/ipsi/ssgctr/zero:MedOff",
        "direction/ipsi/ssgctr/MedOn-MedOff",
        "trgcMatrix",
        "trgcMatrix",
    ]
    assert prov["Excluded"] == {"Subjects": {}, "Results": [], "Nodes": [], "Tests": {}}

    stats = read_edges(summary.group_dir / "desc-direction_stats.tsv")
    assert summary.n_tests == int(stats["p"].notna().sum()) + sum(
        int(
            read_edges(summary.group_dir / f"desc-trgcMatrix_{t}_matrix.tsv")
            .query("i < j")["p"]
            .notna()
            .sum()
        )
        for t in ("zeroMedOff", "MedOnMinusMedOff")
    )
    assert summary.n_tests > 0

    # The run directory: log, provenance copy, configuration copy.
    run_dir = summary.run_dir
    assert run_dir.parent == root / "logs"
    assert run_dir.name.startswith("group-run-")
    assert run_dir.name.endswith(f"-{os.getpid()}")
    assert {p.name for p in run_dir.iterdir()} == {
        "group.log",
        "provenance.json",
        "group_config.toml",
    }
    assert (run_dir / "group_config.toml").read_bytes() == config.read_bytes()
    assert (run_dir / "provenance.json").read_bytes() == (
        summary.group_dir / "provenance.json"
    ).read_bytes()
    log = (run_dir / "group.log").read_text(encoding="utf-8")
    assert "estimation" in log
    # Nothing else below root: no dirconn.toml rewrite, no stray temporary directory.
    assert not list(root.glob("group.*"))


def test_tsv_layout(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    summary = _run(out, _config(tmp_path / "group.toml"))
    group_dir = summary.group_dir

    raw = (group_dir / "desc-direction_stats.tsv").read_bytes()
    assert b"\r" not in raw
    header = raw.split(b"\n", 1)[0].decode().split("\t")
    assert header[:4] == ["family_id", "family", "index", "family_size"]
    stats = read_edges(group_dir / "desc-direction_stats.tsv")
    assert stats["exploratory"].tolist() == [False, False]
    # n_zero and n_ties are integers in the file (nullable Int64 in memory).
    assert stats["n_zero"].dtype.kind == "i"

    subjects = _text_table(group_dir / "desc-ssgctr_subjects.tsv")
    assert subjects.columns[0] == "participant_id"
    # Missing text is written as n/a (no session, not excluded).
    assert set(subjects["session"]) == {"n/a"}
    assert set(subjects["excluded"]) == {"n/a"}

    values = _text_table(group_dir / "desc-direction_values.tsv")
    assert values.columns.tolist()[:3] == ["measure", "participant_id", "condition"]
    assert set(values["measure"]) == {"ssgctr"}
    assert len(values) == N_SUBJECTS * len(CONDITIONS)

    panel = read_edges(group_dir / "desc-trgcMatrix_zeroMedOff_matrix.tsv")
    assert len(panel) == len(NODES) ** 2
    assert panel.columns[:4].tolist() == ["i", "j", "source", "target"]


def _same_floats(a: pd.Series, b: pd.Series) -> bool:
    """Equal values (NaN equal to NaN) and the same sign bits, so ``-0.0`` differs from ``0.0``."""
    x, y = a.to_numpy(float), b.to_numpy(float)
    return np.array_equal(x, y, equal_nan=True) and np.array_equal(np.signbit(x), np.signbit(y))


def test_tsv_round_trip(tmp_path):
    out = tmp_path / "out"
    # One edge of sub-01 is -0.0 (its reverse 0.0): the sign of zero must survive the file.
    values = _values(1)
    contrast = values[("MedOff", "ssgctr")]["beta"]
    contrast[0, 1], contrast[1, 0] = -0.0, 0.0
    subjects = _subjects(**{"01": SubjectSpec(values=values)})
    root = make_group_output(out, subjects=subjects)
    config = _config(tmp_path / "group.toml")
    summary = _run(out, config)

    # The same tables in memory, from the same inputs.
    gcfg, _ = load_group_config(config)
    # Both descs: ssgctr of the family, and ssgc for the matrix measure net(ssgc).
    inputs = collect_group_inputs(root, gcfg, ["ssgctr", "ssgc"])
    exclusions = read_exclusions(None, inputs)
    table = subject_table(inputs, parse_measure("ssgctr"), exclusions)
    family = gcfg.family[0]
    stats, _ = family_stats({"ssgctr": region_values(table, family)}, family)
    panels, _, _ = matrix_panels(inputs, gcfg.matrix[0], exclusions)

    back = read_edges(summary.group_dir / "desc-direction_stats.tsv")
    assert stats["p"].notna().all()
    for column in ("p", "p_adj", "median", "q1", "q3", "mean", "rbc"):
        assert _same_floats(back[column], stats[column]), column
    for label, panel in panels.items():
        back = read_edges(summary.group_dir / f"desc-trgcMatrix_{label}_matrix.tsv")
        for column in ("p", "p_adj", "median", "q1", "q3", "mean", "rbc"):
            assert _same_floats(back[column], panel[column]), (label, column)
    value = table["value"].to_numpy(float)
    assert ((value == 0) & np.signbit(value)).any()
    back = read_edges(summary.group_dir / "desc-ssgctr_subjects.tsv")
    assert _same_floats(back["value"], table["value"])


def test_participant_files_are_untouched(tmp_path):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    watched = [p for p in sorted(root.rglob("*")) if p.is_file()]
    before = {p: _sha256(p) for p in watched}
    _run(out, _config(tmp_path / "group.toml"))
    assert {p: _sha256(p) for p in watched} == before
    new = {p.relative_to(root).parts[0] for p in root.rglob("*") if p.is_file()} - {
        p.relative_to(root).parts[0] for p in watched
    }
    assert new == {"group", "logs"}


def test_rerun_replaces_group_dir(tmp_path):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    first = _run(out, _config(tmp_path / "a" / "group.toml", measures=("ssgctr", "ssgc")))
    assert (first.group_dir / "desc-ssgc_subjects.tsv").is_file()

    second = _run(out, _config(tmp_path / "b" / "group.toml", measures=("ssgctr",)))
    assert second.group_dir == first.group_dir
    assert not (second.group_dir / "desc-ssgc_subjects.tsv").exists()
    assert (second.group_dir / "desc-ssgctr_subjects.tsv").is_file()
    assert not list(root.glob("group.tmp-*"))
    assert not list(root.glob("group.old-*"))
    runs = sorted(p.name for p in (root / "logs").glob("group-run-*"))
    assert len(runs) == 2
    assert second.run_dir != first.run_dir


def test_failure_keeps_the_previous_group_dir(tmp_path, monkeypatch):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    first = _run(out, _config(tmp_path / "a" / "group.toml"))
    before = _tree(first.group_dir)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(group_module, "matrix_panels", boom)
    # Another configuration: a run writing into group/ would leave desc-ssgc_subjects.tsv.
    with pytest.raises(RuntimeError, match="boom"):
        _run(out, _config(tmp_path / "b" / "group.toml", measures=("ssgctr", "ssgc")))
    assert not _file_handlers()
    assert _tree(root / "group") == before
    assert not list(root.glob("group.old-*"))
    # Plan R17: the temporary directory of the failed run stays for inspection.
    assert [p.name for p in root.glob("group.tmp-*")] == [f"group.tmp-{os.getpid()}"]
    runs = sorted((root / "logs").glob("group-run-*"))
    assert len(runs) == 2
    # The traceback is in the log of the failed run (DEBUG level).
    assert any("RuntimeError: boom" in (r / "group.log").read_text("utf-8") for r in runs)


def _file_handlers() -> list[logging.Handler]:
    logger = logging.getLogger("dirconn")
    return [h for h in logger.handlers if isinstance(h, logging.FileHandler)]


@pytest.mark.parametrize("blocked", ["first", "second"])
def test_a_blocked_swap_keeps_group_dir_and_says_why(tmp_path, monkeypatch, blocked):
    """Ruling 17: a rename that fails (a file held open on Windows) is logged and re-raised."""
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    first = _run(out, _config(tmp_path / "a" / "group.toml"))
    before = _tree(first.group_dir)
    group_dir = root / "group"
    real = os.replace

    def replace(src, dst):
        # first: group/ -> group.old-<pid>; second: group.tmp-<pid> -> group/
        if (blocked == "first" and Path(src) == group_dir) or (
            blocked == "second" and Path(dst) == group_dir and "tmp" in Path(src).name
        ):
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(group_module.os, "replace", replace)
    with pytest.raises(PermissionError):
        _run(out, _config(tmp_path / "b" / "group.toml", measures=("ssgctr", "ssgc")))
    monkeypatch.undo()

    assert not _file_handlers()
    # The second rename failed: the old directory was renamed back (rollback).
    assert _tree(group_dir) == before
    assert not list(root.glob("group.old-*"))
    tmp = root / f"group.tmp-{os.getpid()}"
    assert (tmp / "desc-ssgc_subjects.tsv").is_file()
    # The failed run wrote no provenance copy.
    (failed,) = [
        p for p in (root / "logs").glob("group-run-*") if not (p / "provenance.json").exists()
    ]
    log = (failed / "group.log").read_text(encoding="utf-8")
    error = next(line for line in log.splitlines() if " ERROR " in line)
    assert str(group_dir) in error
    assert "Close the files" in error
    assert str(tmp) in error


def test_an_error_after_the_run_dir_is_in_the_log(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    rows = "participant_id\tnode\treason\nsub-01\tSMA-L\tnoisy\n"
    with pytest.raises(GroupInputError, match="SMA-L"):
        _run(out, _config(tmp_path / "group.toml", exclusions=rows))
    (run_dir,) = (out / "dirconn" / "logs").glob("group-run-*")
    log = (run_dir / "group.log").read_text(encoding="utf-8")
    assert "GroupInputError" in log
    assert "SMA-L" in log


def test_leftovers_of_other_runs_are_reported_and_kept(tmp_path):
    """Ruling 18: group.tmp-* and group.old-* of other process ids stay, with a warning."""
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    _run(out, _config(tmp_path / "group.toml"))
    others = [root / "group.tmp-99999", root / "group.old-99998"]
    for path in others:
        path.mkdir()
        (path / "x.tsv").write_text("x\n", encoding="utf-8")
    summary = _run(out, _config(tmp_path / "group.toml"))
    log = (summary.run_dir / "group.log").read_text(encoding="utf-8")
    for path in others:
        assert (path / "x.tsv").is_file()
        assert any(" WARNING " in line and str(path) in line for line in log.splitlines())


def test_leftovers_of_this_process_id_are_deleted(tmp_path):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    _run(out, _config(tmp_path / "group.toml"))
    mine = [root / f"group.tmp-{os.getpid()}", root / f"group.old-{os.getpid()}"]
    for path in mine:
        path.mkdir()
        (path / "stray.tsv").write_text("x\n", encoding="utf-8")
    summary = _run(out, _config(tmp_path / "group.toml"))
    assert not any(path.exists() for path in mine)
    assert not (summary.group_dir / "stray.tsv").exists()


def test_a_lone_group_old_is_refused(tmp_path):
    """Ruling 18: without group/, a group.old-* may be the only complete copy; keep it."""
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    first = _run(out, _config(tmp_path / "group.toml"))
    lone = root / f"group.old-{os.getpid()}"
    os.replace(first.group_dir, lone)
    before = _tree(lone)
    with pytest.raises(GroupInputError, match="Rename it back"):
        _run(out, _config(tmp_path / "group.toml"))
    assert _tree(lone) == before
    assert not (root / "group").exists()
    assert not list(root.glob("group.tmp-*"))


def test_skipped_and_problem_subjects_are_in_the_provenance(tmp_path):
    """Ruling 10: a skipped plan and a missing or stale result are listed for the tests."""
    out = tmp_path / "out"
    skipped = "design_skipped: too little valid data"
    root = make_group_output(
        out, subjects=_subjects(**{"07": SubjectSpec(skipped="too little valid data")})
    )
    # sub-02 has no MedOn result; sub-03's MedOff result is stale.
    files = result_files(root, "02", "MedOn", "ssgctr")
    for path in (files.nc, files.json, files.edges):
        assert path is not None
        path.unlink()
    sidecar = result_files(root, "03", "MedOff", "ssgctr").json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    summary = _run(out, _config(tmp_path / "group.toml", matrix=False))
    # n_subjects counts the skipped subject too.
    assert summary.n_subjects == 7
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    zero, diff = prov["Tests"]
    assert zero["FamilyId"] == "direction/ipsi/ssgctr/zero:MedOff"
    assert zero["Excluded"] == {"sub-03": "stale_result", "sub-07": skipped}
    assert zero["Included"] == ["sub-01", "sub-02", "sub-04", "sub-05", "sub-06"]
    assert diff["Excluded"] == {
        "sub-02": "missing_result",
        "sub-03": "stale_result",
        "sub-07": skipped,
    }
    assert diff["Included"] == ["sub-01", "sub-04", "sub-05", "sub-06"]

    assert prov["Excluded"]["Subjects"] == {"sub-07": skipped}
    assert prov["Excluded"]["Results"] == [
        {
            "Participant": "sub-02",
            "Condition": "MedOn",
            "Desc": "ssgctr",
            "Reason": "missing_result",
        },
        {
            "Participant": "sub-03",
            "Condition": "MedOff",
            "Desc": "ssgctr",
            "Reason": "stale_result",
        },
    ]
    assert prov["Excluded"]["Tests"] == {
        "sub-02": ["missing_result"],
        "sub-03": ["stale_result"],
        "sub-07": [skipped],
    }
    # The stale and missing results are not inputs; the skipped subject has a design record.
    sidecars = {entry["Sidecar"] for entry in prov["Inputs"]}
    assert sidecar.relative_to(root).as_posix() not in sidecars
    assert len(prov["Inputs"]) == 6 * 2 - 2
    assert len(prov["DesignRecords"]) == 7
    # The stats table counts the vector: n = 5 for zero, 4 for the difference.
    stats = read_edges(summary.group_dir / "desc-direction_stats.tsv")
    assert stats["n"].tolist() == [5, 4]


def test_node_exclusions_are_in_the_provenance(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    rows = "participant_id\tnode\treason\nsub-01\tSTN-L\tnoisy\nsub-01\tSTN-R\tnoisy\n"
    summary = _run(out, _config(tmp_path / "group.toml", matrix=False, exclusions=rows))
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["Excluded"]["Nodes"] == [
        {"Participant": "sub-01", "Node": "STN-L", "Reason": "noisy"},
        {"Participant": "sub-01", "Node": "STN-R", "Reason": "noisy"},
    ]
    assert prov["Tests"][0]["Excluded"] == {"sub-01": "excluded_node"}
    assert prov["Excluded"]["Tests"] == {"sub-01": ["excluded_node"]}


def test_exclusions_digest_is_of_the_bytes_read(tmp_path, monkeypatch):
    """M4: the table is hashed when it is read, not after the computation."""
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    rows = "participant_id\tnode\treason\nsub-01\tSTN-L\tnoisy\n"
    config = _config(tmp_path / "group.toml", exclusions=rows)
    table = tmp_path / "exclusions.tsv"
    read = _sha256(table)
    real = group_module.matrix_panels

    def edit_then_run(*args, **kwargs):
        table.write_text(rows + "sub-02\tSTN-L\tnoisy\n", encoding="utf-8", newline="\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(group_module, "matrix_panels", edit_then_run)
    summary = _run(out, config)
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["ExcludeNodes"]["Sha256"] == read != _sha256(table)


def test_no_test_with_five_subjects_warns_and_exits_zero(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects(n=3))
    summary = _run(out, _config(tmp_path / "group.toml"))
    assert summary.exit_code == 0
    assert summary.n_tests == 0
    assert summary.n_subjects == 3
    log = (summary.run_dir / "group.log").read_text(encoding="utf-8")
    warning = next(line for line in log.splitlines() if " WARNING " in line)
    # The text covers both reasons for no p-value: n < 5 and all differences zero (R8).
    assert "no test has a p-value" in warning
    assert "fewer than five subjects" in warning
    assert "every difference is zero" in warning


def test_sessions_are_in_the_provenance(tmp_path):
    out = tmp_path / "out"
    subjects = {
        f"{k:02d}": SubjectSpec(values=_values(k), sessions=("1",))
        for k in range(1, N_SUBJECTS + 1)
    }
    root = make_group_output(out, subjects=subjects)
    summary = _run(out, _config(tmp_path / "group.toml", matrix=False))
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert {entry["Session"] for entry in prov["Inputs"]} == {"ses-1"}
    for entry in prov["DesignRecords"]:
        assert entry["Path"].startswith(f"{entry['Participant']}/ses-1/")
        assert entry["Sha256"] == _sha256(root / entry["Path"])
    assert set(_text_table(summary.group_dir / "desc-ssgctr_subjects.tsv")["session"]) == {"ses-1"}


def test_filters_reach_the_inputs(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    summary = _run(out, _config(tmp_path / "group.toml"), participant_labels=["01", "sub-02"])
    assert summary.n_subjects == 2
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert {entry["Participant"] for entry in prov["DesignRecords"]} == {"sub-01", "sub-02"}


def test_logging_is_closed_after_the_run(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects())
    _run(out, _config(tmp_path / "group.toml"))
    logger = logging.getLogger("dirconn")
    assert not [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
