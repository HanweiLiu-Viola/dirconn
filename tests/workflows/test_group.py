"""The group-level run of ``dirconn.workflows.group.run_group``: output files, provenance, the
run directory below ``logs/`` and the whole replacement of ``group/`` (plan R17)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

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
from dirconn.workflows.group_inputs import collect_group_inputs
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

MATRIX = """
[[group.matrix]]
name = "trgcMatrix"
measure = "ssgctr"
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
        "desc-direction_stats.tsv",
        "desc-direction_values.tsv",
        "desc-trgcMatrix_zeroMedOff_matrix.tsv",
        "desc-trgcMatrix_MedOnMinusMedOff_matrix.tsv",
        "provenance.json",
    }
    prov = json.loads((summary.group_dir / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov) == PROVENANCE_KEYS

    # Every result of every subject and condition; paths relative to root; digests of the bytes.
    assert len(prov["Inputs"]) == N_SUBJECTS * len(CONDITIONS)
    for entry in prov["Inputs"]:
        assert set(entry) >= {"Sidecar", "Sha256", "Edges", "EdgesSha256", "TaskKey"}
        assert entry["Sha256"] == _sha256(root / entry["Sidecar"])
        assert entry["EdgesSha256"] == _sha256(root / entry["Edges"])
        assert entry["TaskKey"].endswith(f":{entry['Condition']}:ssgctr")
    assert len(prov["DesignRecords"]) == N_SUBJECTS
    for entry in prov["DesignRecords"]:
        assert entry["Sha256"] == _sha256(root / entry["Path"])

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


def test_tsv_round_trip(tmp_path):
    out = tmp_path / "out"
    root = make_group_output(out, subjects=_subjects())
    config = _config(tmp_path / "group.toml")
    summary = _run(out, config)

    # The same tables in memory, from the same inputs.
    gcfg, _ = load_group_config(config)
    inputs = collect_group_inputs(root, gcfg, ["ssgctr"])
    exclusions = read_exclusions(None, inputs)
    table = subject_table(inputs, parse_measure("ssgctr"), exclusions)
    family = gcfg.family[0]
    stats, _ = family_stats({"ssgctr": region_values(table, family)}, family)
    panels, _, _ = matrix_panels(inputs, gcfg.matrix[0], exclusions)

    back = read_edges(summary.group_dir / "desc-direction_stats.tsv")
    assert stats["p"].notna().all()
    for column in ("p", "p_adj", "median", "q1", "q3", "mean", "rbc"):
        assert np.array_equal(
            back[column].to_numpy(float), stats[column].to_numpy(float), equal_nan=True
        ), column
    for label, panel in panels.items():
        back = read_edges(summary.group_dir / f"desc-trgcMatrix_{label}_matrix.tsv")
        for column in ("p", "p_adj", "median", "q1", "q3", "rbc"):
            assert np.array_equal(
                back[column].to_numpy(float), panel[column].to_numpy(float), equal_nan=True
            ), (label, column)
    back = read_edges(summary.group_dir / "desc-ssgctr_subjects.tsv")
    assert np.array_equal(back["value"].to_numpy(float), table["value"].to_numpy(float))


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
    config = _config(tmp_path / "group.toml")
    first = _run(out, config)
    before = _tree(first.group_dir)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(group_module, "matrix_panels", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _run(out, config)
    assert _tree(root / "group") == before
    assert not list(root.glob("group.old-*"))
    # Plan R17: the temporary directory of the failed run stays for inspection.
    assert [p.name for p in root.glob("group.tmp-*")] == [f"group.tmp-{os.getpid()}"]
    assert len(list((root / "logs").glob("group-run-*"))) == 2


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


def test_no_test_with_five_subjects_warns_and_exits_zero(tmp_path):
    out = tmp_path / "out"
    make_group_output(out, subjects=_subjects(n=3))
    summary = _run(out, _config(tmp_path / "group.toml"))
    assert summary.exit_code == 0
    assert summary.n_tests == 0
    assert summary.n_subjects == 3
    log = (summary.run_dir / "group.log").read_text(encoding="utf-8")
    assert "WARNING" in log
    assert "no test" in log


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
