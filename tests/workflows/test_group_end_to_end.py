"""End-to-end test of the participant and the group level on the synthetic paired design.

The module fixture runs ``dirconn-bids`` four times over one copy of ``tests/fixtures/bids_design``
(participant, group, participant again, group with one family removed) and snapshots what each
run produced. Every test then reads a snapshot, so the order of the tests does not matter.

The configuration, the exclusions table and the compared columns live in ``tools/make_golden.py``,
so the golden file and this test cannot drift apart.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.reports._offline import assert_offline

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "golden" / "bids_design_group.json"

#: The name of the family the second group run drops.
DROPPED_FAMILY = "medicationContra"

#: Every file of ``group/`` after the first group run.
EXPECTED_GROUP_FILES = frozenset(
    [
        "provenance.json",
        *(
            f"desc-{family}_{kind}.tsv"
            for family in (
                "directionTrgc",
                "directionNet",
                "medication",
                "directionTrgcContra",
                "directionNetContra",
                "medicationContra",
            )
            for kind in ("stats", "values")
        ),
        *(
            f"desc-{measure}_subjects.tsv"
            for measure in ("ssgc", "ssgcNet", "ssgcReverse", "ssgctr")
        ),
        *(f"desc-trgcMatrix_{test}_matrix.tsv" for test in ("zeroA", "zeroB", "BMinusA")),
    ]
)

#: Subprocess options: decode as UTF-8 whatever the console code page.
_TEXT = {
    "capture_output": True,
    "text": True,
    "encoding": "utf-8",
    "errors": "replace",
    "env": {**os.environ, "PYTHONIOENCODING": "utf-8"},
}


def _load_tool():
    spec = importlib.util.spec_from_file_location("make_golden", ROOT / "tools" / "make_golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_golden = _load_tool()


def _cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "dirconn.cli.run", *map(str, args)], timeout=1800, **_TEXT
    )


def _digests(root: Path) -> dict[str, str]:
    """Return ``{relative posix path: sha256}`` of every file below the ``sub-*`` directories."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.glob("sub-*/**/*"))
        if path.is_file()
    }


def _read_table(path: Path) -> pd.DataFrame:
    """Read a group table with every column as text (``n/a`` is the only missing value)."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=["n/a"])


def _without_family(section: str, name: str) -> str:
    """Return the ``[group]`` section without the block named ``name``."""
    blocks = section.split("\n[[")
    kept = [block for block in blocks if f'name = "{name}"' not in block]
    assert len(kept) == len(blocks) - 1, name
    return "\n[[".join(kept)


@dataclass(frozen=True)
class GroupEndToEnd:
    """What the four command-line runs of `end_to_end` produced.

    Attributes
    ----------
    root : Path
        The derivatives root, ``OUTPUT_DIR/dirconn``.
    participant, group, rerun, regroup : subprocess.CompletedProcess
        The four runs, in the order they were made.
    files : frozenset of str
        File names of ``group/`` after the first group run.
    files_after : frozenset of str
        File names of ``group/`` after the second group run.
    tables : dict
        `tools/make_golden.py`'s ``group_tables`` of the first group run.
    provenance : dict
        ``group/provenance.json`` of the first group run.
    values : dict of str to pandas.DataFrame
        ``desc-<family>_values.tsv`` of the first group run, per family name.
    stats : dict of str to pandas.DataFrame
        ``desc-<family>_stats.tsv`` of the first group run, per family name.
    matrices : dict of str to pandas.DataFrame
        ``desc-trgcMatrix_<test>_matrix.tsv`` of the first group run, per test label.
    report : str
        ``group.html`` of the first group run.
    rerun_tasks : dict
        The task counts of the second participant run.
    digests : tuple of dict
        ``sub-*`` file digests after the first group run, after the participant rerun and after
        the second group run.
    """

    root: Path
    participant: subprocess.CompletedProcess[str]
    group: subprocess.CompletedProcess[str]
    rerun: subprocess.CompletedProcess[str]
    regroup: subprocess.CompletedProcess[str]
    files: frozenset[str]
    files_after: frozenset[str]
    tables: dict[str, list[dict[str, object]]]
    provenance: dict[str, object]
    values: dict[str, pd.DataFrame]
    stats: dict[str, pd.DataFrame]
    matrices: dict[str, pd.DataFrame]
    report: str
    rerun_tasks: dict[str, int]
    digests: tuple[dict[str, str], dict[str, str], dict[str, str]]


@pytest.fixture(scope="module")
def end_to_end(bids_design: Path, tmp_path_factory: pytest.TempPathFactory) -> GroupEndToEnd:
    """Run participant, group, participant again and group with one family less."""
    tmp = tmp_path_factory.mktemp("bids_design")
    bids = tmp / "bids_design"
    shutil.copytree(bids_design, bids)
    config = make_golden.write_group_config(tmp / "config")
    out = tmp / "out"
    root = out / "dirconn"

    participant = _cli(bids, out, "participant", "--config", config, "--skip-bids-validation")
    group = _cli(bids, out, "group", "--config", config)

    directory = root / "group"
    files = (
        frozenset(path.name for path in directory.iterdir()) if directory.is_dir() else frozenset()
    )
    tables = make_golden.group_tables(root) if directory.is_dir() else {}
    provenance = (
        json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        if (directory / "provenance.json").is_file()
        else {}
    )
    values = {
        path.name.removeprefix("desc-").removesuffix("_values.tsv"): _read_table(path)
        for path in sorted(directory.glob("desc-*_values.tsv"))
    }
    stats = {
        path.name.removeprefix("desc-").removesuffix("_stats.tsv"): _read_table(path)
        for path in sorted(directory.glob("desc-*_stats.tsv"))
    }
    matrices = {
        path.name.removeprefix("desc-trgcMatrix_").removesuffix("_matrix.tsv"): _read_table(path)
        for path in sorted(directory.glob("desc-trgcMatrix_*_matrix.tsv"))
    }
    page = root / "group.html"
    report = page.read_text(encoding="utf-8") if page.is_file() else ""
    first = _digests(root)

    rerun = _cli(bids, out, "participant", "--config", config, "--skip-bids-validation")
    run_dirs = sorted((root / "logs").glob("run-*"))
    record = json.loads((run_dirs[-1] / "provenance.json").read_text(encoding="utf-8"))
    second = _digests(root)

    reduced = tmp / "config" / "group2.toml"
    reduced.write_text(
        make_golden.GROUP_PARTICIPANT_TOML
        + "\n"
        + _without_family(make_golden.GROUP_SECTION, DROPPED_FAMILY),
        encoding="utf-8",
    )
    regroup = _cli(bids, out, "group", "--config", reduced)
    files_after = (
        frozenset(path.name for path in directory.iterdir()) if directory.is_dir() else frozenset()
    )
    third = _digests(root)

    return GroupEndToEnd(
        root=root,
        participant=participant,
        group=group,
        rerun=rerun,
        regroup=regroup,
        files=files,
        files_after=files_after,
        tables=tables,
        provenance=provenance,
        values=values,
        stats=stats,
        matrices=matrices,
        report=report,
        rerun_tasks=record["tasks"],
        digests=(first, second, third),
    )


def test_exit_codes_and_outputs(end_to_end: GroupEndToEnd):
    assert end_to_end.participant.returncode == 0, end_to_end.participant.stderr
    assert end_to_end.group.returncode == 0, end_to_end.group.stderr
    assert end_to_end.files == EXPECTED_GROUP_FILES
    assert (end_to_end.root / "group.html").is_file()
    # the group level reads only [group] and says which sections it ignored
    assert "estimation" in end_to_end.provenance["IgnoredSections"]
    lines = end_to_end.group.stderr.strip().splitlines()
    assert lines[-2].endswith("group.html")
    assert lines[-1] == (
        f"dirconn-bids: group done; 7 subjects, 70 tests; {end_to_end.root / 'group'}"
    )
    # no option was given besides --config, so nothing is warned about
    assert "dirconn-bids: warning: " not in end_to_end.group.stderr


def test_rerun_skips_everything(end_to_end: GroupEndToEnd):
    assert end_to_end.rerun.returncode == 0, end_to_end.rerun.stderr
    assert end_to_end.rerun_tasks == {"done": 0, "skipped": 24, "failed": 0}
    assert "done 0, skipped 24, failed 0" in end_to_end.rerun.stderr
    # every result file of the first run is still there with its first bytes; the rerun rebuilds
    # the reports, so the overview figure of each subject is written again
    results = {
        name: digest for name, digest in end_to_end.digests[0].items() if "/figures/" not in name
    }
    assert {
        name: digest for name, digest in end_to_end.digests[1].items() if "/figures/" not in name
    } == results
    assert results


def test_group_config_change_leaves_participant_files(end_to_end: GroupEndToEnd):
    assert end_to_end.regroup.returncode == 0, end_to_end.regroup.stderr
    assert end_to_end.digests[2] == end_to_end.digests[1]
    assert end_to_end.digests[2]  # the comparison is not of two empty mappings
    dropped = {f"desc-{DROPPED_FAMILY}_stats.tsv", f"desc-{DROPPED_FAMILY}_values.tsv"}
    assert end_to_end.files_after == EXPECTED_GROUP_FILES - dropped


def test_provenance_fields(end_to_end: GroupEndToEnd):
    record = end_to_end.provenance
    assert set(record) == {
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
    assert set(record["Excluded"]) == {"Subjects", "Results", "Nodes", "Tests"}
    assert set(record["Versions"]) == {"dirconn", "python", "numpy", "scipy", "pandas"}
    # sub-07 is too short, so the design planning skipped it
    assert set(record["Excluded"]["Subjects"]) == {"sub-07"}
    assert record["Excluded"]["Subjects"]["sub-07"].startswith(
        "design_skipped: too little valid data: "
    )
    # the exclusions table is recorded as written and as resolved, with its digest
    assert record["ExcludeNodes"]["Written"] == make_golden.GROUP_EXCLUSIONS_FILE
    assert (
        record["ExcludeNodes"]["Sha256"]
        == hashlib.sha256(make_golden.GROUP_EXCLUSIONS.encode("utf-8")).hexdigest()
    )
    assert record["Excluded"]["Nodes"] == [
        {"Participant": "sub-03", "Node": "SMA-L", "Reason": "noisy contact"}
    ]
    # every subject has a design record, every result is in the inputs, with relative paths
    assert [entry["Participant"] for entry in record["DesignRecords"]] == [
        f"sub-{index:02d}" for index in range(1, 8)
    ]
    assert len(record["Inputs"]) == 24  # 6 subjects x 2 conditions x (ssgc, ssgctr)
    for entry in record["Inputs"]:
        assert not Path(entry["Sidecar"]).is_absolute()
        assert "\\" not in entry["Sidecar"]
    assert record["Excluded"]["Results"] == []
    # sub-06 has no STN-R, so the ipsilateral pooling of that subject uses the left side only
    pairs = end_to_end.values["directionTrgc"]
    mine = pairs.loc[pairs["participant_id"] == "sub-06", "pairs"]
    assert len(mine) == 4  # two conditions x two hypotheses
    assert all(pair.endswith("-L>STN-L") for pair in mine), list(mine)
    # sub-03 keeps only the right SMA pair, because SMA-L is excluded
    sma = pairs.loc[
        (pairs["participant_id"] == "sub-03") & (pairs["hypothesis"] == "SMA->STN"), "pairs"
    ]
    assert list(sma) == ["SMA-R>STN-R", "SMA-R>STN-R"]


def test_report_offline(end_to_end: GroupEndToEnd):
    assert_offline(end_to_end.report)
    assert "dirconn group report" in end_to_end.report


def test_known_direction_has_the_right_sign(end_to_end: GroupEndToEnd):
    # the cortical regions drive the subthalamic nucleus of their own hemisphere, so the
    # time-reversed contrast of the ipsilateral family is positive under both conditions
    direction = end_to_end.stats["directionTrgc"]
    for test in ("zero:A", "zero:B"):
        rows = direction.loc[direction["test"] == test]
        assert sorted(rows["hypothesis"]) == ["M1->STN", "SMA->STN"]
        assert all(float(value) > 0 for value in rows["median"]), (test, list(rows["median"]))
        assert all(int(value) == 6 for value in rows["n"])
    # acq-A is coupled twice as strongly as acq-B, so B-A is negative
    medication = end_to_end.stats["medication"]
    rows = medication.loc[(medication["test"] == "B-A") & (medication["measure"] == "ssgctr")]
    assert sorted(rows["hypothesis"]) == ["M1->STN", "SMA->STN"]
    assert all(float(value) < 0 for value in rows["median"]), list(rows["median"])


def test_the_matrix_has_a_cell_below_five_subjects(end_to_end: GroupEndToEnd):
    # SMA-L is excluded for sub-03 and sub-06 has no STN-R, so that pair keeps four subjects
    panel = end_to_end.matrices["zeroA"]
    cell = panel.loc[(panel["source"] == "SMA-L") & (panel["target"] == "STN-R")]
    assert list(cell["n"]) == ["4"]
    assert cell["p"].isna().all()
    assert cell["method"].isna().all()
    # the diagonal is empty
    diagonal = panel.loc[panel["i"] == panel["j"]]
    assert list(diagonal["n"]) == ["0"] * 6
    assert diagonal["median"].isna().all()


def test_group_golden(end_to_end: GroupEndToEnd):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    tables = end_to_end.tables
    assert sorted(tables) == sorted(golden)
    for name, rows in golden.items():
        mine = tables[name]
        assert len(mine) == len(rows), name
        keys = make_golden.GROUP_KEY_COLUMNS["matrix" if "_matrix" in name else "stats"]
        for column in (*keys, *make_golden.GROUP_EXACT_COLUMNS):
            assert [row[column] for row in mine] == [row[column] for row in rows], (name, column)
        for column in make_golden.GROUP_FLOAT_COLUMNS:
            actual = np.array([np.nan if row[column] is None else row[column] for row in mine])
            expected = np.array([np.nan if row[column] is None else row[column] for row in rows])
            assert np.array_equal(np.isnan(actual), np.isnan(expected)), (name, column)
            finite = ~np.isnan(expected)
            assert np.allclose(actual[finite], expected[finite], atol=1e-8, rtol=0), (
                name,
                column,
                float(np.max(np.abs(actual[finite] - expected[finite]), initial=0.0)),
            )
