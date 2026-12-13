"""Generate the numerical golden files of the pipeline.

``--level participant`` (the default) runs `dirconn.workflows.participant.run_participant` on a
copy of ``tests/fixtures/bids_tiny`` with conditional Granger causality at order 3, no
significance test, no resampling, z-scored channels and no time-reversal control, and writes the
``desc-gc`` values of every unit as ``{unit label: {"source|target": value}}`` (values as
``repr(float)``, diagonal left out). ``tests/workflows/test_golden.py`` reruns the same pipeline
and compares with this file.

``--level group`` runs the participant level with `GROUP_PARTICIPANT_TOML` on a copy of
``tests/fixtures/bids_design`` and then `dirconn.workflows.group.run_group` with
`GROUP_SECTION`, and writes the compared columns of every ``_stats.tsv`` and ``_matrix.tsv`` of
``group/``. ``tests/workflows/test_group_end_to_end.py`` reruns the same two levels through the
command line and compares with this file.

Regenerate only when a change of the numbers is intended, and say why in the commit message.

Usage::

    python tools/make_golden.py --out tests/workflows/golden/bids_tiny_gc_order3.json
    python tools/make_golden.py --level group --out tests/workflows/golden/bids_design_group.json
"""

import argparse
import json
import math
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dirconn.data.exceptions import DirconnWarning
from dirconn.data.result import Connectivity
from dirconn.io.derivatives import derivative_root, filename, unit_dir
from dirconn.workflows.config import PipelineConfig, apply_overrides, load_config
from dirconn.workflows.group import run_group
from dirconn.workflows.group_config import load_group_config
from dirconn.workflows.inputs import discover
from dirconn.workflows.participant import run_participant
from dirconn.workflows.provenance import Resources

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "bids_tiny"
DESIGN_FIXTURE = ROOT / "tests" / "fixtures" / "bids_design"

#: The configuration of the golden run, as ``--set`` overrides of the built-in default.
GOLDEN_OVERRIDES: tuple[str, ...] = (
    "estimation.methods=gc",
    "estimation.order=3",
    "statistics.test=none",
    "prepare.resample_hz=null",
    "prepare.zscore=true",
    "controls.time_reversal=false",
)


def golden_config() -> PipelineConfig:
    """Return the configuration of the golden run."""
    return apply_overrides(PipelineConfig(), GOLDEN_OVERRIDES)


def golden_values(bids_dir: Path, out_dir: Path) -> dict[str, dict[str, float]]:
    """Run the golden pipeline on ``bids_dir`` and return the ``desc-gc`` values per unit.

    Parameters
    ----------
    bids_dir : Path
        A writable copy of the tiny BIDS dataset.
    out_dir : Path
        Output directory of the run (must not hold results of another configuration).

    Returns
    -------
    dict
        ``{unit label: {"source|target": value}}`` for every ordered pair of distinct nodes.
    """
    cfg = golden_config()
    units = discover(
        bids_dir,
        level=cfg.input.level,
        datatypes=cfg.input.datatypes,
        description=cfg.input.description,
    )
    resources = Resources(nprocs=1, omp_nthreads=1, mem_mb=None, work_dir=out_dir / "work")
    with warnings.catch_warnings():
        # order 3 is too low for the fixture on purpose; the fit warnings are expected
        warnings.simplefilter("ignore", DirconnWarning)
        summary = run_participant(
            cfg,
            bids_dir=bids_dir,
            out_dir=out_dir,
            units=units,
            resources=resources,
            argv=["make_golden.py"],
            verbosity=0,
        )
    if summary.failed:
        raise RuntimeError(f"golden run failed: {summary.failures}")
    root = derivative_root(out_dir)
    values: dict[str, dict[str, float]] = {}
    for unit in units:
        entities = unit.entities()
        nc = unit_dir(root, entities, unit.datatype) / filename(
            entities, desc="gc", suffix="conn", ext=".nc"
        )
        conn = Connectivity.from_netcdf(nc)
        matrix = np.asarray(conn.values)[:, :, 0, 0]
        values[unit.label()] = {
            f"{s}|{t}": float(matrix[i, j])
            for i, s in enumerate(conn.source)
            for j, t in enumerate(conn.target)
            if i != j
        }
    return values


#: The participant part of the group end-to-end configuration. The numbers follow the fixture:
#: ``bids_design`` is sampled at 100 Hz, so the grid stops below the Nyquist frequency, and a
#: condition keeps about 17 valid seconds, so ``min_valid_seconds`` lets ``sub-01`` to ``sub-06``
#: through and skips the short ``sub-07``.
GROUP_PARTICIPANT_TOML = """\
[prepare]
resample_hz = "null"
zscore = true
keep_annotations = ["rest"]
bad_annotations = ["BAD"]
reject_robust_z = 6.0
reject_pad_seconds = 0.05

[estimation]
methods = ["ssgc"]
order = "bic"
order_max = 5

[estimation.bands]
beta = [13.0, 30.0]

[estimation.freqs]
start = 4.0
stop = 40.0
step = 4.0

[controls]
time_reversal = true
time_reversal_methods = ["ssgc"]

[statistics]
test = "none"

[design]
condition_entity = "acq"
conditions = ["A", "B"]
combine_over = ["task", "run"]
combined_task_label = "pooled"
min_valid_seconds = 12
"""

#: The ``[group]`` part: three blocks per side (spec A2 with the fixture's regions) and one
#: matrix over the six nodes.
GROUP_SECTION = """\
[group]
conditions = ["A", "B"]
exclude_nodes = "exclusions.tsv"
condition_order_randomised = false

[[group.family]]
name = "directionTrgc"
measures = ["ssgctr"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["zero:A", "zero:B"]
correction = "fdr_bh"
exploratory = false

[[group.family]]
name = "directionNet"
measures = ["net(ssgc)"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["zero:A", "zero:B"]
correction = "fdr_bh"
exploratory = false

[[group.family]]
name = "medication"
measures = ["ssgctr", "ssgc", "ssgc:reverse"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["B-A"]
correction = "fdr_bh"
exploratory = false

[[group.family]]
name = "directionTrgcContra"
measures = ["ssgctr"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "contralateral"
tests = ["zero:A", "zero:B"]
correction = "fdr_bh"
exploratory = true

[[group.family]]
name = "directionNetContra"
measures = ["net(ssgc)"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "contralateral"
tests = ["zero:A", "zero:B"]
correction = "fdr_bh"
exploratory = true

[[group.family]]
name = "medicationContra"
measures = ["ssgctr", "ssgc", "ssgc:reverse"]
band = "beta"
sources = ["M1", "SMA"]
targets = ["STN"]
hemispheres = "contralateral"
tests = ["B-A"]
correction = "fdr_bh"
exploratory = true

[[group.matrix]]
name = "trgcMatrix"
measure = "ssgctr"
band = "beta"
nodes = ["M1-L", "SMA-L", "STN-L", "M1-R", "SMA-R", "STN-R"]
tests = ["zero:A", "zero:B", "B-A"]
correction = "fdr_bh"
exploratory = true
"""

#: The ``exclude_nodes`` table of the group run; it sits next to the configuration file.
GROUP_EXCLUSIONS = "participant_id\tnode\treason\nsub-03\tSMA-L\tnoisy contact\n"
#: File names written by `write_group_config`.
GROUP_CONFIG_FILE = "group.toml"
GROUP_EXCLUSIONS_FILE = "exclusions.tsv"

#: Columns of a group table that the golden compares exactly.
GROUP_EXACT_COLUMNS: tuple[str, ...] = ("n", "method")
#: Columns the golden compares with ``np.allclose(atol=1e-8, rtol=0)``.
GROUP_FLOAT_COLUMNS: tuple[str, ...] = ("median", "mean", "q1", "q3", "rbc", "p", "p_adj")
#: Columns that identify a row and describe the block it belongs to, per kind of table. A
#: renamed or reordered node, measure or correction therefore shows up in the golden as a changed
#: key, not only as moved numbers. ``band`` is not among them: it is a field of the configuration
#: block, not a column of ``STATS_COLUMNS``, and `GROUP_SECTION` pins it.
GROUP_KEY_COLUMNS: dict[str, tuple[str, ...]] = {
    "stats": (
        "family_id",
        "measure",
        "side",
        "test",
        "hypothesis",
        "correction",
        "exploratory",
    ),
    "matrix": ("i", "j", "source", "target"),
}


def write_group_config(directory: Path) -> Path:
    """Write the end-to-end configuration and its exclusions table into ``directory``.

    Parameters
    ----------
    directory : Path
        Where both files go; ``exclude_nodes`` is relative to it.

    Returns
    -------
    Path
        The configuration file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / GROUP_CONFIG_FILE
    # newline="\n" keeps the bytes (and so the digests in the provenance) the same on Windows
    config.write_text(GROUP_PARTICIPANT_TOML + "\n" + GROUP_SECTION, encoding="utf-8", newline="\n")
    (directory / GROUP_EXCLUSIONS_FILE).write_text(GROUP_EXCLUSIONS, encoding="utf-8", newline="\n")
    return config


def _cell(value: Any) -> Any:
    """Return ``value`` as a JSON value: ``None`` when missing, else bool, int, float or str."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    # before the int branch: a Python bool is an int, and the golden should read true/false
    if isinstance(value, np.bool_ | bool):
        return bool(value)
    if isinstance(value, np.integer | int):
        return int(value)
    if isinstance(value, np.floating | float):
        return float(value)
    return str(value)


def group_tables(root: Path) -> dict[str, list[dict[str, Any]]]:
    """Return the compared columns of every group statistics table below ``root``.

    Parameters
    ----------
    root : Path
        The derivatives root of a finished group run (``OUTPUT_DIR/dirconn``).

    Returns
    -------
    dict
        ``{file name: [row, ...]}`` for every ``desc-*_stats.tsv`` and ``desc-*_matrix.tsv`` of
        ``root/group``, in file-name order. A row holds the key columns of its kind of table
        (`GROUP_KEY_COLUMNS`), `GROUP_EXACT_COLUMNS` and `GROUP_FLOAT_COLUMNS`; a missing value
        is ``None``.
    """
    directory = root / "group"
    tables: dict[str, list[dict[str, Any]]] = {}
    for path in sorted([*directory.glob("desc-*_stats.tsv"), *directory.glob("desc-*_matrix.tsv")]):
        kind = "matrix" if path.name.endswith("_matrix.tsv") else "stats"
        columns = (*GROUP_KEY_COLUMNS[kind], *GROUP_EXACT_COLUMNS, *GROUP_FLOAT_COLUMNS)
        table = pd.read_csv(path, sep="\t", na_values=["n/a"], keep_default_na=False)
        tables[path.name] = [
            {column: _cell(row[column]) for column in columns}
            for _, row in table.loc[:, list(columns)].iterrows()
        ]
    return tables


def group_golden(bids_dir: Path, out_dir: Path, config: Path) -> dict[str, list[dict[str, Any]]]:
    """Run the participant and group levels on ``bids_dir`` and return the group tables.

    Parameters
    ----------
    bids_dir : Path
        A writable copy of ``tests/fixtures/bids_design``.
    out_dir : Path
        Output directory of both runs (must be empty).
    config : Path
        The configuration file of `write_group_config`.

    Returns
    -------
    dict
        `group_tables` of the finished run.
    """
    cfg = load_config(config)
    units = discover(
        bids_dir,
        level=cfg.input.level,
        datatypes=cfg.input.datatypes,
        description=cfg.input.description,
    )
    resources = Resources(nprocs=1, omp_nthreads=1, mem_mb=None, work_dir=out_dir / "work")
    with warnings.catch_warnings():
        # order_max is deliberately small for a fast fixture; the fit warnings are expected
        warnings.simplefilter("ignore", DirconnWarning)
        summary = run_participant(
            cfg,
            bids_dir=bids_dir,
            out_dir=out_dir,
            units=units,
            resources=resources,
            argv=["make_golden.py"],
            verbosity=0,
        )
    if summary.failed:
        raise RuntimeError(f"participant run failed: {summary.failures}")
    gcfg, ignored = load_group_config(config)
    run_group(
        gcfg,
        out_dir=out_dir,
        config_path=config,
        ignored_sections=ignored,
        argv=["make_golden.py"],
        verbosity=0,
    )
    return group_tables(derivative_root(out_dir))


def main(argv=None) -> int:
    """Write the golden file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Golden JSON file to write.")
    parser.add_argument(
        "--level",
        choices=("participant", "group"),
        default="participant",
        help="Which golden file to write (default: participant).",
    )
    args = parser.parse_args(argv)
    values: dict[str, Any]
    with tempfile.TemporaryDirectory() as tmp:
        if args.level == "group":
            bids = Path(tmp) / "bids_design"
            shutil.copytree(DESIGN_FIXTURE, bids)
            config = write_group_config(Path(tmp) / "config")
            values = group_golden(bids, Path(tmp) / "out", config)
            what = f"{len(values)} tables"
        else:
            bids = Path(tmp) / "bids_tiny"
            shutil.copytree(FIXTURE, bids)
            values = golden_values(bids, Path(tmp) / "out")
            what = f"{len(values)} units"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # json writes floats as repr(float), which reads back as the same double
    args.out.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {what}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
