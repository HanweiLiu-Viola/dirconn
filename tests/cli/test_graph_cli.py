"""The dirconn-graph command: end to end, exit codes, defaults and error handling (rule G3-7)."""

from __future__ import annotations

import importlib.metadata as md
import inspect
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import dirconn
from dirconn import DirconnWarning
from dirconn.cli import graph as cli
from dirconn.graph import graph_test, node_metrics_by_density
from dirconn.io.connectome import read_connectome
from dirconn.io.graph_derivatives import read_graph_table

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

GRID = ("0.2", "0.3")


def _matrix(tmp_path: Path, n: int = 12, binary: bool = False) -> Path:
    rng = np.random.default_rng(1)
    w = np.triu(rng.uniform(size=(n, n)), 1)
    if binary:
        w = (w > 0.5).astype(float)
    path = tmp_path / ("b.csv" if binary else "m.csv")
    np.savetxt(path, w + w.T, delimiter=",")
    return path


def _args(matrix: Path, out: Path, *extra: str) -> list[str]:
    return [
        str(matrix),
        "--metrics",
        "clustering",
        "global_efficiency",
        "--seed",
        "4",
        "--n-null",
        "19",
        "--densities",
        *GRID,
        "--participant-label",
        "sub-01",
        "--datatype",
        "dwi",
        "-o",
        str(out),
        *extra,
    ]


def _unit(out: Path) -> Path:
    return out / "dirconn" / "sub-01" / "dwi"


def test_end_to_end_writes_four_files_equal_to_the_python_api(tmp_path, capsys):
    matrix = _matrix(tmp_path)
    assert cli.main(_args(matrix, tmp_path / "out")) == 0
    names = sorted(p.name for p in _unit(tmp_path / "out").iterdir())
    assert names == [
        "sub-01_desc-graph_metrics.json",
        "sub-01_desc-graph_metrics.tsv",
        "sub-01_desc-graph_nodes.tsv",
        "sub-01_desc-graph_null.nc",
    ]
    assert "wrote" in capsys.readouterr().out

    graph = read_connectome(matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        result = graph_test(
            graph, ["clustering", "global_efficiency"], n_null=19, densities=[0.2, 0.3], seed=4
        )
        nodes = node_metrics_by_density(
            graph, ["degree", "clustering"], densities=[0.2, 0.3], seed=4
        )
    unit = _unit(tmp_path / "out")
    table = read_graph_table(unit / "sub-01_desc-graph_metrics.tsv")
    for column in ("observed", "null_mean", "p", "p_adj"):
        np.testing.assert_array_equal(table[column].to_numpy(), result.table[column].to_numpy())
    written = read_graph_table(unit / "sub-01_desc-graph_nodes.tsv")
    np.testing.assert_array_equal(written["value"].to_numpy(), nodes["value"].to_numpy())
    with xr.open_dataarray(unit / "sub-01_desc-graph_null.nc", engine="netcdf4") as null:
        np.testing.assert_array_equal(null.to_numpy(), result.null_values.to_numpy())
    sidecar = json.loads((unit / "sub-01_desc-graph_metrics.json").read_text(encoding="utf-8"))
    assert sidecar["command"][0] == "dirconn-graph"
    assert sidecar["read_connectome"]["kind"] == "structural"


def test_the_same_seed_gives_the_same_result(tmp_path):
    matrix = _matrix(tmp_path)
    assert cli.main(_args(matrix, tmp_path / "a")) == 0
    assert cli.main(_args(matrix, tmp_path / "b")) == 0
    for suffix in ("metrics.tsv", "nodes.tsv"):
        a = (_unit(tmp_path / "a") / f"sub-01_desc-graph_{suffix}").read_bytes()
        b = (_unit(tmp_path / "b") / f"sub-01_desc-graph_{suffix}").read_bytes()
        assert a == b


def test_warnings_are_printed_once_and_recorded(tmp_path, capsys):
    assert cli.main(_args(_matrix(tmp_path), tmp_path / "out")) == 0
    err = capsys.readouterr().err
    sidecar = json.loads(
        (_unit(tmp_path / "out") / "sub-01_desc-graph_metrics.json").read_text(encoding="utf-8")
    )
    assert sidecar["warnings"], "n_null=19 gives a resolution warning"
    assert len(sidecar["warnings"]) == len(set(sidecar["warnings"]))
    for text in sidecar["warnings"]:
        assert err.count(f"dirconn-graph: warning: {text}") == 1


# ---------------------------------------------------------------------- exit codes


@pytest.mark.parametrize("missing", ["--seed", "--datatype"])
def test_a_missing_required_option_exits_with_2(tmp_path, missing):
    args = _args(_matrix(tmp_path), tmp_path / "out")
    i = args.index(missing)
    del args[i : i + 2]
    with pytest.raises(SystemExit) as info:
        cli.main(args)
    assert info.value.code == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--datatype", "connectome"),
        ("--participant-label", "0_1"),
        ("--desc", "graph-1"),
        ("--seed", "-1"),
        ("--alpha", "1.5"),
        ("--densities", "0"),
    ],
)
def test_an_invalid_value_exits_with_2(tmp_path, option, value):
    args = _args(_matrix(tmp_path), tmp_path / "out")
    if option in args:
        args[args.index(option) + 1] = value
    else:
        args += [option, value]
    with pytest.raises(SystemExit) as info:
        cli.main(args)
    assert info.value.code == 2


def test_labels_and_lut_together_exit_with_2(tmp_path):
    args = _args(_matrix(tmp_path), tmp_path / "out", "--labels", "a.tsv", "--lut", "b.txt")
    with pytest.raises(SystemExit) as info:
        cli.main(args)
    assert info.value.code == 2


def test_participation_coefficient_exits_with_2_before_reading(tmp_path, capsys):
    args = _args(tmp_path / "absent.csv", tmp_path / "out", "--node-metrics", "degree")
    args.append("participation_coefficient")
    with pytest.raises(SystemExit) as info:
        cli.main(args)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "participation_coefficient needs a community partition" in err
    assert "communities=" in err
    assert not (tmp_path / "out").exists()


def test_a_missing_file_exits_with_1(tmp_path, capsys):
    assert cli.main(_args(tmp_path / "absent.csv", tmp_path / "out")) == 1
    err = capsys.readouterr().err
    assert "dirconn-graph: error: Cannot read the matrix file" in err and "absent.csv" in err
    assert not (tmp_path / "out").exists()


def test_a_file_that_is_not_utf8_exits_with_1(tmp_path, capsys):
    matrix = tmp_path / "latin1.csv"
    matrix.write_bytes(b"\xe9,1,2\n1,0,3\n2,3,0\n")
    assert cli.main(_args(matrix, tmp_path / "out")) == 1
    err = capsys.readouterr().err
    assert "dirconn-graph: error: cannot read" in err and "latin1.csv" in err


def test_a_binary_matrix_exits_with_1(tmp_path, capsys):
    assert cli.main(_args(_matrix(tmp_path, binary=True), tmp_path / "out")) == 1
    err = capsys.readouterr().err
    assert "dirconn-graph: error:" in err and "different weight" in err
    assert "Traceback" not in err


def test_an_unknown_metric_exits_with_1_before_the_test(tmp_path, capsys, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("graph_test must not run")

    monkeypatch.setattr(cli, "graph_test", never)
    args = _args(_matrix(tmp_path), tmp_path / "out", "--node-metrics", "hubness")
    assert cli.main(args) == 1
    assert "hubness" in capsys.readouterr().err


def test_an_existing_result_needs_overwrite(tmp_path, capsys):
    matrix = _matrix(tmp_path)
    assert cli.main(_args(matrix, tmp_path / "out")) == 0
    capsys.readouterr()
    assert cli.main(_args(matrix, tmp_path / "out")) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert cli.main(_args(matrix, tmp_path / "out", "--overwrite")) == 0


def test_an_output_location_that_cannot_be_written_exits_with_1(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory", encoding="utf-8")
    assert cli.main(_args(_matrix(tmp_path), blocker)) == 1
    assert "dirconn-graph: error: cannot write" in capsys.readouterr().err


@pytest.mark.parametrize("error", [RuntimeError, ValueError, KeyError])
def test_a_program_error_is_not_hidden(tmp_path, monkeypatch, error):
    def broken(*args, **kwargs):
        raise error("bug")

    monkeypatch.setattr(cli, "graph_test", broken)
    with pytest.raises(error):
        cli.main(_args(_matrix(tmp_path), tmp_path / "out"))


# ---------------------------------------------------------------------- defaults and entry


def test_the_defaults_are_the_defaults_of_the_functions(tmp_path):
    args = cli.build_parser().parse_args(
        _args(Path("m.csv"), tmp_path)[:1]
        + [
            "--metrics",
            "clustering",
            "--seed",
            "0",
            "--participant-label",
            "01",
            "--datatype",
            "dwi",
            "-o",
            str(tmp_path),
        ]
    )
    read = inspect.signature(read_connectome).parameters
    for name in ("kind", "directed", "triangle", "coord_units", "header", "delimiter"):
        assert getattr(args, name) == read[name].default, name
    test = inspect.signature(graph_test).parameters
    for name in (
        "null",
        "n_null",
        "densities",
        "alternative",
        "correction",
        "alpha",
        "n_swaps_per_edge",
        "binarize",
        "normalize",
        "length",
    ):
        assert getattr(args, name) == test[name].default, name
    assert args.node_metrics == ["degree", "clustering"]
    assert args.desc == "graph"


def test_console_script_is_declared():
    eps = md.entry_points(group="console_scripts")
    assert any(ep.name == "dirconn-graph" and ep.value == "dirconn.cli.graph:main" for ep in eps)


def test_version_flag(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "dirconn.cli.graph", "--version"], capture_output=True, text=True
    )
    assert proc.returncode == 0 and dirconn.__version__ in proc.stdout


def test_the_table_columns_match_the_python_result(tmp_path):
    assert cli.main(_args(_matrix(tmp_path), tmp_path / "out")) == 0
    table = pd.read_csv(
        _unit(tmp_path / "out") / "sub-01_desc-graph_metrics.tsv", sep="\t", nrows=0
    )
    from dirconn.graph.testing import TABLE_COLUMNS

    assert list(table.columns) == list(TABLE_COLUMNS)


def test_the_usage_page_documents_every_option():
    text = (Path(__file__).resolve().parents[2] / "docs" / "usage.rst").read_text(encoding="utf-8")
    options = [o for a in cli.build_parser()._actions for o in a.option_strings if o != "-h"]
    assert "--datatype" in options
    missing = [o for o in options if f"``{o}" not in text and o != "--help"]
    assert not missing, f"dirconn-graph options not documented in docs/usage.rst: {missing}"
