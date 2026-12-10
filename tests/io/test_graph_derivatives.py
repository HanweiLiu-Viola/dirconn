"""write_graph_result: files, staging, sidecar, AUC rebuild and reproduction (G3-1 to G3-10)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from dirconn import DirconnWarning
from dirconn.graph import (
    graph_metrics,
    graph_test,
    node_metrics_by_density,
    null_replicate,
    null_rng,
    pilot_rng,
    threshold,
)
from dirconn.graph.nodes import NODE_COLUMNS
from dirconn.graph.testing import DIAGNOSTIC_COLUMNS, TABLE_COLUMNS
from dirconn.io import graph_derivatives as gd
from dirconn.io.connectome import read_connectome
from dirconn.io.graph_derivatives import (
    BIDS_DATATYPES,
    graph_result_files,
    read_graph_table,
    rebuild_null_auc,
    write_graph_result,
)

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

GRID = (0.2, 0.3)
SEED = 3
METRICS = ["clustering", "global_efficiency"]


def _matrix(tmp_path: Path, n: int = 12, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    w = np.triu(rng.uniform(size=(n, n)), 1)
    path = tmp_path / "m.csv"
    np.savetxt(path, w + w.T, delimiter=",")
    return path


def _labels(tmp_path: Path, n: int = 12) -> Path:
    path = tmp_path / "labels.tsv"
    rows = ["index\tname\tx\ty\tz"]
    rows += [f"{i + 1}\tnode{i}\t{i}\t{2 * i}\t{3 * i}" for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("graph")
    matrix, labels = _matrix(tmp), _labels(tmp)
    graph = read_connectome(matrix, labels=labels, coord_units="mm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        result = graph_test(graph, METRICS, n_null=19, densities=GRID, seed=SEED)
        nodes = node_metrics_by_density(graph, ["degree", "clustering"], densities=GRID, seed=SEED)
    return {"graph": graph, "result": result, "nodes": nodes, "matrix": matrix, "labels": labels}


def _write(case, root: Path, **kwargs):
    args = {
        "graph": case["graph"],
        "inputs": {"matrix": case["matrix"], "labels": case["labels"]},
        "root": root,
        "entities": {"sub": "01"},
        "datatype": "dwi",
    }
    args.update(kwargs)
    return write_graph_result(case["result"], case["nodes"], **args)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- files and tables


def test_four_files_in_the_unit_directory(case, tmp_path):
    files = _write(case, tmp_path / "dirconn", entities={"sub": "01", "ses": "A"}, desc="graph")
    folder = tmp_path / "dirconn" / "sub-01" / "ses-A" / "dwi"
    assert [p.name for p in files.all()] == [
        "sub-01_ses-A_desc-graph_metrics.tsv",
        "sub-01_ses-A_desc-graph_nodes.tsv",
        "sub-01_ses-A_desc-graph_null.nc",
        "sub-01_ses-A_desc-graph_metrics.json",
    ]
    assert all(p.parent == folder and p.is_file() for p in files.all())
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in files.all())
    description = json.loads((tmp_path / "dirconn" / "dataset_description.json").read_text())
    assert description["DatasetType"] == "derivative"


def test_tables_read_back_exactly(case, tmp_path):
    files = _write(case, tmp_path)
    table = read_graph_table(files.metrics)
    assert list(table.columns) == list(TABLE_COLUMNS)
    expected = case["result"].table
    for column in TABLE_COLUMNS:
        got, want = table[column].to_numpy(), expected[column].to_numpy()
        if expected[column].dtype.kind == "f":
            np.testing.assert_array_equal(got.astype(float), want.astype(float))
        else:
            assert [str(v) for v in got] == [str(v) for v in want]
    nodes = read_graph_table(files.nodes)
    assert list(nodes.columns) == list(NODE_COLUMNS)
    np.testing.assert_array_equal(nodes["value"].to_numpy(), case["nodes"]["value"].to_numpy())
    assert nodes["definition"].tolist() == case["nodes"]["definition"].tolist()
    with xr.open_dataarray(files.null, engine="netcdf4") as null:
        assert null.dims == ("metric", "density", "replicate")
        np.testing.assert_array_equal(null.to_numpy(), case["result"].null_values.to_numpy())


def test_sidecar_fields(case, tmp_path):
    files = _write(case, tmp_path, command=["dirconn-graph", "m.csv"], warnings=["a warning"])
    sidecar = json.loads(files.json.read_text(encoding="utf-8"))
    for key in (
        "inputs",
        "software",
        "files",
        "reproduce",
        "auc_rule",
        "metric_definitions",
        "metric_settings",
        "mixing",
        "warnings",
        "nodes",
        "graph_test",
    ):
        assert key in sidecar, key
    assert sidecar["inputs"]["matrix"]["sha256"] == _sha(case["matrix"])
    assert sidecar["inputs"]["labels"]["sha256"] == _sha(case["labels"])
    assert sidecar["inputs"]["lut"] is None
    assert Path(sidecar["inputs"]["matrix"]["resolved"]).is_absolute()
    for key in ("metrics", "nodes", "null"):
        entry = sidecar["files"][key]
        assert entry["sha256"] == _sha(files.json.parent / entry["name"])
    assert sidecar["files"]["null"]["engine"] == "netcdf4"
    assert sidecar["files"]["null"]["format"] == "NETCDF4"
    software = sidecar["software"]
    for key in (
        "python",
        "dirconn",
        "numpy",
        "scipy",
        "pandas",
        "xarray",
        "networkx",
        "netCDF4",
        "netcdf-c",
        "hdf5",
        "platform",
    ):
        assert key in software, key
    assert sidecar["nodes"][0] == {
        "index": 1,
        "name": "node0",
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "units": "m",
    }
    assert sidecar["nodes"][1]["x"] == pytest.approx(0.001)
    assert sidecar["warnings"] == ["a warning"]
    assert sidecar["command"] == ["dirconn-graph", "m.csv"]
    assert {d["definition"] for d in sidecar["metric_definitions"]} == {
        "clustering_und_bin",
        "global_efficiency_und_bin",
    }
    assert len(sidecar["mixing"]) == len(GRID)
    assert sidecar["graph_test"]["seed"] == SEED
    assert sidecar["reproduce"]["pilot_levels"] == case["result"].provenance["pilot_levels"]

    def strict(constant):
        raise AssertionError(f"the sidecar holds the non-JSON constant {constant}")

    json.loads(files.json.read_text(encoding="utf-8"), parse_constant=strict)


# ---------------------------------------------------------------------- argument checks


def test_datatype_has_no_default_and_must_be_a_bids_datatype(case, tmp_path):
    with pytest.raises(TypeError):
        write_graph_result(
            case["result"],
            case["nodes"],
            graph=case["graph"],
            inputs={},
            root=tmp_path,
            entities={"sub": "01"},
        )
    with pytest.raises(ValueError, match="datatype"):
        _write(case, tmp_path, datatype="connectome")
    assert "dwi" in BIDS_DATATYPES and "func" in BIDS_DATATYPES


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"desc": "graph-1"}, "desc"),
        ({"entities": {"sub": "0_1"}}, "sub label"),
        ({"entities": {"ses": "1"}}, "'sub'"),
        ({"entities": {"sub": "01", "run": "1"}}, "'sub' and 'ses'"),
        ({"inputs": {"matrix": None, "atlas": None}}, "unknown keys"),
    ],
)
def test_invalid_names(case, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _write(case, tmp_path, **kwargs)


def test_node_values_must_match_the_graph_and_the_result(case, tmp_path):
    nodes = case["nodes"]
    with pytest.raises(ValueError, match="columns"):
        write_graph_result(
            case["result"],
            nodes.drop(columns="definition"),
            graph=case["graph"],
            inputs={},
            root=tmp_path,
            entities={"sub": "01"},
            datatype="dwi",
        )
    renamed = nodes.assign(node=nodes["node"].str.upper())
    with pytest.raises(ValueError, match="node names"):
        write_graph_result(
            case["result"],
            renamed,
            graph=case["graph"],
            inputs={},
            root=tmp_path,
            entities={"sub": "01"},
            datatype="dwi",
        )
    other = nodes.assign(density=nodes["density"] + 0.1)
    with pytest.raises(ValueError, match="densities"):
        write_graph_result(
            case["result"],
            other,
            graph=case["graph"],
            inputs={},
            root=tmp_path,
            entities={"sub": "01"},
            datatype="dwi",
        )
    assert not (tmp_path / "sub-01").exists()


# ---------------------------------------------------------------------- overwriting (G3-4)


def _staging(folder: Path) -> list[Path]:
    return [p for p in folder.iterdir() if p.name.startswith(gd.STAGING_PREFIX)]


def test_an_existing_result_needs_overwrite(case, tmp_path):
    files = _write(case, tmp_path)
    with pytest.raises(FileExistsError, match="overwrite"):
        _write(case, tmp_path)
    again = _write(case, tmp_path, overwrite=True)
    assert again == files
    assert _staging(files.json.parent) == []


def test_a_failure_before_the_move_keeps_the_old_result(case, tmp_path, monkeypatch):
    files = _write(case, tmp_path)
    before = {p.name: p.read_bytes() for p in files.all()}

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(gd, "_write_null", fail)
    with pytest.raises(OSError, match="disk full"):
        _write(case, tmp_path, overwrite=True)
    assert {p.name: p.read_bytes() for p in files.all()} == before
    assert _staging(files.json.parent) == []


def test_a_failure_during_the_move_leaves_no_sidecar(case, tmp_path, monkeypatch):
    files = _write(case, tmp_path)
    real_replace = os.replace

    def replace(source, target):
        if str(target).endswith(".json"):
            raise OSError("interrupted")
        real_replace(source, target)

    monkeypatch.setattr(gd.os, "replace", replace)
    with pytest.raises(OSError, match="interrupted"):
        _write(case, tmp_path, overwrite=True)
    assert not files.json.exists()
    assert _staging(files.json.parent) == []


def test_result_files_paths_do_not_touch_the_disk(tmp_path):
    files = graph_result_files(tmp_path, {"sub": "01"}, datatype="func", desc="graphB")
    assert files.null.name == "sub-01_desc-graphB_null.nc"
    assert files.json.parent == tmp_path / "sub-01" / "func"
    assert not (tmp_path / "sub-01").exists()


# ---------------------------------------------------------------------- AUC (G3-8)


def test_the_rebuilt_auc_equals_null_auc(case):
    rebuilt = rebuild_null_auc(case["result"].null_values)
    expected = case["result"].null_auc
    assert rebuilt.dims == ("metric", "replicate")
    np.testing.assert_array_equal(
        rebuilt.sel(metric=expected.coords["metric"]).to_numpy(), expected.to_numpy()
    )


def test_the_auc_rebuilt_from_the_file_equals_null_auc(case, tmp_path):
    files = _write(case, tmp_path)
    with xr.open_dataarray(files.null, engine="netcdf4") as null:
        rebuilt = rebuild_null_auc(null.load())
    np.testing.assert_array_equal(rebuilt.to_numpy(), case["result"].null_auc.to_numpy())


def test_a_nan_at_one_density_makes_the_auc_nan():
    values = np.array([[[1.0, 2.0], [np.nan, 2.0], [3.0, 2.0]]])
    null = xr.DataArray(
        values,
        dims=("metric", "density", "replicate"),
        coords={"metric": ["m"], "density": [0.1, 0.2, 0.3], "replicate": [0, 1]},
    )
    auc = rebuild_null_auc(null).to_numpy()
    assert math.isnan(auc[0, 0])
    assert auc[0, 1] == pytest.approx(0.4)


def test_an_uneven_grid_and_unsorted_densities():
    densities = [0.3, 0.05, 0.1]
    values = np.array([[[4.0], [1.0], [2.0]]])
    null = xr.DataArray(
        values,
        dims=("metric", "density", "replicate"),
        coords={"metric": ["m"], "density": densities, "replicate": [0]},
    )
    by_hand = (0.1 - 0.05) * (1.0 + 2.0) / 2 + (0.3 - 0.1) * (2.0 + 4.0) / 2
    assert rebuild_null_auc(null).to_numpy()[0, 0] == pytest.approx(by_hand, abs=1e-15)


# ---------------------------------------------------------------------- reproduction (G3-9)


def _diag_columns():
    return [
        c
        for c in DIAGNOSTIC_COLUMNS
        if c not in ("density", "stage", "n_swaps_per_edge", "replicate", "unmixed")
    ]


def _same(a, b) -> bool:
    return (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) or (
        a == b
    )


def test_a_pilot_row_is_rebuilt_from_pilot_rng(case):
    result, graph = case["result"], case["graph"]
    diagnostics = result.diagnostics
    row = diagnostics[
        (diagnostics["stage"] == "pilot")
        & (diagnostics["n_swaps_per_edge"] == 5)
        & (diagnostics["replicate"] == 7)
        & (diagnostics["density"] == 0.3)
    ]
    assert len(row) == 1
    row = row.iloc[0]
    rng = pilot_rng(SEED, 5, 7, 0.3)
    rep = null_replicate(threshold(graph, density=0.3, binarize=True), rng=rng, n_swaps_per_edge=5)
    for column in _diag_columns():
        assert _same(float(getattr(rep, column)), float(row[column])), column
    values = graph_metrics(rep.graph, METRICS, seed=int(rng.integers(2**32)))
    for metric, value in zip(values["metric"], values["value"], strict=True):
        assert _same(float(value), float(row[f"metric:{metric}"])), metric


def test_a_main_row_is_rebuilt_from_null_rng(case):
    result, graph = case["result"], case["graph"]
    level = result.provenance["n_swaps_per_edge"]
    diagnostics = result.diagnostics
    row = diagnostics[
        (diagnostics["stage"] == "null")
        & (diagnostics["replicate"] == 11)
        & (diagnostics["density"] == 0.2)
    ].iloc[0]
    rng = null_rng(SEED, 11, 0.2)
    rep = null_replicate(
        threshold(graph, density=0.2, binarize=True), rng=rng, n_swaps_per_edge=level
    )
    for column in _diag_columns():
        assert _same(float(getattr(rep, column)), float(row[column])), column
    d1_ref = float(result.mixing.set_index("density").loc[0.2, "d1_ref"])
    assert bool(row["unmixed"]) == bool(rep.overlap_observed > d1_ref + 0.05)
    values = graph_metrics(rep.graph, METRICS, seed=int(rng.integers(2**32)))
    expected = result.null_values.sel(density=0.2, replicate=11)
    for metric, value in zip(values["metric"], values["value"], strict=True):
        assert _same(float(value), float(expected.sel(metric=metric))), metric


def test_the_written_sidecar_has_no_diagnostics_table(case, tmp_path):
    files = _write(case, tmp_path)
    sidecar = json.loads(files.json.read_text(encoding="utf-8"))
    assert "diagnostics" not in sidecar
    assert set(pd.DataFrame(sidecar["mixing"]).columns) == set(case["result"].mixing.columns)
