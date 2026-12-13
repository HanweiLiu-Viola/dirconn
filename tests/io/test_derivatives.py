import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import dirconn
from dirconn import Connectivity, Provenance
from dirconn.io import derivatives
from dirconn.io.derivatives import (
    derivative_root,
    filename,
    read_edges,
    result_task_key,
    unit_dir,
    write_dataset_description,
    write_result,
)

NODES = ("a", "b", "c")
ENT = {"sub": "02", "ses": "01", "task": "rest", "run": "1"}


KINDS = ["cortical", "cortical", "direct"]


def _conn(seed=0):
    rng = np.random.default_rng(seed)
    prov = Provenance(method="granger", parameters={"order": 3})
    return Connectivity.from_array(
        rng.random((3, 3, 5)), source=NODES, freqs=np.linspace(1, 40, 5), provenance=prov
    )


def _band(seed):
    rng = np.random.default_rng(seed)
    prov = Provenance(method="granger", parameters={"order": 3})
    return Connectivity.from_array(rng.random((3, 3)), source=NODES, provenance=prov)


def _test(band):
    p = np.full((3, 3), 0.01)
    np.fill_diagonal(p, np.nan)
    sig = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(sig, False)
    return SimpleNamespace(
        band=band,
        pvalues=p,
        adjusted=p * 2,
        significant=sig,
        test="surrogate",
        n_surrogates=99,
        seed=np.int64(7),
        generator={"name": "block_shuffle", "params": {"block": 50}},
        observed_history=({"op": "block_shuffle_blocks", "n": np.int64(4)},),
    )


def _write(
    tmp_path, tests, bands, long_table=True, conn=None, node_kinds=KINDS, sfreq=250.0, **extra
):
    bids = tmp_path / "bids"
    src = bids / "derivatives" / "dirconn-roi" / "sub-02" / "x.tsv"
    return write_result(
        derivative_root(tmp_path / "out"),
        ENT,
        "eeg",
        desc="gc",
        conn=_conn() if conn is None else conn,
        bands=bands,
        tests=tests,
        sources=[src, Path("/elsewhere/y.tsv")],
        bids_dir=bids,
        task_key="abc123",
        long_table=long_table,
        node_kinds=node_kinds,
        sfreq=sfreq,
        **extra,
    )


def test_filename_orders_entities():
    shuffled = {"run": "1", "task": "rest", "sub": "02", "ses": "01"}
    assert (
        filename(shuffled, desc="gc", suffix="conn", ext=".nc")
        == "sub-02_ses-01_task-rest_run-1_desc-gc_conn.nc"
    )


def test_session_appears_in_path_only_when_present(tmp_path):
    root = derivative_root(tmp_path)
    assert root == tmp_path / "dirconn"
    assert unit_dir(root, ENT, "eeg") == root / "sub-02" / "ses-01" / "eeg"
    assert unit_dir(root, {"sub": "02", "task": "rest"}, "meg") == root / "sub-02" / "meg"


def test_write_result_round_trips_the_connectivity_and_sidecar_fields(tmp_path):
    bands = {"alpha": _band(1), "beta": _band(2)}
    res = _write(tmp_path, [_test("alpha"), _test("beta")], bands)
    back = Connectivity.from_netcdf(res.nc)
    np.testing.assert_allclose(back.values, _conn().values)
    assert res.nc.name == "sub-02_ses-01_task-rest_run-1_desc-gc_conn.nc"
    assert res.json.name.endswith("_conn.json")
    side = json.loads(res.json.read_text(encoding="utf-8"))
    assert side["Measure"] == "granger"
    assert side["Directed"] is True
    assert side["Estimator"] == "gc"
    assert side["Parameters"] == {"order": 3}
    assert side["NodeLabels"] == list(NODES)
    assert side["NodeKinds"] == ["cortical", "cortical", "direct"]
    assert list(side["Bands"]) == ["alpha", "beta"]
    assert side["SamplingFrequency"] == 250.0
    assert side["TaskKey"] == "abc123"
    assert side["DirconnVersion"] == dirconn.__version__
    assert side["DerivativesVersion"] == "1"
    assert side["Sources"] == ["derivatives/dirconn-roi/sub-02/x.tsv", "/elsewhere/y.tsv"]
    assert [s["Band"] for s in side["Statistics"]] == ["alpha", "beta"]
    assert side["Statistics"][0]["Seed"] == 7
    assert "Description" in side


def test_edges_table_has_one_row_per_pair_and_band(tmp_path):
    bands = {"alpha": _band(1), "beta": _band(2)}
    res = _write(tmp_path, [_test("alpha"), _test("beta")], bands)
    df = read_edges(res.edges)
    assert list(df.columns) == ["source", "target", "band", "value", "p", "p_adj", "significant"]
    assert len(df) == 3 * 2 * 2
    assert (df["source"] != df["target"]).all()
    row = df[(df.source == "a") & (df.target == "b") & (df.band == "beta")].iloc[0]
    assert np.isclose(row["value"], bands["beta"].values[0, 1, 0, 0])
    assert np.isclose(row["p"], 0.01) and np.isclose(row["p_adj"], 0.02)
    assert bool(row["significant"]) is True


def test_edges_without_tests_use_na(tmp_path):
    res = _write(tmp_path, [], {}, conn=_band(3))
    df = read_edges(res.edges)
    assert len(df) == 6
    assert set(df["band"]) == {"broadband"}
    assert df["p"].isna().all() and df["p_adj"].isna().all() and df["significant"].isna().all()
    assert "n/a" in res.edges.read_text(encoding="utf-8")
    assert _write(tmp_path, [], {}, long_table=False, conn=_band(3)).edges is None


def test_dataset_description_has_generated_by(tmp_path):
    root = tmp_path / "new" / "dirconn"
    write_dataset_description(root, version="1.2.3", container={"Type": "docker", "Tag": None})
    d = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    assert d["DatasetType"] == "derivative" and d["BIDSVersion"] == "1.9.0"
    gb = d["GeneratedBy"][0]
    assert gb["Name"] == "dirconn" and gb["Version"] == "1.2.3"
    assert gb["CodeURL"] == "https://github.com/HanweiLiu-Viola/dirconn"
    assert gb["Container"] == {"Type": "docker", "Tag": None}
    assert d["Dirconn"] == {"DerivativesVersion": "1"}
    write_dataset_description(root, version="1.2.4", container=None)
    d = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    assert "Container" not in d["GeneratedBy"][0]


def test_result_task_key_reads_back(tmp_path):
    res = _write(tmp_path, [], {})
    assert result_task_key(res.json) == "abc123"
    assert result_task_key(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert result_task_key(bad) is None
    bad.write_text("{}", encoding="utf-8")
    assert result_task_key(bad) is None
    assert isinstance(read_edges(res.edges), pd.DataFrame)


def test_sidecar_omits_node_kinds_and_sfreq_when_unknown(tmp_path):
    res = _write(tmp_path, [], {}, node_kinds=None, sfreq=None)
    side = json.loads(res.json.read_text(encoding="utf-8"))
    assert "NodeKinds" not in side
    assert "SamplingFrequency" not in side


def test_node_kinds_must_match_the_node_labels(tmp_path):
    with pytest.raises(ValueError, match="node_kinds"):
        _write(tmp_path, [], {}, node_kinds=["cortical"])


def test_write_result_records_node_regions_and_hemispheres(tmp_path):
    res = _write(
        tmp_path,
        [],
        {},
        node_regions=["M1", "M1", None],
        node_hemispheres=["lh", "rh", None],
    )
    side = json.loads(res.json.read_text(encoding="utf-8"))
    assert side["NodeRegions"] == ["M1", "M1", None]
    assert side["NodeHemispheres"] == ["lh", "rh", None]
    with pytest.raises(ValueError, match="node_regions"):
        _write(tmp_path, [], {}, node_regions=["M1", "M1"])
    with pytest.raises(ValueError, match="node_hemispheres"):
        _write(tmp_path, [], {}, node_hemispheres=["lh", "rh"])
    side = json.loads(_write(tmp_path, [], {}).json.read_text(encoding="utf-8"))
    assert "NodeRegions" not in side
    assert "NodeHemispheres" not in side


def test_write_result_writes_design_verbatim(tmp_path):
    design = {"Plan": "x", "NKeep": 5}
    side = json.loads(_write(tmp_path, [], {}, design=design).json.read_text(encoding="utf-8"))
    assert side["Design"] == design
    side = json.loads(_write(tmp_path, [], {}).json.read_text(encoding="utf-8"))
    assert "Design" not in side


def _time_resolved(seed):
    rng = np.random.default_rng(seed)
    prov = Provenance(method="adtf", parameters={})
    return Connectivity.from_array(
        rng.random((3, 3, 1, 4)), source=NODES, times=np.arange(4.0), provenance=prov
    )


def test_time_resolved_bands_give_one_row_per_time_point(tmp_path):
    p = np.full((3, 3, 1, 4), 0.01)
    p[0, 1, 0, 2] = 0.5
    significant = p < 0.05
    test = SimpleNamespace(
        **{**vars(_test("alpha")), "pvalues": p, "adjusted": p, "significant": significant}
    )
    band = _time_resolved(1)
    res = _write(tmp_path, [test], {"alpha": band})
    df = read_edges(res.edges)
    assert list(df.columns) == list(derivatives.TIME_EDGE_COLUMNS)
    assert len(df) == 6 * 4  # ordered pairs x time points
    cell = df[(df.source == NODES[0]) & (df.target == NODES[1]) & (df.time == 2.0)].iloc[0]
    assert cell.value == pytest.approx(band.values[0, 1, 0, 2])
    assert (cell.p, cell.p_adj, bool(cell.significant)) == (0.5, 0.5, False)
    assert df["significant"].sum() == 23


def test_failed_edges_write_leaves_no_sidecar(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(derivatives, "_edge_rows", fail)
    with pytest.raises(OSError, match="disk full"):
        _write(tmp_path, [], {}, conn=_band(3))
    directory = unit_dir(derivative_root(tmp_path / "out"), ENT, "eeg")
    assert not list(directory.glob("*_conn.json"))
    assert not list(directory.glob(".*"))


def test_sidecar_is_written_last_and_atomically(tmp_path, monkeypatch):
    order = []
    real = derivatives._write_json_atomic

    def spy(path, payload):
        order.append(("json", [q.name for q in path.parent.iterdir()]))
        real(path, payload)

    monkeypatch.setattr(derivatives, "_write_json_atomic", spy)
    res = _write(tmp_path, [], {}, conn=_band(3))
    ((kind, present),) = order
    assert kind == "json"
    assert res.nc.name in present and res.edges.name in present
    assert res.json.name not in present
    assert sorted(q.name for q in res.json.parent.iterdir()) == sorted(
        [res.nc.name, res.json.name, res.edges.name]
    )


# --- signed values and lossless round trip (0.2.1) ---------------------------------------------


def _signed(method="psi"):
    v = np.array([[np.nan, 0.3, -0.2], [-0.3, np.nan, 0.1], [0.2, -0.1, np.nan]])
    return Connectivity.from_array(
        v, source=NODES, provenance=Provenance(method=method, parameters={})
    )


def _table_values(df):
    return {(s, t): v for s, t, v in zip(df.source, df.target, df.value, strict=True)}


def test_antisymmetric_values_keep_their_sign(tmp_path):
    conn = _signed()
    res = _write(tmp_path, [], {"broadband": conn}, conn=conn)
    values = _table_values(read_edges(res.edges))
    assert values[("a", "b")] == 0.3
    assert values[("b", "a")] == -0.3
    meta = json.loads(res.json.read_text(encoding="utf-8"))
    assert meta["Signed"] is True
    assert meta["Antisymmetric"] is True


@pytest.mark.parametrize("method", ["psi", "trgc"])
def test_antisymmetric_description_speaks_of_net_flow(tmp_path, method):
    conn = _signed(method)
    meta = json.loads(
        _write(tmp_path, [], {"broadband": conn}, conn=conn).json.read_text(encoding="utf-8")
    )
    assert meta["Description"] == (
        f"{method} connectivity; values[i, j] is the net flow from NodeLabels[i] to "
        "NodeLabels[j] (values[j, i] = -values[i, j])."
    )
    plain = json.loads(_write(tmp_path / "gc", [], {"theta": _band(1)}).json.read_text("utf-8"))
    assert "is the influence of NodeLabels[i] on NodeLabels[j]" in plain["Description"]


def test_undirected_antisymmetric_description_is_not_a_flow(tmp_path):
    conn = _signed("imcoh")
    meta = json.loads(
        _write(tmp_path, [], {"broadband": conn}, conn=conn).json.read_text(encoding="utf-8")
    )
    assert meta["Directed"] is False
    assert meta["Antisymmetric"] is True
    assert meta["Description"] == (
        "imcoh connectivity; values[i, j] is signed and values[j, i] = -values[i, j]; "
        "the sign does not give a direction."
    )


def test_signed_but_not_antisymmetric_method(tmp_path):
    v = np.array([[0.0, -0.6, 0.2], [0.4, 0.0, -0.1], [0.3, 0.5, 0.0]])
    conn = Connectivity.from_array(
        v, source=NODES, provenance=Provenance(method="pcmci", parameters={})
    )
    res = _write(tmp_path, [], {"broadband": conn}, conn=conn)
    assert _table_values(read_edges(res.edges))[("a", "b")] == -0.6
    meta = json.loads(res.json.read_text(encoding="utf-8"))
    assert (meta["Signed"], meta["Antisymmetric"]) == (True, False)


def test_unsigned_values_have_both_flags_false(tmp_path):
    meta = json.loads(_write(tmp_path, [], {"theta": _band(1)}).json.read_text(encoding="utf-8"))
    assert (meta["Signed"], meta["Antisymmetric"]) == (False, False)


def test_complex_values_stay_magnitudes(tmp_path):
    v = np.array([[0, 3 - 4j, 1j], [-3 + 4j, 0, 2], [-1j, -2, 0]], dtype=complex)
    conn = Connectivity.from_array(
        v, source=NODES, provenance=Provenance(method="not_registered", parameters={})
    )
    res = _write(tmp_path, [], {"broadband": conn}, conn=conn)
    assert _table_values(read_edges(res.edges))[("b", "a")] == 5.0
    meta = json.loads(res.json.read_text(encoding="utf-8"))
    assert meta["ValueIsMagnitude"] is True
    assert (meta["Signed"], meta["Antisymmetric"]) == (False, False)


def test_nan_cells_round_trip_as_nan(tmp_path):
    conn = _signed()
    v = np.array(conn.values)
    v[0, 2], v[2, 0] = np.nan, np.nan
    conn = Connectivity.from_array(v[:, :, 0, 0], source=NODES, provenance=conn.provenance)
    res = _write(tmp_path, [], {"broadband": conn}, conn=conn)
    assert "n/a" in res.edges.read_text(encoding="utf-8")
    values = _table_values(read_edges(res.edges))
    assert np.isnan(values[("a", "c")]) and np.isnan(values[("c", "a")])
    assert values[("b", "c")] == 0.1


def test_edge_values_round_trip_bitwise(tmp_path):
    # pandas < 3.1 parses floats lossily by default (about 1e-16 off); the reader must not
    rng = np.random.default_rng(3)
    nodes = tuple(f"n{k}" for k in range(16))
    v = rng.standard_normal((16, 16)) * 10.0 ** rng.integers(-12, 3, (16, 16))
    conn = Connectivity.from_array(
        v, source=nodes, provenance=Provenance(method="not_registered", parameters={})
    )
    res = _write(tmp_path, [], {"broadband": conn}, conn=conn, node_kinds=None)
    values = _table_values(read_edges(res.edges))
    mismatched = [
        (s, t)
        for i, s in enumerate(nodes)
        for j, t in enumerate(nodes)
        if i != j and values[(s, t)] != v[i, j]
    ]
    assert mismatched == []


def test_time_resolved_table_keeps_sign_and_bits(tmp_path):
    rng = np.random.default_rng(5)
    v = rng.standard_normal((3, 3, 1, 4)) / 7.0
    conn = Connectivity.from_array(
        v, source=NODES, times=np.arange(4.0), provenance=Provenance(method="psi", parameters={})
    )
    df = read_edges(_write(tmp_path, [], {"alpha": conn}, conn=conn).edges)
    assert (df.value < 0).any()
    for s, t, time, value in zip(df.source, df.target, df.time, df.value, strict=True):
        assert value == v[NODES.index(s), NODES.index(t), 0, int(time)]


def test_labels_that_look_like_numbers_or_na_stay_text(tmp_path):
    # read_csv would read "1" as a number and "NA" / "None" as missing; only n/a is missing
    nodes = ("1", "NA", "None")
    v = np.array([[0.0, 0.1 / 3, np.nan], [-2.5e-9, 0.0, 7.0], [1 / 7, 123.456, 0.0]])
    conn = Connectivity.from_array(
        v, source=nodes, provenance=Provenance(method="not_registered", parameters={})
    )
    res = _write(tmp_path, [], {"1": conn}, conn=conn)
    df = read_edges(res.edges)
    pairs = [(s, t) for s in nodes for t in nodes if s != t]
    assert list(zip(df.source, df.target, strict=True)) == pairs
    assert list(df.band) == ["1"] * len(pairs)
    values = _table_values(df)
    assert np.isnan(values[("1", "None")])
    for s, t in pairs:
        if (s, t) != ("1", "None"):
            assert values[(s, t)] == v[nodes.index(s), nodes.index(t)]
    assert df["p"].isna().all() and df["p_adj"].isna().all()


def test_unknown_method_flags_are_inferred(tmp_path):
    anti = _signed(method="not_registered")
    meta = json.loads(
        _write(tmp_path / "a", [], {"x": anti}, conn=anti).json.read_text(encoding="utf-8")
    )
    assert (meta["Signed"], meta["Antisymmetric"]) == (True, True)
    plain = _band(2)
    plain = Connectivity.from_array(
        np.asarray(plain.values)[:, :, 0, 0],
        source=NODES,
        provenance=Provenance(method="not_registered", parameters={}),
    )
    meta = json.loads(
        _write(tmp_path / "b", [], {"x": plain}, conn=plain).json.read_text(encoding="utf-8")
    )
    assert (meta["Signed"], meta["Antisymmetric"]) == (False, False)


def test_acq_goes_between_task_and_run():
    name = filename(
        {"sub": "01", "task": "rest", "acq": "MedOff", "run": "1"},
        desc="gc",
        suffix="conn",
        ext=".nc",
    )
    assert name == "sub-01_task-rest_acq-MedOff_run-1_desc-gc_conn.nc"
    assert (
        filename({"sub": "01", "task": "rest", "run": "1"}, desc="gc", suffix="conn", ext=".nc")
        == "sub-01_task-rest_run-1_desc-gc_conn.nc"
    )
