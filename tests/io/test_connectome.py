"""read_connectome: reading rules C1 to C7, labels, lookup tables and coordinates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dirconn.graph import GraphInputError
from dirconn.io.connectome import read_connectome

N = 12


def _sym(seed=0):
    rng = np.random.default_rng(seed)
    w = np.triu(rng.integers(0, 50, (N, N)).astype(float), 1)
    return w + w.T


def _write(path: Path, matrix, delimiter=",", header=None):
    lines = [] if header is None else [delimiter.join(header)]
    lines += [delimiter.join(f"{v:g}" for v in row) for row in np.asarray(matrix)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _lut(path: Path, names, background=True):
    lines = ["# index name r g b a"]
    if background:
        lines.append("0 Unknown 0 0 0 0")
    lines += [f"{i} {name} 10 20 30 0" for i, name in enumerate(names, start=1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


NAMES = [f"region{i:02d}" for i in range(N)]


# ---------------------------------------------------------------------- C1 to C7


def test_c1_rejects_bad_values(tmp_path):
    w = _sym()
    w[0, 1] = -1
    with pytest.raises(GraphInputError, match="negative"):
        read_connectome(_write(tmp_path / "neg.csv", w))
    (tmp_path / "ragged.csv").write_text("1,2,3\n4,5\n6,7,8\n", encoding="utf-8")
    with pytest.raises(GraphInputError, match="square"):
        read_connectome(tmp_path / "ragged.csv")
    (tmp_path / "nan.csv").write_text("0,1,nan\n1,0,1\nnan,1,0\n", encoding="utf-8")
    with pytest.raises(GraphInputError, match="NaN"):
        read_connectome(tmp_path / "nan.csv")
    (tmp_path / "text.csv").write_text("0,1,2\n1,x,1\n2,1,0\n", encoding="utf-8")
    with pytest.raises(GraphInputError, match="not a number"):
        read_connectome(tmp_path / "text.csv")


def test_c2_full_symmetric(tmp_path):
    g = read_connectome(_write(tmp_path / "m.csv", _sym()))
    assert not g.directed and g.n_nodes == N
    assert g.names[0] == "node-001"
    assert read_connectome(tmp_path / "m.csv", triangle="full").n_edges == g.n_edges


def test_c3_asymmetric_without_triangle_is_an_error(tmp_path):
    upper = np.triu(_sym(), 1)
    path = _write(tmp_path / "upper.csv", upper)
    with pytest.raises(GraphInputError, match="triangle='upper'"):
        read_connectome(path)
    with pytest.raises(GraphInputError, match="triangle='lower'"):
        read_connectome(_write(tmp_path / "lower.csv", upper.T))
    rng = np.random.default_rng(1)
    asym = rng.random((N, N))
    with pytest.raises(GraphInputError, match="directed=True"):
        read_connectome(_write(tmp_path / "asym.csv", asym))


def test_c4_triangles(tmp_path):
    full = _sym()
    upper = read_connectome(_write(tmp_path / "u.csv", np.triu(full)), triangle="upper")
    lower = read_connectome(_write(tmp_path / "l.csv", np.tril(full)), triangle="lower")
    np.testing.assert_array_equal(upper.weights, full)
    np.testing.assert_array_equal(lower.weights, full)
    with pytest.raises(GraphInputError, match="strict lower triangle"):
        read_connectome(tmp_path / "l.csv", triangle="upper")
    with pytest.raises(GraphInputError, match="strict upper triangle"):
        read_connectome(tmp_path / "u.csv", triangle="lower")


def test_c5_directed_takes_no_triangle(tmp_path):
    rng = np.random.default_rng(2)
    w = rng.random((N, N)) * (1 - np.eye(N))
    path = _write(tmp_path / "d.csv", w)
    assert read_connectome(path, directed=True).directed
    with pytest.raises(GraphInputError, match="triangle must be None"):
        read_connectome(path, directed=True, triangle="full")


def test_c6_header_auto(tmp_path):
    path = _write(tmp_path / "h.csv", _sym(), header=NAMES)
    assert read_connectome(path).names == tuple(NAMES)
    lut = _lut(tmp_path / "lut.txt", NAMES)
    assert read_connectome(path, lut=lut).names == tuple(NAMES)
    wrong = _lut(tmp_path / "wrong.txt", list(reversed(NAMES)))
    with pytest.raises(GraphInputError, match="header"):
        read_connectome(path, lut=wrong)


def test_c7_header_explicit(tmp_path):
    path = _write(tmp_path / "nh.csv", _sym())
    with pytest.raises(GraphInputError):
        read_connectome(path, header=True)  # the first row is taken as names: 11 rows remain
    assert read_connectome(path, header=False).n_nodes == N
    with pytest.raises(GraphInputError, match="header must be"):
        read_connectome(path, header="yes")


def test_delimiters(tmp_path):
    for name, delimiter in (("t.tsv", "\t"), ("s.txt", " ")):
        g = read_connectome(_write(tmp_path / name, _sym(), delimiter=delimiter))
        np.testing.assert_array_equal(g.weights, _sym())


def test_diagonal_is_zeroed_with_warning(tmp_path):
    from dirconn.data.exceptions import DirconnWarning

    w = _sym() + 5 * np.eye(N)
    with pytest.warns(DirconnWarning, match="diagonal"):
        g = read_connectome(_write(tmp_path / "diag.csv", w))
    assert np.all(np.diag(g.weights) == 0)


# ---------------------------------------------------------------------- lookup tables


def test_lut_ignores_background_and_needs_contiguous_indices(tmp_path):
    path = _write(tmp_path / "m.csv", _sym())
    assert read_connectome(path, lut=_lut(tmp_path / "a.txt", NAMES)).names == tuple(NAMES)
    assert read_connectome(path, lut=_lut(tmp_path / "b.txt", NAMES, background=False)).n_nodes
    gap = tmp_path / "gap.txt"
    gap.write_text("\n".join(f"{i if i < 5 else i + 1} r{i}" for i in range(1, N + 1)) + "\n")
    with pytest.raises(GraphInputError, match="labelconvert"):
        read_connectome(path, lut=gap)
    short = _lut(tmp_path / "short.txt", NAMES[:-1])
    with pytest.raises(GraphInputError, match="indices 1, 2"):
        read_connectome(path, lut=short)
    dup = _lut(tmp_path / "dup.txt", ["same"] * N)
    with pytest.raises(GraphInputError, match="unique"):
        read_connectome(path, lut=dup)
    with pytest.raises(GraphInputError, match="not both"):
        read_connectome(path, lut=dup, labels=dup)


# ---------------------------------------------------------------------- labels and coordinates


def _labels(path: Path, rows, columns):
    lines = ["\t".join(columns)] + ["\t".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_labels_with_coordinates_and_dk(tmp_path):
    dk = [f"area{i}-{'lh' if i % 2 else 'rh'}" for i in range(N)]
    rows = [(i + 1, name, 10 * i, 0, 0, "DK") for i, name in enumerate(dk)]
    labels = _labels(tmp_path / "labels.tsv", rows, ["index", "name", "x", "y", "z", "atlas"])
    path = _write(tmp_path / "m.csv", _sym())
    with pytest.raises(GraphInputError, match="coord_units"):
        read_connectome(path, labels=labels)
    g = read_connectome(path, labels=labels, coord_units="mm")
    assert g.nodes[1].hemisphere == "lh" and g.nodes[1].region == "area1"
    assert g.distance[0, 1] == pytest.approx(0.010)
    with pytest.raises(GraphInputError, match="one place"):
        read_connectome(path, labels=labels, coords=np.zeros((N, 3)), coord_units="mm")


def test_labels_errors(tmp_path):
    path = _write(tmp_path / "m.csv", _sym())
    with pytest.raises(GraphInputError, match="rows for a matrix"):
        read_connectome(path, labels=_labels(tmp_path / "a.tsv", [("a",)], ["name"]))
    bad_index = [(i + 2, f"r{i}") for i in range(N)]
    with pytest.raises(GraphInputError, match="index"):
        read_connectome(path, labels=_labels(tmp_path / "b.tsv", bad_index, ["index", "name"]))
    dup = [("same",)] * N
    with pytest.raises(GraphInputError, match="unique"):
        read_connectome(path, labels=_labels(tmp_path / "c.tsv", dup, ["name"]))
    with pytest.raises(GraphInputError, match="unknown columns"):
        read_connectome(path, labels=_labels(tmp_path / "d.tsv", [("a", 1)] * N, ["name", "q"]))
    not_dk = [(f"r{i}", "DK") for i in range(N)]
    with pytest.raises(GraphInputError, match="not valid"):
        read_connectome(path, labels=_labels(tmp_path / "e.tsv", not_dk, ["name", "atlas"]))


def test_provenance_records_the_files(tmp_path):
    g = read_connectome(_write(tmp_path / "m.csv", np.triu(_sym())), triangle="upper")
    step = g.provenance.history[-1]
    assert step["op"] == "read_connectome" and step["matrix"] == "m.csv"
    assert step["triangle"] == "upper"
    assert g.provenance.input_hash is not None
