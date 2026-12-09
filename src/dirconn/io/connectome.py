"""Reading of connectivity matrices from text files as a :class:`~dirconn.graph.Graph`.

The typical input is the CSV file of MRtrix3 ``tck2connectome``.

The reading rules C1 to C7 are documented in ``docs/decisions/0008-graph-analysis.md`` and in
:func:`read_connectome`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dirconn.data.channels import ChannelMeta
from dirconn.data.network import dk_node
from dirconn.graph.core import KINDS, Graph
from dirconn.graph.exceptions import GraphInputError

TRIANGLES: tuple[str, ...] = ("full", "upper", "lower")
"""Allowed values of ``triangle``."""

LABEL_COLUMNS: tuple[str, ...] = (
    "name",
    "index",
    "x",
    "y",
    "z",
    "region",
    "hemisphere",
    "atlas",
)
"""Allowed columns of a labels file; ``name`` is required."""

PathLike = str | os.PathLike[str]


def read_connectome(
    matrix: PathLike,
    *,
    kind: str = "structural",
    directed: bool = False,
    triangle: str | None = None,
    labels: PathLike | None = None,
    lut: PathLike | None = None,
    coords: Any = None,
    coord_units: str | None = None,
    header: bool | str = "auto",
    delimiter: str | None = None,
) -> Graph:
    """Read a connectivity matrix from a text file and return a graph.

    Parameters
    ----------
    matrix : str or path
        Text file with one row of the matrix on each line, for example the CSV file of
        MRtrix3 ``tck2connectome``. No default.
    kind : {"structural", "functional"}
        Default ``"structural"``.
    directed : bool
        Default False. If False, the matrix must describe an undirected graph (see
        ``triangle``). If True, ``triangle`` must be None.
    triangle : {"full", "upper", "lower"}, optional
        Which part of the matrix the file stores. Default None. ``"upper"``: the file stores
        the upper triangle and the strict lower triangle is 0. ``"lower"``: the reverse.
        ``"full"`` or None: the file stores the full symmetric matrix.
    labels : str or path, optional
        Tab-separated file with one row per node, in the order of the matrix rows. Default
        None. Required column ``name``. Optional columns ``index``, ``x``, ``y``, ``z``,
        ``region``, ``hemisphere``, ``atlas``. Not allowed together with ``lut``.
    lut : str or path, optional
        MRtrix3 or FreeSurfer lookup table: lines ``index name ...``, with ``#`` comments.
        Default None. Not allowed together with ``labels``.
    coords : array_like of float, shape (n, 3), optional
        Node coordinates. Default None. Not allowed if ``labels`` has ``x``, ``y``, ``z``.
    coord_units : {"mm", "m"}, optional
        Unit of the coordinates in ``coords`` or in ``labels``. Default None. Required if
        coordinates are given.
    header : bool or "auto"
        Default ``"auto"``. True: the first line holds the node names. False: no header.
        ``"auto"``: the first line is a header if one of its cells is not a number.
    delimiter : str, optional
        Cell delimiter. Default None: a comma if the first line contains a comma, a tab if it
        contains a tab, else white space.

    Input constraints
    -----------------
    - C1: the matrix is square with 3 or more rows, and every value is a finite number of 0 or
      more.
    - C2: if ``directed`` is False and the matrix is exactly symmetric, ``triangle`` is None
      or ``"full"``.
    - C3: if ``directed`` is False and the matrix is not symmetric, ``triangle`` is
      ``"upper"`` or ``"lower"``.
    - C4: if ``triangle="upper"``, the strict lower triangle is 0 (and the reverse for
      ``"lower"``).
    - C5: if ``directed`` is True, ``triangle`` is None.
    - C6: if a header is present, its names equal the node names of ``labels`` or ``lut``,
      in the same order.
    - The number of labels equals the number of matrix rows. Names are unique and not empty.
    - In ``labels``, the column ``index``, if present, is 1, 2, ..., n.
    - In ``lut``, the indices other than 0 are exactly 1, 2, ..., n. The function ignores
      index 0 (background).

    Behavior
    --------
    - The function reads the files. It does not modify them.
    - The function never fills a triangle by inference. With ``triangle="upper"`` or
      ``"lower"``, it copies the stored triangle to the other triangle.
    - Node ``i`` is row ``i`` of the matrix and line ``i`` of ``labels`` (or index ``i + 1``
      of ``lut``). Without ``labels`` and ``lut``, the node names are ``node-001``,
      ``node-002``, ... (from a header, if there is one).
    - If ``atlas`` is ``"DK"``, the function gets the region and the hemisphere from the
      name with :func:`dirconn.data.network.dk_node`. Columns ``region`` and ``hemisphere``
      override them.
    - Every node has ``node_kind="cortical"``.
    - Values on the diagonal become 0, as in :meth:`Graph.from_array`.
    - The result does not depend on a random seed.

    Returns
    -------
    Graph
        A new graph. ``provenance.parameters`` records the file names, ``triangle`` and
        ``directed``.

    Raises
    ------
    GraphInputError
        If a constraint in "Input constraints" is not met, or if a file cannot be read as
        described.

    Examples
    --------
    >>> from dirconn.io.connectome import read_connectome
    >>> g = read_connectome("connectome.csv", triangle="upper",
    ...                     lut="fs_default.txt")  # doctest: +SKIP
    """
    if kind not in KINDS:
        raise GraphInputError(f"kind must be one of {KINDS}, got {kind!r}.")
    if triangle is not None and triangle not in TRIANGLES:
        raise GraphInputError(f"triangle must be None or one of {TRIANGLES}, got {triangle!r}.")
    if directed and triangle is not None:
        raise GraphInputError(
            f"directed=True needs the full matrix, so triangle must be None, got {triangle!r}."
        )
    if labels is not None and lut is not None:
        raise GraphInputError("Give labels or lut, not both.")
    if header not in (True, False, "auto"):
        raise GraphInputError(f"header must be True, False or 'auto', got {header!r}.")

    values, header_names = _read_matrix(Path(matrix), header=header, delimiter=delimiter)
    n = values.shape[0]
    values = _apply_triangle(values, directed=directed, triangle=triangle)

    if labels is not None:
        nodes, label_coords = _read_labels(Path(labels), n)
    elif lut is not None:
        nodes, label_coords = _read_lut(Path(lut), n), None
    else:
        names = header_names or tuple(f"node-{i + 1:03d}" for i in range(n))
        nodes, label_coords = tuple(ChannelMeta(name, node_kind="cortical") for name in names), None
    if header_names is not None and header_names != tuple(node.name for node in nodes):
        raise GraphInputError(
            "The header of the matrix file does not match the node names of the labels "
            f"(first header names: {list(header_names[:3])}, first labels: "
            f"{[node.name for node in nodes[:3]]}). Check the node order."
        )
    if label_coords is not None:
        if coords is not None:
            raise GraphInputError(
                "Coordinates are given in labels (x, y, z) and in coords. Give them in one place."
            )
        coords = label_coords
    graph = Graph.from_array(
        values,
        [node.name for node in nodes],
        directed=directed,
        kind=kind,
        coords=coords,
        coord_units=coord_units,
        nodes=nodes,
    )
    return graph._derive(
        graph.weights,
        {
            "op": "read_connectome",
            "matrix": Path(matrix).name,
            "labels": None if labels is None else Path(labels).name,
            "lut": None if lut is None else Path(lut).name,
            "triangle": triangle,
            "directed": bool(directed),
        },
    )


def _read_matrix(
    path: Path, *, header: bool | str, delimiter: str | None
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as error:
        raise GraphInputError(f"Cannot read the matrix file {str(path)!r}: {error}.") from None
    if not lines:
        raise GraphInputError(f"The matrix file {str(path)!r} is empty.")
    if delimiter is None:
        delimiter = "," if "," in lines[0] else "\t" if "\t" in lines[0] else None
    rows = [[cell.strip() for cell in line.strip().split(delimiter)] for line in lines]
    has_header = header is True or (header == "auto" and not all(_is_number(c) for c in rows[0]))
    names: tuple[str, ...] | None = None
    if has_header:
        names = tuple(rows[0])
        rows = rows[1:]
    lengths = sorted({len(row) for row in rows})
    if len(lengths) != 1 or lengths[0] != len(rows):
        raise GraphInputError(
            f"The matrix in {str(path)!r} must be square, got {len(rows)} rows with lengths "
            f"{lengths}. Check the delimiter and the header setting."
        )
    try:
        values = np.array([[float(cell) for cell in row] for row in rows], dtype=np.float64)
    except ValueError:
        raise GraphInputError(
            f"The matrix file {str(path)!r} has a cell that is not a number below the first "
            "line. Check the delimiter."
        ) from None
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise GraphInputError(
            f"The matrix in {str(path)!r} must be square, got {len(rows)} rows with lengths "
            f"{sorted({len(row) for row in rows})}."
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise GraphInputError(
            f"The matrix in {str(path)!r} must hold finite values of 0 or more; it has "
            f"{int(np.count_nonzero(~np.isfinite(values)))} NaN or infinite values and "
            f"{int(np.count_nonzero(values < 0))} negative values."
        )
    if values.shape[0] < 3:
        raise GraphInputError(f"The matrix must have 3 or more rows, got {values.shape[0]}.")
    if names is not None and len(names) != values.shape[0]:
        raise GraphInputError(
            f"The header has {len(names)} names for {values.shape[0]} matrix columns."
        )
    return values, names


def _is_number(cell: str) -> bool:
    try:
        float(cell)
    except ValueError:
        return False
    return True


def _apply_triangle(values: np.ndarray, *, directed: bool, triangle: str | None) -> np.ndarray:
    if directed:
        return values
    lower_zero = not np.any(np.tril(values, k=-1))
    upper_zero = not np.any(np.triu(values, k=1))
    symmetric = np.array_equal(values, values.T)
    if triangle in (None, "full"):
        if symmetric:
            return values
        hint = ""
        if lower_zero:
            hint = (
                " The strict lower triangle is 0: if the file stores the upper triangle only "
                "(tck2connectome without -symmetric), set triangle='upper'."
            )
        elif upper_zero:
            hint = (
                " The strict upper triangle is 0: if the file stores the lower triangle "
                "only, set triangle='lower'."
            )
        raise GraphInputError(
            "The matrix is not symmetric "
            f"(max |W - W.T| = {float(np.max(np.abs(values - values.T))):.3g}) and directed is "
            f"False.{hint} If the graph is directed, set directed=True."
        )
    if triangle == "upper":
        if not lower_zero:
            raise GraphInputError(
                "triangle='upper' needs a strict lower triangle of 0, but it has "
                f"{int(np.count_nonzero(np.tril(values, k=-1)))} values that are not 0."
            )
        upper = np.triu(values, k=1)
        return upper + upper.T + np.diag(np.diag(values))
    if not upper_zero:
        raise GraphInputError(
            "triangle='lower' needs a strict upper triangle of 0, but it has "
            f"{int(np.count_nonzero(np.triu(values, k=1)))} values that are not 0."
        )
    lower = np.tril(values, k=-1)
    return lower + lower.T + np.diag(np.diag(values))


def _read_labels(path: Path, n: int) -> tuple[tuple[ChannelMeta, ...], np.ndarray | None]:
    try:
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as error:
        raise GraphInputError(f"Cannot read the labels file {str(path)!r}: {error}.") from None
    unknown = [c for c in table.columns if c not in LABEL_COLUMNS]
    if unknown:
        raise GraphInputError(
            f"The labels file has unknown columns {unknown}. Allowed columns: {LABEL_COLUMNS}."
        )
    if "name" not in table.columns:
        raise GraphInputError("The labels file needs a 'name' column.")
    if len(table) != n:
        raise GraphInputError(
            f"The labels file has {len(table)} rows for a matrix with {n} rows. Give one label "
            "per matrix row, in the same order."
        )
    if "index" in table.columns:
        try:
            index = [int(v) for v in table["index"]]
        except ValueError:
            raise GraphInputError("The 'index' column must hold integers.") from None
        if index != list(range(1, n + 1)):
            raise GraphInputError(
                f"The 'index' column must be 1, 2, ..., {n} in this order, got "
                f"{index[:5]}{' ...' if n > 5 else ''}. Sort the labels in the order of the rows."
            )
    xyz = [c for c in ("x", "y", "z") if c in table.columns]
    coords: np.ndarray | None = None
    if xyz:
        if len(xyz) != 3:
            raise GraphInputError("The labels file must have all of x, y, z or none of them.")
        try:
            coords = table[["x", "y", "z"]].astype(np.float64).to_numpy()
        except ValueError:
            raise GraphInputError("The columns x, y, z must hold numbers.") from None
    nodes = []
    for _, row in table.iterrows():
        name = str(row["name"]).strip()
        if not name:
            raise GraphInputError("A label name is empty. Every node needs a name.")
        fields: dict[str, Any] = {"type": "misc", "node_kind": "cortical"}
        for column in ("region", "hemisphere", "atlas"):
            if column in table.columns and str(row[column]).strip():
                fields[column] = str(row[column]).strip()
        try:
            if fields.get("atlas") == "DK":
                overrides = {k: v for k, v in fields.items() if k in ("region", "hemisphere")}
                nodes.append(dk_node(name, **overrides))
            else:
                nodes.append(ChannelMeta(name, **fields))
        except ValueError as error:
            raise GraphInputError(f"Label {name!r} is not valid: {error}") from None
    names = [node.name for node in nodes]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise GraphInputError(f"Label names must be unique. Duplicates: {duplicates}.")
    return tuple(nodes), coords


def _read_lut(path: Path, n: int) -> tuple[ChannelMeta, ...]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise GraphInputError(f"Cannot read the lookup table {str(path)!r}: {error}.") from None
    entries: dict[int, str] = {}
    for number, line in enumerate(lines, start=1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) < 2:
            raise GraphInputError(
                f"Line {number} of the lookup table must start with an index and a name, got "
                f"{line!r}."
            )
        try:
            index = int(parts[0])
        except ValueError:
            raise GraphInputError(
                f"Line {number} of the lookup table must start with an integer index, got "
                f"{parts[0]!r}."
            ) from None
        if index in entries:
            raise GraphInputError(f"Index {index} occurs twice in the lookup table.")
        entries[index] = parts[1]
    entries.pop(0, None)
    if sorted(entries) != list(range(1, n + 1)):
        indices = sorted(entries)
        raise GraphInputError(
            f"The lookup table must have the indices 1, 2, ..., {n} (one per matrix row), got "
            f"{len(indices)} indices from {indices[0] if indices else None} to "
            f"{indices[-1] if indices else None}. Check the labelconvert step."
        )
    names = [entries[i] for i in range(1, n + 1)]
    if len(set(names)) != n:
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise GraphInputError(
            f"Names in the lookup table must be unique. Duplicates: {duplicates}."
        )
    return tuple(ChannelMeta(name, node_kind="cortical") for name in names)
