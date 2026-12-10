"""Write the result of :func:`dirconn.graph.graph_test` as a derivatives result.

One result is four files in ``<root>/sub-<label>[/ses-<label>]/<datatype>/``: the test table
(``_metrics.tsv``), the node-level metrics (``_nodes.tsv``), the null values (``_null.nc``) and
a JSON sidecar (``_metrics.json``). The sidecar is written last and marks the result as complete.
The rules are G3-1 to G3-10 in ``docs/decisions/0008-graph-analysis.md``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import platform
import re
import secrets
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import xarray as xr

from dirconn.graph.core import Graph
from dirconn.graph.metrics import metric_definition
from dirconn.graph.nodes import NODE_COLUMNS
from dirconn.graph.nulls import DENSITY_KEY_SCALE, NULL_KEY, PILOT_KEY
from dirconn.graph.testing import TABLE_COLUMNS, GraphTestResult
from dirconn.graph.threshold import threshold
from dirconn.io.derivatives import (
    _exact_float_parsing,
    _json_text,
    filename,
    unit_dir,
    write_dataset_description,
)

__all__ = [
    "BIDS_DATATYPES",
    "GraphResultFiles",
    "graph_result_files",
    "read_graph_table",
    "rebuild_null_auc",
    "write_graph_result",
]

BIDS_DATATYPES: tuple[str, ...] = (
    "anat",
    "beh",
    "dwi",
    "eeg",
    "fmap",
    "func",
    "ieeg",
    "meg",
    "micr",
    "motion",
    "mrs",
    "nirs",
    "perf",
    "pet",
)
"""Data types of BIDS 1.9.0, the allowed values of ``datatype`` (rule G3-6)."""

NETCDF_ENGINE: Final = "netcdf4"
NETCDF_FORMAT: Final = "NETCDF4"
STAGING_PREFIX = ".dirconn-graph-staging-"
INPUT_KEYS: tuple[str, ...] = ("matrix", "labels", "lut")

AUC_RULE: dict[str, str] = {
    "order": "ascending density",
    "integral": "trapezoid: sum((d[k+1] - d[k]) * (v[k] + v[k+1]) / 2)",
    "nan": "a replicate that is NaN at one density or more has an AUC of NaN",
}
"""The rule that rebuilds ``null_auc`` from ``null_values`` (rule G3-8)."""

_LABEL = re.compile(r"^[A-Za-z0-9]+$")


@dataclass(frozen=True)
class GraphResultFiles:
    """Paths of one graph result.

    Parameters
    ----------
    metrics : Path
        The test table, ``*_desc-<desc>_metrics.tsv``.
    nodes : Path
        The node-level metrics, ``*_desc-<desc>_nodes.tsv``.
    null : Path
        The null values, ``*_desc-<desc>_null.nc``.
    json : Path
        The sidecar, ``*_desc-<desc>_metrics.json``. It marks the result as complete.
    """

    metrics: Path
    nodes: Path
    null: Path
    json: Path

    def all(self) -> tuple[Path, Path, Path, Path]:
        """Return the four paths, the sidecar last."""
        return (self.metrics, self.nodes, self.null, self.json)


def graph_result_files(
    root: Path, entities: Mapping[str, str], *, datatype: str, desc: str = "graph"
) -> GraphResultFiles:
    """Return the four paths of a graph result.

    Parameters
    ----------
    root : Path
        The derivatives dataset root (``<out>/dirconn``). No default.
    entities : mapping of str to str
        ``{"sub": label}`` and optionally ``"ses"``. Labels hold letters and digits only.
    datatype : str
        One of :data:`BIDS_DATATYPES`. No default.
    desc : str
        Value of the ``desc`` entity. Default ``"graph"``. Letters and digits only.

    Returns
    -------
    GraphResultFiles
        The paths. The function does not create or read files.

    Raises
    ------
    ValueError
        If an entity, ``datatype`` or ``desc`` is not valid.
    """
    _check_names(entities, datatype, desc)
    folder = unit_dir(Path(root), entities, datatype)
    keep = {k: v for k, v in entities.items() if k in ("sub", "ses")}

    def path(suffix: str, ext: str) -> Path:
        return folder / filename(keep, desc=desc, suffix=suffix, ext=ext)

    return GraphResultFiles(
        metrics=path("metrics", ".tsv"),
        nodes=path("nodes", ".tsv"),
        null=path("null", ".nc"),
        json=path("metrics", ".json"),
    )


def write_graph_result(
    result: GraphTestResult,
    node_values: pd.DataFrame,
    *,
    graph: Graph,
    inputs: Mapping[str, str | os.PathLike[str] | None],
    root: Path,
    entities: Mapping[str, str],
    datatype: str,
    desc: str = "graph",
    command: Sequence[str] | None = None,
    read_arguments: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    overwrite: bool = False,
) -> GraphResultFiles:
    """Write a graph result: test table, node-level metrics, null values and sidecar.

    Parameters
    ----------
    result : GraphTestResult
        The result of :func:`dirconn.graph.graph_test` on ``graph``. No default.
    node_values : pandas.DataFrame
        The result of :func:`dirconn.graph.node_metrics_by_density` on ``graph`` with the
        densities and ``binarize`` of ``result``. No default.
    graph : Graph
        The graph before thresholding that ``result`` tests. Its nodes give the node labels of
        the sidecar. No default.
    inputs : mapping of str to path or None
        The files the graph was read from, with the keys ``"matrix"``, ``"labels"`` and
        ``"lut"``. A missing key or None means no file. No default.
    root : Path
        The derivatives dataset root (``<out>/dirconn``). No default. Created when missing.
    entities : mapping of str to str
        ``{"sub": label}`` and optionally ``"ses"``. No default.
    datatype : str
        One of :data:`BIDS_DATATYPES`. No default: the matrix does not tell its source.
    desc : str
        Value of the ``desc`` entity. Default ``"graph"``. Letters and digits only.
    command : sequence of str, optional
        The command line, recorded in the sidecar. Default None.
    read_arguments : mapping, optional
        The arguments of :func:`dirconn.io.connectome.read_connectome`, recorded in the sidecar
        to reproduce the graph. Default None.
    warnings : sequence of str
        Warning messages to record in the sidecar. Default ``()``.
    overwrite : bool
        If False (default), an existing target file is an error.

    Input constraints
    -----------------
    - The columns of ``node_values`` are :data:`dirconn.graph.nodes.NODE_COLUMNS`; its node
      names are the names of ``graph``; its densities are the densities of ``result``.
    - The columns of ``result.table`` are :data:`dirconn.graph.testing.TABLE_COLUMNS`.

    Behavior
    --------
    - The function does not modify its inputs.
    - It writes the three data files and the sidecar to a staging directory in the target
      directory, deletes an old sidecar, moves the data files and then the sidecar into place,
      and deletes the staging directory (rule G3-4). If a step fails before the old sidecar is
      deleted, an old result stays complete. Later, the target has no sidecar.
    - NaN is ``n/a`` in the tables and null in the sidecar. Floats are written with their
      shortest exact representation; :func:`read_graph_table` reads them back exactly.
    - The NetCDF file holds ``null_values`` (engine ``netcdf4``, format ``NETCDF4``). The
      sidecar gives the rule that rebuilds ``null_auc`` (:func:`rebuild_null_auc`).
    - ``dataset_description.json`` is written only if it does not exist.
    - Two processes must not write the same target at the same time.

    Returns
    -------
    GraphResultFiles
        The four paths.

    Raises
    ------
    FileExistsError
        If a target file exists and ``overwrite`` is False.
    ValueError
        If an argument is not valid or the tables do not match.
    OSError
        If a file cannot be written.

    Examples
    --------
    >>> import tempfile
    >>> import numpy as np
    >>> from pathlib import Path
    >>> from dirconn.graph import Graph, graph_test, node_metrics_by_density
    >>> rng = np.random.default_rng(0)
    >>> w = np.triu(rng.uniform(size=(12, 12)), 1)
    >>> g = Graph.from_array(w + w.T, [f"n{i}" for i in range(12)], directed=False,
    ...                      kind="structural")
    >>> result = graph_test(g, ["clustering"], n_null=9, densities=[0.3, 0.4], seed=1)
    ... # doctest: +SKIP
    >>> nodes = node_metrics_by_density(g, ["degree"], densities=[0.3, 0.4])  # doctest: +SKIP
    >>> files = write_graph_result(result, nodes, graph=g, inputs={},
    ...                            root=Path(tempfile.mkdtemp()), entities={"sub": "01"},
    ...                            datatype="dwi")  # doctest: +SKIP
    """
    if not isinstance(result, GraphTestResult):
        raise ValueError(f"result must be a GraphTestResult, got {type(result).__name__}.")
    if not isinstance(graph, Graph):
        raise ValueError(f"graph must be a Graph, got {type(graph).__name__}.")
    files = graph_result_files(root, entities, datatype=datatype, desc=desc)
    densities = [float(d) for d in result.null_values.coords["density"].values]
    _check_tables(result, node_values, graph, densities)
    unknown = sorted(set(inputs) - set(INPUT_KEYS))
    if unknown:
        raise ValueError(f"inputs has unknown keys {unknown}; use {list(INPUT_KEYS)}.")
    existing = [p for p in files.all() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "The result exists: " + ", ".join(str(p) for p in existing) + ". Set overwrite=True "
            "(command line: --overwrite) to replace it."
        )
    input_entries = {key: _input_entry(inputs.get(key)) for key in INPUT_KEYS}

    root = Path(root)
    if not (root / "dataset_description.json").exists():
        write_dataset_description(root, version=_version("dirconn") or "unknown", container=None)
    folder = files.json.parent
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / f"{STAGING_PREFIX}{os.getpid()}-{secrets.token_hex(4)}"
    staging.mkdir()
    try:
        staged = GraphResultFiles(*(staging / p.name for p in files.all()))
        _write_table(result.table[list(TABLE_COLUMNS)], staged.metrics)
        _write_table(node_values[list(NODE_COLUMNS)], staged.nodes)
        _write_null(result.null_values, staged.null)
        sidecar = _sidecar(
            result,
            graph,
            densities,
            staged,
            input_entries,
            datatype=datatype,
            desc=desc,
            entities=entities,
            command=command,
            read_arguments=read_arguments,
            warnings=warnings,
        )
        staged.json.write_text(_json_text(sidecar), encoding="utf-8")
        files.json.unlink(missing_ok=True)
        for source, target in zip(staged.all()[:3], files.all()[:3], strict=True):
            os.replace(source, target)
        os.replace(staged.json, files.json)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return files


def read_graph_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read ``metrics.tsv`` or ``nodes.tsv`` of a graph result.

    ``n/a`` becomes NaN, and floats are read back exactly as written.

    Parameters
    ----------
    path : str or path
        The file. No default.

    Returns
    -------
    pandas.DataFrame
        The table, with the columns of the file.
    """
    return pd.read_csv(
        path, sep="\t", na_values=["n/a"], keep_default_na=False, **_exact_float_parsing()
    )


def rebuild_null_auc(null_values: xr.DataArray) -> xr.DataArray:
    """Rebuild the AUC of each null replicate from the null values (rule G3-8).

    Parameters
    ----------
    null_values : xarray.DataArray
        Dims ``(metric, density, replicate)``, as ``GraphTestResult.null_values`` or the
        ``null.nc`` file. No default.

    Behavior
    --------
    - The densities are sorted in ascending order.
    - The integral is the trapezoid rule over the density.
    - A replicate that is NaN at one density or more has an AUC of NaN.

    Returns
    -------
    xarray.DataArray
        Dims ``(metric, replicate)``. The input is not modified.
    """
    ordered = null_values.sortby("density").transpose("metric", "density", "replicate")
    x = np.asarray(ordered.coords["density"].values, dtype=float)
    values = np.asarray(ordered.values, dtype=float)
    widths = np.diff(x)[None, :, None]
    auc = np.sum(widths * (values[:, 1:, :] + values[:, :-1, :]) / 2.0, axis=1)
    auc[np.isnan(values).any(axis=1)] = np.nan
    return xr.DataArray(
        auc,
        dims=("metric", "replicate"),
        coords={"metric": ordered.coords["metric"], "replicate": ordered.coords["replicate"]},
        name="null_auc",
    )


# ---------------------------------------------------------------------- checks


def _check_names(entities: Mapping[str, str], datatype: str, desc: str) -> None:
    if "sub" not in entities or not entities["sub"]:
        raise ValueError("entities must have a 'sub' label.")
    extra = sorted(set(entities) - {"sub", "ses"})
    if extra:
        raise ValueError(f"entities can have 'sub' and 'ses' only, got also {extra}.")
    for key, value in entities.items():
        if value and not _LABEL.match(str(value)):
            raise ValueError(f"The {key} label must hold letters and digits only, got {value!r}.")
    if datatype not in BIDS_DATATYPES:
        raise ValueError(f"datatype must be one of {list(BIDS_DATATYPES)}, got {datatype!r}.")
    if not isinstance(desc, str) or not _LABEL.match(desc):
        raise ValueError(f"desc must hold letters and digits only, got {desc!r}.")


def _check_tables(
    result: GraphTestResult, node_values: pd.DataFrame, graph: Graph, densities: list[float]
) -> None:
    if list(result.table.columns) != list(TABLE_COLUMNS):
        raise ValueError(
            f"result.table has the columns {list(result.table.columns)}, not {list(TABLE_COLUMNS)}."
        )
    if not isinstance(node_values, pd.DataFrame):
        raise ValueError(f"node_values must be a DataFrame, got {type(node_values).__name__}.")
    if list(node_values.columns) != list(NODE_COLUMNS):
        raise ValueError(
            f"node_values has the columns {list(node_values.columns)}, not {list(NODE_COLUMNS)}. "
            "Use dirconn.graph.node_metrics_by_density."
        )
    names = set(graph.names)
    found = set(node_values["node"])
    if found != names:
        raise ValueError(
            "The node names of node_values differ from the names of graph: "
            f"{len(found - names)} unknown, {len(names - found)} missing."
        )
    table_densities = sorted(set(result.table["density"].dropna().astype(float)))
    if table_densities != densities:
        raise ValueError(f"result.table has the densities {table_densities}, not {densities}.")
    node_densities = sorted(set(node_values["density"].astype(float)))
    if node_densities != densities:
        raise ValueError(
            f"node_values has the densities {node_densities}; result has {densities}. Use the "
            "densities of the test."
        )


# ---------------------------------------------------------------------- files


def _write_table(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, sep="\t", index=False, na_rep="n/a")


def _write_null(null_values: xr.DataArray, path: Path) -> None:
    array = null_values.sortby("density").transpose("metric", "density", "replicate")
    array = array.copy()
    array.name = "null_values"
    array.attrs = {"description": "metric values of the main null replicates; NaN is invalid"}
    array.to_netcdf(os.fspath(path), engine=NETCDF_ENGINE, format=NETCDF_FORMAT)


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_entry(path: str | os.PathLike[str] | None) -> dict[str, str] | None:
    if path is None:
        return None
    return {
        "path": os.fspath(path),
        "resolved": str(Path(path).resolve()),
        "sha256": _sha256(path),
    }


# ---------------------------------------------------------------------- sidecar


def _sidecar(
    result: GraphTestResult,
    graph: Graph,
    densities: list[float],
    staged: GraphResultFiles,
    inputs: Mapping[str, dict[str, str] | None],
    *,
    datatype: str,
    desc: str,
    entities: Mapping[str, str],
    command: Sequence[str] | None,
    read_arguments: Mapping[str, Any] | None,
    warnings: Sequence[str],
) -> dict[str, Any]:
    prov = result.provenance
    metrics = list(dict.fromkeys(result.table["metric"]))
    definitions = []
    for d in densities:
        g = threshold(graph, density=d, binarize=bool(prov["binarize"]))
        for m in metrics:
            definitions.append(
                {
                    "metric": m,
                    "density": d,
                    "definition": metric_definition(
                        m, directed=g.directed, weighted=not g.is_binary
                    ),
                }
            )
    return _json_safe(
        {
            "Description": "Graph metrics tested against a null model (dirconn.graph.graph_test)",
            "GraphResultVersion": "1",
            "Entities": dict(entities),
            "Datatype": datatype,
            "Desc": desc,
            "command": list(command) if command is not None else None,
            "inputs": dict(inputs),
            "read_connectome": dict(read_arguments) if read_arguments is not None else None,
            "graph_test": {k: v for k, v in prov.items() if k != "graph"},
            "graph": {
                "directed": graph.directed,
                "kind": graph.kind,
                "n_nodes": graph.n_nodes,
                "n_edges": graph.n_edges,
                "provenance": prov.get("graph"),
            },
            "nodes": _node_labels(graph),
            "metric_definitions": definitions,
            "metric_settings": {"normalize": prov["normalize"], "length": prov["length"]},
            "mixing": result.mixing.to_dict(orient="records"),
            "warnings": list(warnings),
            "auc_rule": AUC_RULE,
            "reproduce": _reproduce(prov),
            "files": {
                "metrics": {"name": _final_name(staged.metrics), "sha256": _sha256(staged.metrics)},
                "nodes": {"name": _final_name(staged.nodes), "sha256": _sha256(staged.nodes)},
                "null": {
                    "name": _final_name(staged.null),
                    "sha256": _sha256(staged.null),
                    "engine": NETCDF_ENGINE,
                    "format": NETCDF_FORMAT,
                    "variable": "null_values",
                    "dims": ["metric", "density", "replicate"],
                },
            },
            "software": software_versions(),
        }
    )


def _final_name(path: Path) -> str:
    return path.name


def _node_labels(graph: Graph) -> list[dict[str, Any]]:
    labels = []
    for i, node in enumerate(graph.nodes):
        entry: dict[str, Any] = {"index": i + 1, "name": node.name}
        for field in ("region", "hemisphere", "atlas"):
            value = getattr(node, field)
            if value is not None:
                entry[field] = value
        if node.pos is not None:
            entry.update({"x": node.pos[0], "y": node.pos[1], "z": node.pos[2], "units": "m"})
        labels.append(entry)
    return labels


def _reproduce(prov: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "pilot_generator": (
            "pilot_rng(seed, level, q, density): default_rng(SeedSequence(seed, spawn_key="
            "(PILOT_KEY, level, q, round(density * DENSITY_KEY_SCALE))))"
        ),
        "null_generator": (
            "null_rng(seed, r, density): default_rng(SeedSequence(seed, spawn_key="
            "(NULL_KEY, r, round(density * DENSITY_KEY_SCALE))))"
        ),
        "replicate": (
            "null_replicate(threshold(graph, density=density, binarize=binarize), null=null, "
            "rng=rng, n_swaps_per_edge=level); then Louvain seed = int(rng.integers(2**32)) "
            "from the same generator"
        ),
        "observed_louvain_seed": "seed",
        "unmixed": "overlap_observed > mixing.d1_ref + 0.05 (main replicates only)",
        "PILOT_KEY": PILOT_KEY,
        "NULL_KEY": NULL_KEY,
        "DENSITY_KEY_SCALE": DENSITY_KEY_SCALE,
        "pilot_levels": prov.get("pilot_levels"),
        "pilot_replicates": prov.get("pilot_replicates"),
        "reference_level": prov.get("reference_level"),
        "needs": [
            "the input files (check inputs.*.sha256)",
            "the arguments in read_connectome and graph_test",
            "the versions in software",
        ],
    }


def software_versions() -> dict[str, str | None]:
    """Return the versions that a graph result depends on (rule G3-10).

    Returns
    -------
    dict
        Python, dirconn, numpy, scipy, pandas, xarray, networkx (None if not installed),
        netCDF4, the netCDF-C and HDF5 libraries of netCDF4, and the platform string.
    """
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for package in ("dirconn", "numpy", "scipy", "pandas", "xarray", "networkx", "netCDF4"):
        versions[package] = _version(package)
    try:
        import netCDF4
    except ImportError:  # pragma: no cover - netCDF4 is a core dependency
        versions["netcdf-c"] = versions["hdf5"] = None
    else:
        versions["netcdf-c"] = str(netCDF4.__netcdf4libversion__)
        versions["hdf5"] = str(netCDF4.__hdf5libversion__)
    versions["platform"] = platform.platform()
    return versions


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _json_safe(obj: Any) -> Any:
    """Convert to strict JSON types: NaN and infinity become None."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj
