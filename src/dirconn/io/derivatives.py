"""Layout of the ``dirconn`` derivatives dataset (version 1), written by the participant pipeline.

A result is one NetCDF file (the full-spectrum :class:`~dirconn.Connectivity`), a JSON sidecar with
the fields a reader needs without opening it, and an optional long ``_edges.tsv`` table with one
row per ordered pair and band. The sidecar is written last and marks the result as complete.
See ``docs/decisions/0003-derivatives-layout.md``.

This module does not import :mod:`dirconn.workflows`; the significance results are described by the
:class:`BandTestLike` protocol.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from dirconn.data.result import Connectivity

__all__ = [
    "DERIVATIVES_VERSION",
    "PIPELINE_NAME",
    "BandTestLike",
    "ResultFiles",
    "derivative_root",
    "filename",
    "read_edges",
    "result_task_key",
    "unit_dir",
    "write_dataset_description",
    "write_result",
]

PIPELINE_NAME = "dirconn"
DERIVATIVES_VERSION = "1"
BIDS_VERSION = "1.9.0"
CODE_URL = "https://github.com/HanweiLiu-Viola/dirconn"
BROADBAND = "broadband"
EDGE_COLUMNS = ("source", "target", "band", "value", "p", "p_adj", "significant")
TIME_EDGE_COLUMNS = ("source", "target", "band", "time", "value", "p", "p_adj", "significant")
"""Columns of the edge table of a time-resolved result: one row per pair, band and time point."""
_ENTITY_ORDER = ("sub", "ses", "task", "acq", "run")


class BandTestLike(Protocol):
    """What the writer reads of a significance test (``workflows.steps.test.BandTest``)."""

    band: str | None
    pvalues: Any
    adjusted: Any
    significant: Any
    test: str
    n_surrogates: int | None
    seed: int | None
    generator: dict[str, Any]
    observed_history: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ResultFiles:
    """Paths written by :func:`write_result`.

    Parameters
    ----------
    nc : Path
        The NetCDF file.
    json : Path
        The sidecar.
    edges : Path or None
        The long table, ``None`` when it was not requested.
    """

    nc: Path
    json: Path
    edges: Path | None


def derivative_root(out_dir: Path) -> Path:
    """Return the derivatives dataset root, ``out_dir/"dirconn"``."""
    return Path(out_dir) / PIPELINE_NAME


def unit_dir(root: Path, entities: Mapping[str, str], datatype: str) -> Path:
    """Return ``root/sub-XX[/ses-YY]/<datatype>``."""
    path = Path(root) / f"sub-{entities['sub']}"
    if entities.get("ses"):
        path = path / f"ses-{entities['ses']}"
    return path / datatype


def filename(entities: Mapping[str, str], *, desc: str, suffix: str, ext: str) -> str:
    """Return a file name with entities in the order ``sub ses task run``, then ``desc``.

    Parameters
    ----------
    entities : mapping of str to str
        Entity values without the key prefix (``{"sub": "02", "task": "rest"}``); absent or empty
        entities are skipped.
    desc : str
        Value of the ``desc`` entity.
    suffix, ext : str
        Suffix (``"conn"``) and extension with its dot (``".nc"``).
    """
    parts = [f"{k}-{entities[k]}" for k in _ENTITY_ORDER if entities.get(k)]
    parts.append(f"desc-{desc}")
    return "_".join(parts) + f"_{suffix}{ext}"


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(payload), encoding="utf-8")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` to a temporary file next to ``path`` and move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(_json_text(payload), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_dataset_description(
    root: Path, *, version: str, container: Mapping[str, str | None] | None
) -> None:
    """Write ``dataset_description.json`` of a derivatives dataset, replacing an existing one.

    Parameters
    ----------
    root : Path
        Dataset root; created when missing.
    version : str
        The ``dirconn`` version that generated the dataset.
    container : mapping or None
        Container description for ``GeneratedBy``; omitted when ``None``.
    """
    generated: dict[str, Any] = {"Name": PIPELINE_NAME, "Version": version, "CodeURL": CODE_URL}
    if container is not None:
        generated["Container"] = dict(container)
    _write_json(
        Path(root) / "dataset_description.json",
        {
            "Name": "dirconn derivatives",
            "BIDSVersion": BIDS_VERSION,
            "DatasetType": "derivative",
            "GeneratedBy": [generated],
            "Dirconn": {"DerivativesVersion": DERIVATIVES_VERSION},
        },
    )


def _plain(obj: Any) -> Any:
    """Convert numpy scalars and containers to strict JSON types."""
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_plain(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _is_directed(conn: Connectivity) -> bool:
    from dirconn.methods.base import method_info

    info = method_info(conn.provenance.method)
    if info is not None:
        return bool(info.directed)
    v = np.abs(conn.values)
    return not bool(np.allclose(v, np.swapaxes(v, 0, 1), equal_nan=True))


def _value_flags(conn: Connectivity) -> tuple[bool, bool]:
    """``(signed, antisymmetric)`` of the values a result writes to its edge table.

    Complex values are written as magnitudes, so both are false. A registered method answers from
    its :class:`~dirconn.methods.base.MethodInfo` (an antisymmetric measure is signed); for any
    other method they are inferred from the finite off-diagonal values (any negative value counts
    as signed).
    """
    from dirconn.methods.base import method_info

    values = np.asarray(conn.values)
    if np.iscomplexobj(values):
        return False, False
    info = method_info(conn.provenance.method)
    if info is not None:
        return bool(info.signed or info.antisymmetric), bool(info.antisymmetric)
    v = values.astype(float)
    off = ~np.eye(v.shape[0], v.shape[1], dtype=bool)[:, :, None, None]
    off = np.broadcast_to(off, v.shape)
    finite = off & np.isfinite(v)
    signed = bool(np.any(v[finite] < 0))
    mirrored = -np.swapaxes(v, 0, 1)
    antisymmetric = bool(
        signed
        and np.array_equal(np.isfinite(v) & off, np.isfinite(mirrored) & off)
        and np.allclose(v[finite], mirrored[finite])
    )
    return signed, antisymmetric


def _source_name(path: Path, bids_dir: Path) -> str:
    try:
        return Path(path).relative_to(bids_dir).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _statistics(tests: Sequence[BandTestLike]) -> list[dict[str, Any]]:
    return [
        _plain(
            {
                "Band": t.band or BROADBAND,
                "Test": t.test,
                "Generator": t.generator,
                "NSurrogates": t.n_surrogates,
                "Seed": t.seed,
                "PValueShape": list(np.shape(t.pvalues)),
                "ObservedHistory": list(t.observed_history),
            }
        )
        for t in tests
    ]


def _test_cell(test: BandTestLike, i: int, j: int, k: int | None) -> dict[str, Any]:
    """p, p_adj and significant of one cell; ``k`` is the time index of a time-resolved test."""
    index = (i, j) if k is None else (i, j, 0, k)
    return {
        "p": float(np.asarray(test.pvalues)[index]),
        "p_adj": float(np.asarray(test.adjusted)[index]),
        "significant": bool(np.asarray(test.significant)[index]),
    }


def _edge_rows(
    conn: Connectivity,
    bands: Mapping[str, Connectivity],
    tests: Sequence[BandTestLike],
) -> pd.DataFrame:
    by_band = {t.band or BROADBAND: t for t in tests}
    if bands:
        items = list(bands.items())
    elif conn.values.shape[2] == 1:
        items = [(BROADBAND, conn)]
    else:
        items = []
    timed = any(bc.values.shape[3] != 1 for _, bc in items)
    rows: list[dict[str, Any]] = []
    for name, bc in items:
        values = bc.values[:, :, 0, :]  # (source, target, time)
        if np.iscomplexobj(values):
            values = np.abs(values)  # complex measures are tabulated as magnitudes
        test = by_band.get(name)
        if timed and test is not None and np.shape(test.pvalues) != bc.values.shape:
            # The test was fitted on another time axis (block shuffling re-segments the record
            # into blocks), so its p-values belong to no time point of this result.
            test = None
        times = np.asarray(bc.times, dtype=float) if timed else [None]
        for i, s in enumerate(bc.source):
            for j, t in enumerate(bc.target):
                if i == j:
                    continue
                for k, time in enumerate(times):
                    row: dict[str, Any] = {"source": s, "target": t, "band": name}
                    if time is not None:
                        row["time"] = float(time)
                    row["value"] = float(values[i, j, k])
                    row.update({"p": None, "p_adj": None, "significant": None})
                    if test is not None:
                        row.update(_test_cell(test, i, j, k if timed else None))
                    rows.append(row)
    df = pd.DataFrame(rows, columns=list(TIME_EDGE_COLUMNS if timed else EDGE_COLUMNS))
    df["p"] = df["p"].astype("float64")
    df["p_adj"] = df["p_adj"].astype("float64")
    return df


def write_result(
    root: Path,
    entities: Mapping[str, str],
    datatype: str,
    *,
    desc: str,
    conn: Connectivity,
    bands: Mapping[str, Connectivity],
    tests: Sequence[BandTestLike],
    sources: Sequence[Path],
    bids_dir: Path,
    task_key: str,
    long_table: bool,
    node_kinds: Sequence[str] | None = None,
    sfreq: float | None = None,
    statistics_note: str | None = None,
    node_regions: Sequence[str | None] | None = None,
    node_hemispheres: Sequence[str | None] | None = None,
    design: Mapping[str, Any] | None = None,
) -> ResultFiles:
    """Write the NetCDF file, the (optional) long edge table and the sidecar of one result.

    Parameters
    ----------
    root : Path
        Derivatives dataset root (:func:`derivative_root`).
    entities : mapping of str to str
        BIDS entities of the unit (``sub``, optional ``ses``, ``task``, ``run``).
    datatype : str
        Datatype directory, for example ``"eeg"``.
    desc : str
        Estimator description, the ``desc`` entity.
    conn : Connectivity
        Full-spectrum result, stored as NetCDF.
    bands : mapping of str to Connectivity
        Band-reduced results (one frequency, one time); may be empty.
    tests : sequence of BandTestLike
        Significance tests, matched to bands by name (``None`` is ``"broadband"``).
    sources : sequence of Path
        Input files, recorded relative to ``bids_dir`` when possible.
    bids_dir : Path
        BIDS root the sources are relative to.
    task_key : str
        Key of the pipeline task, read back by :func:`result_task_key` for resuming.
    long_table : bool
        Whether to write ``_edges.tsv``. Real values keep their sign; complex values are written
        as magnitudes (``ValueIsMagnitude`` in the sidecar). The sidecar's ``Signed`` says whether
        the sign carries meaning (a direction or the sign of a coupling; an unsigned measure can
        still have small negative estimates) and ``Antisymmetric`` whether
        ``value(j, i) = -value(i, j)``. A result without bands is tabulated only when it
        has no frequency axis (otherwise the table has the header only). A time-resolved result
        gives one row per pair, band and time point, with a ``time`` column in seconds
        (`TIME_EDGE_COLUMNS`); its test columns are ``n/a`` when the test's p-values do not have
        the band's shape (``PValueShape`` in the sidecar), as after block shuffling, which fits
        the observed value on blocks of the record.
    node_kinds : sequence of str, optional
        Node kind of each entry of ``conn.source`` (``NodeKinds`` in the sidecar); omitted when
        ``None``.
    sfreq : float, optional
        Sampling rate in Hz of the series the result was estimated on (``SamplingFrequency``);
        omitted when ``None``.
    statistics_note : str, optional
        Why the result was not tested (``StatisticsNote``); omitted when ``None``.
    node_regions : sequence of str or None, optional
        Region label of each entry of ``conn.source`` (``NodeRegions`` in the sidecar), ``None``
        (JSON ``null``) for a node without one; omitted when ``None``.
    node_hemispheres : sequence of str or None, optional
        Hemisphere of each entry of ``conn.source`` (``NodeHemispheres`` in the sidecar), ``None``
        (JSON ``null``) for a node without one; omitted when ``None``.
    design : mapping, optional
        Design block of a result estimated on a pooled unit, written as given (``Design``);
        omitted when ``None``.

    Returns
    -------
    ResultFiles
        The written paths.

    Raises
    ------
    ValueError
        If ``node_kinds``, ``node_regions`` or ``node_hemispheres`` does not have one entry per
        node.

    Notes
    -----
    The sidecar is written last and atomically: it carries the task key that marks the task as
    done, so a run interrupted before it (or failing while writing the table) is redone.
    """
    per_node = {
        "node_kinds": node_kinds,
        "node_regions": node_regions,
        "node_hemispheres": node_hemispheres,
    }
    for name, entries in per_node.items():
        if entries is not None and len(entries) != len(conn.source):
            raise ValueError(f"{name} has {len(entries)} entries for {len(conn.source)} nodes.")
    directory = unit_dir(root, entities, datatype)
    directory.mkdir(parents=True, exist_ok=True)
    nc = directory / filename(entities, desc=desc, suffix="conn", ext=".nc")
    sidecar = directory / filename(entities, desc=desc, suffix="conn", ext=".json")
    edges = directory / filename(entities, desc=desc, suffix="edges", ext=".tsv")

    conn.to_netcdf(nc)
    if long_table:
        _edge_rows(conn, bands, tests).to_csv(edges, sep="\t", index=False, na_rep="n/a")

    prov = conn.provenance
    signed, antisymmetric = _value_flags(conn)
    directed = _is_directed(conn)
    if antisymmetric and directed:
        orientation = (
            "values[i, j] is the net flow from NodeLabels[i] to NodeLabels[j] "
            "(values[j, i] = -values[i, j])"
        )
    elif antisymmetric:
        orientation = (
            "values[i, j] is signed and values[j, i] = -values[i, j]; "
            "the sign does not give a direction"
        )
    else:
        orientation = "values[i, j] is the influence of NodeLabels[i] on NodeLabels[j]"
    meta: dict[str, Any] = {
        "Measure": prov.method,
        "Directed": directed,
        "Estimator": desc,
        "Parameters": prov.parameters,
        "NodeLabels": list(conn.source),
        "Description": f"{prov.method} connectivity; {orientation}.",
        "Sources": [_source_name(p, bids_dir) for p in sources],
        "TaskKey": task_key,
        "DirconnVersion": metadata.version("dirconn"),
        "DerivativesVersion": DERIVATIVES_VERSION,
        "Statistics": _statistics(tests),
    }
    meta["Bands"] = _band_limits(bands)
    meta["Signed"], meta["Antisymmetric"] = signed, antisymmetric
    if node_kinds is not None:
        meta["NodeKinds"] = list(node_kinds)
    if node_regions is not None:
        meta["NodeRegions"] = list(node_regions)
    if node_hemispheres is not None:
        meta["NodeHemispheres"] = list(node_hemispheres)
    if design is not None:
        meta["Design"] = design
    if sfreq is not None:
        meta["SamplingFrequency"] = float(sfreq)
    if statistics_note is not None:
        meta["StatisticsNote"] = statistics_note
    if np.iscomplexobj(conn.values):
        meta["ValueIsMagnitude"] = True
    _write_json_atomic(sidecar, _plain(meta))
    return ResultFiles(nc=nc, json=sidecar, edges=edges if long_table else None)


def _band_limits(bands: Mapping[str, Connectivity]) -> dict[str, list[float] | None]:
    """Band limits in Hz from the ``reduce_freq`` provenance step; ``None`` when not recorded."""
    limits: dict[str, list[float] | None] = {}
    for name, bc in bands.items():
        limits[name] = None
        for step in reversed(bc.provenance.history):
            if step.get("op") == "reduce_freq":
                lo, hi = step["band"]
                limits[name] = [float(lo), float(hi)]
                break
    return limits


def _exact_float_parsing() -> dict[str, str]:
    """``read_csv`` options that read floats back exactly as written.

    pandas before 3.1 parses floats with a fast routine that can miss the written value by about
    1e-16; ``float_precision="round_trip"`` is exact there. From 3.1 the default is exact and the
    option is deprecated.
    """
    major, minor = (int(part) for part in pd.__version__.split(".")[:2])
    return {} if (major, minor) >= (3, 1) else {"float_precision": "round_trip"}


def read_edges(path: Path) -> pd.DataFrame:
    """Read an ``_edges.tsv`` table; only ``n/a`` becomes NaN (``significant`` keeps booleans).

    ``source``, ``target`` and ``band`` are read as text, exactly as written: a label such as
    ``"1"`` stays a string and ``"NA"`` or ``"None"`` is not taken as missing. Values are read
    back exactly as written (the table holds the shortest repr of each float).

    Only ``n/a`` is a missing value, in every column. dirconn writes a missing number that way,
    but a foreign table that leaves a ``value``, ``p``, ``p_adj`` or ``time`` cell empty, or
    writes ``NaN`` there, gets a column of text instead of floats: that marker is read as a
    label. Write ``n/a`` for a missing number.
    """
    return pd.read_csv(
        path,
        sep="\t",
        na_values=["n/a"],
        keep_default_na=False,
        dtype={"source": str, "target": str, "band": str},
        **_exact_float_parsing(),
    )


def result_task_key(json_path: Path) -> str | None:
    """Return the ``TaskKey`` of a sidecar, or ``None`` if it is missing, unreadable or absent."""
    try:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    key = data.get("TaskKey") if isinstance(data, dict) else None
    return key if isinstance(key, str) else None
