"""A small participant output of a paired design, for the group-level tests.

`make_group_output` writes what ``dirconn-bids ... participant`` with a ``[design]`` section
leaves in ``OUTPUT_DIR/dirconn``, without running an estimator: ``dirconn.toml``,
``dataset_description.json``, one design record per subject and session
(`dirconn.workflows.participant.write_design_record` with real `DesignPlan` objects) and, per
condition and desc, one result (`dirconn.io.derivatives.write_result`) whose band values are given
by the test. Each result sidecar carries the ``Design`` block of the participant level, with the
record's real ``Sha256``.

The pooled units are named as with the default design of `CONFIG_TOML`: entities
``sub-XX[_ses-YY]_task-pooled_acq-<condition>``, data type ``meg``, plan label
``sub-XX[_ses-YY]_datatype-meg``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

from dirconn import Connectivity, Provenance
from dirconn.io.derivatives import (
    ResultFiles,
    derivative_root,
    filename,
    unit_dir,
    write_dataset_description,
    write_result,
)
from dirconn.methods.base import method_info
from dirconn.workflows.config import PipelineConfig, analysis_hash, dump_config
from dirconn.workflows.design import ConditionRecord, DesignPlan, MemberRecord
from dirconn.workflows.group_config import GroupConfig
from dirconn.workflows.participant import CONFIG_FILE, write_design_record

__all__ = [
    "BAND_LIMITS",
    "CONDITIONS",
    "CONFIG_TOML",
    "DATATYPE",
    "DEFAULT_DESCS",
    "HEMISPHERES",
    "NODES",
    "NODE_KINDS",
    "REGIONS",
    "SubjectSpec",
    "default_values",
    "group_config",
    "make_group_output",
    "pipeline_config",
    "plan_label",
    "result_files",
]

#: The design conditions of `CONFIG_TOML`.
CONDITIONS = ("MedOff", "MedOn")
#: Data type directory of every result.
DATATYPE = "meg"
#: Default nodes: two regions in two hemispheres. Hemispheres are `ChannelMeta` values
#: (``"lh"``, ``"rh"``, ``"mid"``, or ``None``), as the participant level writes them.
NODES = ("M1-L", "STN-L", "M1-R", "STN-R")
REGIONS = ("M1", "STN", "M1", "STN")
HEMISPHERES = ("lh", "lh", "rh", "rh")
#: The ``NodeKinds`` of the default nodes (``node_kinds="auto"``): STN is ``direct``.
NODE_KINDS = ("cortical", "direct", "cortical", "direct")
#: The descs `default_values` writes when a `SubjectSpec` gives no values.
DEFAULT_DESCS = ("ssgc", "ssgctr")
#: Band limits in Hz written to the sidecars' ``Bands``; other band names get ``null``.
BAND_LIMITS = {"alpha": (8.0, 12.0), "beta": (13.0, 30.0)}

#: The participant configuration written to ``dirconn.toml`` (`pipeline_config`).
CONFIG_TOML = """[estimation]
methods = ["gc", "ssgc"]
order = "bic"
order_max = 4

[controls]
time_reversal = true
time_reversal_methods = ["gc", "ssgc"]

[statistics]
test = "none"

[design]
condition_entity = "acq"
conditions = ["MedOff", "MedOn"]
combine_over = ["task", "run"]
combined_task_label = "pooled"
min_valid_seconds = 5
"""

_SFREQ = 250.0
_N_KEEP = 2500
_ORDER = 3


@dataclass(frozen=True)
class SubjectSpec:
    """What `make_group_output` writes for one subject.

    Parameters
    ----------
    values : mapping or None
        ``{(condition, desc): {band: (n, n) matrix}}``, the band values of each result;
        ``values[i, j]`` is the edge from ``nodes[i]`` to ``nodes[j]`` (the diagonal is not
        tabulated). One result is written per key. ``None`` writes `default_values` of
        `DEFAULT_DESCS` for `CONDITIONS`.
    nodes : tuple of str
        Node labels (``NodeLabels``).
    regions : tuple of str or None, or None
        ``NodeRegions``, one entry per node (an entry may be ``None``: a node without a
        region); ``None`` omits the field.
    hemispheres : tuple of str or None, or None
        ``NodeHemispheres``, one entry per node, each a `dirconn.data.channels.ChannelMeta`
        hemisphere: ``"lh"``, ``"rh"``, ``"mid"`` or ``None`` (no hemisphere). ``None`` omits
        the field.
    node_kinds : tuple of str, "auto" or None
        ``NodeKinds``, one of ``"sensor"``, ``"cortical"``, ``"direct"`` per node. ``"auto"``
        gives ``"direct"`` to a node of region ``STN`` and ``"cortical"`` to every other node
        (also one without a region); ``None`` omits the field.
    sessions : tuple of str or None
        Sessions: one design record (with one plan) and one set of results per entry; ``None``
        is a subject without sessions.
    skipped : str or None
        The plan's ``Skipped`` reason; a skipped plan gets its record but no result.
    conditions : tuple of str
        The plan's conditions (``Conditions[].Condition`` of the record).
    analysis_hash : str or None
        ``AnalysisHash`` of the record; ``None`` takes the hash of `pipeline_config`.
    """

    values: Mapping[tuple[str, str], Mapping[str, Any]] | None = None
    nodes: tuple[str, ...] = NODES
    regions: tuple[str | None, ...] | None = REGIONS
    hemispheres: tuple[str | None, ...] | None = HEMISPHERES
    node_kinds: tuple[str, ...] | Literal["auto"] | None = "auto"
    sessions: tuple[str | None, ...] = (None,)
    skipped: str | None = None
    conditions: tuple[str, ...] = CONDITIONS
    analysis_hash: str | None = None


def pipeline_config() -> PipelineConfig:
    """Return the participant configuration of `CONFIG_TOML`."""
    return PipelineConfig.model_validate(tomllib.loads(CONFIG_TOML))


def group_config(**fields: Any) -> GroupConfig:
    """Return a valid `GroupConfig`; ``fields`` replace the top-level keys of the default.

    The default has `CONDITIONS` and one family ``direction``: measure ``ssgc``, band ``beta``,
    M1 -> STN, ipsilateral, test ``MedOn-MedOff``, ``fdr_bh``, not exploratory.
    """
    data: dict[str, Any] = {
        "conditions": list(CONDITIONS),
        "family": [
            {
                "name": "direction",
                "measures": ["ssgc"],
                "band": "beta",
                "sources": ["M1"],
                "targets": ["STN"],
                "hemispheres": "ipsilateral",
                "tests": ["MedOn-MedOff"],
                "correction": "fdr_bh",
                "exploratory": False,
            }
        ],
    }
    data.update(fields)
    return GroupConfig.model_validate(data)


def default_values(
    descs: Sequence[str] = DEFAULT_DESCS,
    *,
    n_nodes: int = len(NODES),
    band: str = "beta",
    conditions: Sequence[str] = CONDITIONS,
    shift: float = 0.0,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Return deterministic band values for every (condition, desc).

    The base matrix is ``b[i, j] = 1 + i + 0.1 * j + shift + 0.5 * k`` with ``k`` the index of
    the condition in ``conditions``, diagonal 0. A desc whose registered method is antisymmetric
    (`dirconn.methods.base.method_info`, for example ``ssgctr``) gets ``b - b.T`` instead.
    """
    i, j = np.meshgrid(np.arange(n_nodes), np.arange(n_nodes), indexing="ij")
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for k, condition in enumerate(conditions):
        base = 1.0 + i + 0.1 * j + shift + 0.5 * k
        np.fill_diagonal(base, 0.0)
        for desc in descs:
            info = method_info(desc)
            matrix = base - base.T if info is not None and info.antisymmetric else base
            out[(condition, desc)] = {band: matrix.copy()}
    return out


def plan_label(participant: str, session: str | None = None) -> str:
    """Return the plan label ``sub-XX[_ses-YY]_datatype-meg`` (the sidecars' ``Design.Plan``)."""
    ses = f"_ses-{session}" if session else ""
    return f"sub-{participant}{ses}_datatype-{DATATYPE}"


def _entities(participant: str, session: str | None, condition: str) -> dict[str, str]:
    entities = {"sub": participant}
    if session:
        entities["ses"] = session
    entities.update({"task": "pooled", "acq": condition})
    return entities


def result_files(
    root: Path, participant: str, condition: str, desc: str, *, session: str | None = None
) -> ResultFiles:
    """Return the paths `make_group_output` writes for one result (they need not exist)."""
    entities = _entities(participant, session, condition)
    directory = unit_dir(root, entities, DATATYPE)
    return ResultFiles(
        nc=directory / filename(entities, desc=desc, suffix="conn", ext=".nc"),
        json=directory / filename(entities, desc=desc, suffix="conn", ext=".json"),
        edges=directory / filename(entities, desc=desc, suffix="edges", ext=".tsv"),
    )


def _plan(participant: str, session: str | None, spec: SubjectSpec) -> DesignPlan:
    conditions = []
    for condition in spec.conditions:
        entities = {"sub": participant, **({"ses": session} if session else {})}
        entities.update({"task": "rest", "acq": condition, "run": "1"})
        label = "_".join(f"{key}-{value}" for key, value in entities.items())
        member = MemberRecord(
            label=label,
            entities=entities,
            sha256=hashlib.sha256(label.encode()).hexdigest(),
            n_times=_N_KEEP,
            n_valid=_N_KEEP,
        )
        conditions.append(
            ConditionRecord(
                condition=condition,
                members=(member,),
                dropped=(),
                n_valid_before=_N_KEEP,
                n_valid_after=_N_KEEP,
                order=_ORDER,
            )
        )
    return DesignPlan(
        label=plan_label(participant, session),
        subject=participant,
        session=session,
        sfreq=_SFREQ,
        conditions=tuple(conditions),
        compatibility=None,
        n_keep=_N_KEEP,
        shared_order=_ORDER,
        criterion="bic",
        skipped=spec.skipped,
    )


def _band(matrix: Any, nodes: Sequence[str], desc: str, band: str) -> Connectivity:
    limits = BAND_LIMITS.get(band)
    history = () if limits is None else ({"op": "reduce_freq", "band": list(limits)},)
    prov = Provenance(method=desc, parameters={}, history=history)
    return Connectivity.from_array(
        np.asarray(matrix, dtype=float), source=list(nodes), provenance=prov
    )


def _node_kinds(spec: SubjectSpec) -> list[str] | None:
    if spec.node_kinds is None:
        return None
    if spec.node_kinds != "auto":
        return list(spec.node_kinds)
    regions = spec.regions if spec.regions is not None else (None,) * len(spec.nodes)
    return ["direct" if region == "STN" else "cortical" for region in regions]


def make_group_output(tmp: Path, *, subjects: Mapping[str, SubjectSpec]) -> Path:
    """Write a participant output of a paired design below ``tmp``.

    Parameters
    ----------
    tmp : Path
        Output directory (``OUTPUT_DIR``); the derivatives root is ``tmp/"dirconn"``.
    subjects : mapping of str to SubjectSpec
        One entry per participant label (without ``sub-``).

    Returns
    -------
    Path
        The derivatives root, ``tmp/"dirconn"``.
    """
    root = derivative_root(Path(tmp))
    root.mkdir(parents=True, exist_ok=True)
    cfg = pipeline_config()
    dump_config(cfg, root / CONFIG_FILE)
    write_dataset_description(root, version="0.0.0.test", container=None)
    design = cfg.design
    assert design is not None
    for participant, spec in subjects.items():
        values = default_values(n_nodes=len(spec.nodes)) if spec.values is None else spec.values
        for session in spec.sessions:
            plan = _plan(participant, session, spec)
            digest = analysis_hash(cfg) if spec.analysis_hash is None else spec.analysis_hash
            record, sha = write_design_record(root, [plan], digest)
            if spec.skipped is not None:
                continue
            for (condition, desc), by_band in values.items():
                bands = {name: _band(m, spec.nodes, desc, name) for name, m in by_band.items()}
                block = {
                    "Conditions": list(design.conditions),
                    "Condition": condition,
                    "Plan": plan.label,
                    "File": record.relative_to(root).as_posix(),
                    "Sha256": sha,
                    "SharedOrder": _ORDER,
                    "NKeep": _N_KEEP,
                }
                write_result(
                    root,
                    _entities(participant, session, condition),
                    DATATYPE,
                    desc=desc,
                    conn=next(iter(bands.values())),
                    bands=bands,
                    tests=[],
                    sources=[],
                    bids_dir=Path(tmp),
                    task_key=f"{plan.label}:{condition}:{desc}",
                    long_table=True,
                    sfreq=_SFREQ,
                    node_kinds=_node_kinds(spec),
                    node_regions=spec.regions,
                    node_hemispheres=spec.hemispheres,
                    design=block,
                )
    return root
