"""Planning of a paired design: pool the recordings of each condition, match them, share an order.

With a ``[design]`` section the recordings of a subject that differ only in ``combine_over`` and
the condition entity form one *group*. Within a group the recordings of each condition are
concatenated in discovery order into one analysis unit (a `PooledUnit`); both conditions are cut to
the same number of valid samples (the first ones are kept) and fitted with one model order, the
largest of the orders selected on each condition. Every decision is kept in a `DesignPlan`, which
the participant run writes as the design record.

Only a recording without the condition entity, or with a value outside ``design.conditions``, is
outside the design: it is listed in ``DesignResult.ignored`` and never prepared. A recording of a
design condition that cannot be pooled (for example an epoched one) skips its whole group with a
reason (``"incompatible: segmentation: ..."``); it is not ignored.

This module reads no BIDS data itself: the prepared series and the ``channels.tsv`` columns come
from callables, so the planning can be tested without files.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from dirconn.data.timeseries import TimeSeries
from dirconn.methods.mvar import OrderSelection
from dirconn.workflows.config import DesignConfig, PipelineConfig
from dirconn.workflows.inputs import InputUnit
from dirconn.workflows.steps.estimate import select_shared_order
from dirconn.workflows.steps.prepare import NoValidSamplesError

__all__ = [
    "ConditionRecord",
    "DesignPlan",
    "DesignPlanningError",
    "DesignResult",
    "MemberRecord",
    "PooledUnit",
    "keep_first_valid",
    "plan_design",
    "pooled_entities",
    "pooled_series",
    "read_channel_units",
]

_log = logging.getLogger("dirconn.workflows.design")

_ENTITY_ORDER = ("sub", "ses", "task", "acq", "run")
_NODE_FIELDS = ("name", "node_kind", "region", "hemisphere", "type")

ChannelUnits = tuple[tuple[str, str | None, str | None], ...]


def keep_first_valid(ts: TimeSeries, n_keep: int) -> TimeSeries:
    """Keep the first ``n_keep`` valid samples of a record and mark the later ones invalid.

    Parameters
    ----------
    ts : TimeSeries
        A continuous record (one trial).
    n_keep : int
        Number of valid samples to keep, counted in time order; at most the number of valid
        samples of ``ts``.

    Returns
    -------
    TimeSeries
        The same samples (nothing is cropped) with the valid samples after the ``n_keep``-th
        marked invalid through :meth:`TimeSeries.with_valid`, which renumbers the segments and
        adds a ``with_valid`` history step.

    Raises
    ------
    ValueError
        For epoched data, a negative ``n_keep`` or one larger than the number of valid samples.
    """
    if ts.segmentation != "continuous":
        raise ValueError("keep_first_valid needs continuous data (one record); these are epoched.")
    valid = np.ones((1, ts.n_times), dtype=bool) if ts.valid is None else np.asarray(ts.valid)
    idx = np.flatnonzero(valid[0])
    n_keep = int(n_keep)
    if n_keep < 0 or n_keep > idx.size:
        raise ValueError(
            f"n_keep must lie between 0 and the {idx.size} valid samples of the record, "
            f"got {n_keep}."
        )
    out = valid.copy()
    out[0, idx[n_keep:]] = False
    return ts.with_valid(out)


def read_channel_units(unit: InputUnit) -> ChannelUnits | None:
    """Read the ``name``, ``type`` and ``units`` columns of a unit's ``channels.tsv``.

    Parameters
    ----------
    unit : InputUnit
        The recording; its ``channels.tsv`` is the file of ``unit.files`` whose name ends in
        ``_channels.tsv``.

    Returns
    -------
    tuple of (str, str or None, str or None), or None
        One ``(name, type, units)`` per row, in file order; a missing ``type`` or ``units``
        column gives ``None``. ``None`` when the unit has no ``channels.tsv``.
    """
    tsv = next((f for f in unit.files if Path(f).name.endswith("_channels.tsv")), None)
    if tsv is None:
        return None
    # utf-8-sig: a byte order mark would otherwise become part of the first column name
    with Path(tsv).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return tuple((row["name"], row.get("type"), row.get("units")) for row in rows)


@dataclass(frozen=True)
class MemberRecord:
    """One recording of a condition, as it entered the concatenation.

    Parameters
    ----------
    label : str
        The recording's label (`InputUnit.label`).
    entities : dict of str to str
        Its entities (`InputUnit.entities`).
    sha256 : str
        Digest of its files.
    n_times : int or None
        Samples of the prepared record; ``None`` when the planning stopped before it was
        prepared.
    n_valid : int or None
        Valid samples of the prepared record; ``None`` as for ``n_times``.
    """

    label: str
    entities: dict[str, str]
    sha256: str
    n_times: int | None
    n_valid: int | None


@dataclass(frozen=True)
class ConditionRecord:
    """What the planning did with one condition of a group.

    Parameters
    ----------
    condition : str
        The condition value.
    members : tuple of MemberRecord
        The recordings concatenated, in discovery order. When the planning stopped before
        preparing (a missing condition, an error), every recording of the condition, without
        counts.
    dropped : tuple of dict
        Recordings left out, each ``{"label": ..., "reason": ...}``.
    n_valid_before : int or None
        Valid samples of all members together, before the cut; ``None`` when the members were
        not prepared.
    n_valid_after : int or None
        Valid samples after the cut (``n_keep``); ``None`` when the group was skipped first.
    order : int or None
        The order selected on this condition (or the fixed order of the configuration);
        ``None`` when the group was skipped first.
    """

    condition: str
    members: tuple[MemberRecord, ...]
    dropped: tuple[dict[str, str], ...]
    n_valid_before: int | None
    n_valid_after: int | None
    order: int | None


def _seconds(n: int | None, sfreq: float | None) -> float | None:
    return None if n is None or sfreq is None else n / sfreq


@dataclass(frozen=True)
class DesignPlan:
    """The planning of one group: a subject's recordings of both conditions.

    Parameters
    ----------
    label : str
        The group's entities in the order ``sub ses task acq run``, then ``datatype-<dt>``,
        for example ``sub-01_datatype-eeg``.
    subject : str
        Subject label.
    session : str or None
        Session label.
    sfreq : float or None
        Sampling rate of the prepared members; ``None`` when no member was prepared.
    conditions : tuple of ConditionRecord
        One record per condition, in the order of ``design.conditions``.
    compatibility : str or None
        ``None`` when the members are compatible, else what differs.
    n_keep : int or None
        Valid samples kept in each condition.
    shared_order : int or None
        The order both conditions are fitted with.
    criterion : str or None
        The criterion that selected the orders; ``None`` for a fixed order.
    skipped : str or None
        Why the group gives no analysis unit; ``None`` when it does. The reason starts with
        ``"missing condition "``, ``"incompatible: "``, ``"too little valid data: "`` or
        ``"error: "``.
    """

    label: str
    subject: str
    session: str | None
    sfreq: float | None
    conditions: tuple[ConditionRecord, ...]
    compatibility: str | None
    n_keep: int | None
    shared_order: int | None
    criterion: str | None
    skipped: str | None

    def shared_order_from(self) -> str | None:
        """Return the condition whose order selection is shared (R9): the first with that order."""
        if self.criterion is None or self.shared_order is None:
            return None
        return next((c.condition for c in self.conditions if c.order == self.shared_order), None)

    def to_dict(self) -> dict[str, Any]:
        """Return the plan as plain JSON types with CamelCase keys, for the design record.

        Every sample count comes with its duration in seconds (``count / sfreq``, not rounded;
        ``None`` when the sampling rate is unknown).
        """
        sfreq = self.sfreq
        conditions = []
        for record in self.conditions:
            members = [
                {
                    "Label": m.label,
                    "Entities": dict(m.entities),
                    "Sha256": m.sha256,
                    "NTimes": m.n_times,
                    "NTimesSeconds": _seconds(m.n_times, sfreq),
                    "NValid": m.n_valid,
                    "NValidSeconds": _seconds(m.n_valid, sfreq),
                }
                for m in record.members
            ]
            conditions.append(
                {
                    "Condition": record.condition,
                    "Members": members,
                    "Dropped": [
                        {"Label": d["label"], "Reason": d["reason"]} for d in record.dropped
                    ],
                    "NValidBefore": record.n_valid_before,
                    "NValidBeforeSeconds": _seconds(record.n_valid_before, sfreq),
                    "NValidAfter": record.n_valid_after,
                    "NValidAfterSeconds": _seconds(record.n_valid_after, sfreq),
                    "Order": record.order,
                }
            )
        return {
            "Label": self.label,
            "Subject": self.subject,
            "Session": self.session,
            "SamplingFrequency": sfreq,
            "Conditions": conditions,
            "Compatibility": self.compatibility,
            "NKeep": self.n_keep,
            "NKeepSeconds": _seconds(self.n_keep, sfreq),
            "SharedOrder": self.shared_order,
            "SharedOrderSelectionFrom": self.shared_order_from(),
            "Criterion": self.criterion,
            "Skipped": self.skipped,
        }


@dataclass(frozen=True)
class PooledUnit:
    """The analysis unit of one condition of a group: its recordings concatenated and cut.

    Parameters
    ----------
    subject, session : str, str or None
        Subject and session labels.
    condition : str
        The condition value.
    entities_ : dict of str to str
        Entities of the unit (`pooled_entities`), keyed ``sub ses task acq run``.
    members : tuple of InputUnit
        The recordings of this condition, in discovery order.
    datatype, level : str
        As in `InputUnit`.
    files : tuple of Path
        The files of all members.
    sha256 : str
        Digest over the condition and the ``sha256`` of every recording of the group, both
        conditions: a change of any recording changes ``n_keep`` and the shared order, so both
        units are recomputed, and the two units of a group still have different digests (and
        so different task keys).
    n_keep : int
        Valid samples kept.
    shared_order : int
        Model order of both conditions.
    selection : OrderSelection or None
        The order selection that gave ``shared_order`` (the first condition with that order);
        ``None`` for an order fixed in the configuration.
    design : dict
        The ``Design`` block of the result sidecars; filled once the design record is written.
    """

    subject: str
    session: str | None
    condition: str
    entities_: dict[str, str]
    members: tuple[InputUnit, ...]
    datatype: str
    level: str
    files: tuple[Path, ...]
    sha256: str
    n_keep: int
    shared_order: int
    selection: OrderSelection | None
    design: dict[str, Any] = field(default_factory=dict)

    def entities(self) -> dict[str, str]:
        """Entity values that are set, keyed ``sub``, ``ses``, ``task``, ``acq``, ``run``."""
        return dict(self.entities_)

    def label(self) -> str:
        """Return the identifier, e.g. ``sub-01_task-pooled_acq-MedOff``."""
        return "_".join(f"{key}-{value}" for key, value in self.entities_.items())


class DesignResult(NamedTuple):
    """Outcome of `plan_design`.

    Attributes
    ----------
    plans : list of DesignPlan
        One per group, skipped ones included, in order of their first recording.
    units : list of PooledUnit
        Two per planned group, in the order of ``design.conditions``.
    ignored : list of dict
        Recordings outside the design, each ``{"label": ..., "reason": ...}``.
    errors : tuple of (str, str)
        ``(plan label, traceback text)`` of every group skipped with an ``"error: "`` reason, in
        the order of ``plans``.
    """

    plans: list[DesignPlan]
    units: list[PooledUnit]
    ignored: list[dict[str, str]]
    errors: tuple[tuple[str, str], ...] = ()


class DesignPlanningError(RuntimeError):
    """The planning of a group failed under ``execution.fail_fast``.

    Raised from the original error (its ``__cause__``); the message is
    ``"design <label>: <type>: <message>"``.

    Parameters
    ----------
    plan : str
        Label of the group (`DesignPlan.label`).
    reason : str
        The skip reason the group would have had, ``"error: <type>: <message>"``.
    traceback : str
        Traceback text of the original error.
    ignored : list of dict
        The recordings outside the design (`DesignResult.ignored`).
    """

    def __init__(
        self, plan: str, reason: str, traceback: str, ignored: Sequence[Mapping[str, str]]
    ) -> None:
        super().__init__(f"design {plan}: {reason.removeprefix('error: ')}")
        self.plan = plan
        self.reason = reason
        self.traceback = traceback
        self.ignored = [dict(item) for item in ignored]


def _ordered(entities: Mapping[str, str]) -> dict[str, str]:
    return {key: entities[key] for key in _ENTITY_ORDER if entities.get(key)}


def pooled_entities(
    group: Mapping[str, str], design: DesignConfig, condition: str
) -> dict[str, str]:
    """Return the entities of the pooled unit of ``condition`` in a group.

    Parameters
    ----------
    group : mapping of str to str
        The group's entities (a recording's entities without the condition entity and
        ``combine_over``).
    design : DesignConfig
        The design.
    condition : str
        The condition value.

    Returns
    -------
    dict of str to str
        ``group`` plus ``{condition_entity: condition}``, plus ``task = combined_task_label`` when
        ``task`` is pooled, keyed in the order ``sub ses task acq run``.
    """
    entities = dict(group)
    entities[design.condition_entity] = condition
    if "task" in design.combine_over:
        entities["task"] = design.combined_task_label
    return _ordered(entities)


def _concatenate(members: Sequence[InputUnit], series: Sequence[TimeSeries]) -> TimeSeries:
    return TimeSeries.concatenate(list(series), sources=[m.entities() for m in members])


def pooled_series(unit: PooledUnit, prepared: Callable[[InputUnit], TimeSeries]) -> TimeSeries:
    """Build the series of a pooled unit: its members concatenated and cut to ``n_keep``.

    Parameters
    ----------
    unit : PooledUnit
        The unit.
    prepared : callable
        Returns the prepared series of a recording.

    Returns
    -------
    TimeSeries
        The members in discovery order (:meth:`TimeSeries.concatenate`, with each member's
        entities in its history entry), with the valid samples after the first ``n_keep``
        marked invalid (`keep_first_valid`).
    """
    concat = _concatenate(unit.members, [prepared(m) for m in unit.members])
    return keep_first_valid(concat, unit.n_keep)


def _n_valid(ts: TimeSeries) -> int:
    return int(ts.mask_summary()["n_valid"])


def _check_compatibility(
    members: Sequence[tuple[InputUnit, TimeSeries]],
    channel_units: Callable[[InputUnit], ChannelUnits | None],
) -> str | None:
    """Return what differs between the members (the first is the reference), or ``None``."""
    for unit, ts in members:
        if ts.segmentation != "continuous":
            return f"segmentation: {unit.label()} is {ts.segmentation}; members must be continuous"
    ref_unit, ref = members[0]
    ref_label = ref_unit.label()
    for unit, ts in members[1:]:
        if ts.sfreq != ref.sfreq:
            return (
                f"sfreq {ts.sfreq:g} Hz in {unit.label()} differs from {ref.sfreq:g} Hz in "
                f"{ref_label}"
            )
    for unit, ts in members[1:]:
        if ts.n_channels != ref.n_channels:
            return (
                f"number of nodes {ts.n_channels} in {unit.label()} differs from "
                f"{ref.n_channels} in {ref_label}"
            )
    for unit, ts in members[1:]:
        for i, (a, b) in enumerate(zip(ref.channels, ts.channels, strict=True)):
            for name in _NODE_FIELDS:
                if getattr(a, name) != getattr(b, name):
                    return (
                        f"node {i} {name} {getattr(b, name)!r} in {unit.label()} differs from "
                        f"{getattr(a, name)!r} in {ref_label}"
                    )
    tables = []
    for unit, _ in members:
        rows = channel_units(unit)
        if rows is not None:
            tables.append((unit.label(), {name: (kind, units) for name, kind, units in rows}))
    for column, position in (("units", 1), ("type", 0)):
        for label, table in tables[1:]:
            first_label, first = tables[0]
            for node in ref.names:
                want = first.get(node, (None, None))[position]
                got = table.get(node, (None, None))[position]
                if want != got:
                    return (
                        f"channels.tsv {column} of {node!r}: {got!r} in {label} differs from "
                        f"{want!r} in {first_label}"
                    )
    return None


def _unit_digest(condition: str, group_units: Sequence[InputUnit]) -> str:
    """Digest of one condition's pooled unit over every recording of its group."""
    material = condition + "\x1f" + "".join(u.sha256 for u in group_units)
    return hashlib.sha256(material.encode()).hexdigest()


def _unprepared_records(
    members: Sequence[InputUnit], design: DesignConfig
) -> tuple[ConditionRecord, ...]:
    """Return the records of a group whose planning stopped before preparing its members."""
    entity = design.condition_entity
    return tuple(
        ConditionRecord(
            condition=c,
            members=tuple(
                MemberRecord(
                    label=u.label(),
                    entities=u.entities(),
                    sha256=u.sha256,
                    n_times=None,
                    n_valid=None,
                )
                for u in members
                if u.entities()[entity] == c
            ),
            dropped=(),
            n_valid_before=None,
            n_valid_after=None,
            order=None,
        )
        for c in design.conditions
    )


def plan_design(
    units: Sequence[InputUnit],
    cfg: PipelineConfig,
    prepared: Callable[[InputUnit], TimeSeries],
    channel_units: Callable[[InputUnit], ChannelUnits | None] = read_channel_units,
) -> DesignResult:
    """Group the recordings by the design and plan one pooled unit per condition and group.

    A group is a subject's recordings that agree in every entity except the condition entity
    and ``combine_over``, and in datatype and level. Per group, in the main process:

    1. every member is prepared (``prepared``); a member without valid samples
       (`NoValidSamplesError`) is dropped, any other error skips the group, its traceback kept in
       ``DesignResult.errors`` (with ``execution.fail_fast`` the planning stops with a
       `DesignPlanningError` instead);
    2. all members of both conditions must be compatible (continuous, same sampling rate,
       nodes and ``channels.tsv`` units and types);
    3. the members of each condition are concatenated in discovery order;
    4. ``n_keep`` is the smaller number of valid samples of the two conditions; a group with
       ``n_keep < min_valid_seconds * sfreq`` is skipped;
    5. each condition keeps its first ``n_keep`` valid samples (`keep_first_valid`);
    6. the order is selected on each condition (`select_shared_order`); the shared order is the
       largest. A fixed ``estimation.order`` is used as is.

    Parameters
    ----------
    units : sequence of InputUnit
        The discovered recordings, in discovery order.
    cfg : PipelineConfig
        Must have a ``design`` section.
    prepared : callable
        Returns the prepared series of a recording.
    channel_units : callable, optional
        Returns the ``channels.tsv`` columns of a recording (`read_channel_units`).

    Returns
    -------
    DesignResult
        The plans of all groups, the pooled units of the planned ones and the recordings
        outside the design.

    Raises
    ------
    ValueError
        If ``cfg.design`` is ``None``.
    DesignPlanningError
        With ``execution.fail_fast``, raised from the error of a member's preparation or of the
        planning of a group; it names the group.
    """
    design = cfg.design
    if design is None:
        raise ValueError("plan_design needs a [design] section in the configuration.")
    entity = design.condition_entity
    pooled_away = {entity, *design.combine_over}

    ignored: list[dict[str, str]] = []
    groups: dict[tuple[tuple[tuple[str, str], ...], str, str], list[InputUnit]] = {}
    for unit in units:
        entities = unit.entities()
        value = entities.get(entity)
        reason = None
        if value is None:
            reason = f"no {entity} entity"
        elif value not in design.conditions:
            reason = f"{entity} {value!r} not in design.conditions"
        if reason is not None:
            ignored.append({"label": unit.label(), "reason": reason})
            _log.warning("design: ignoring %s: %s", unit.label(), reason)
            continue
        key_entities = tuple((k, v) for k, v in entities.items() if k not in pooled_away)
        groups.setdefault((key_entities, unit.datatype, unit.level), []).append(unit)

    plans: list[DesignPlan] = []
    pooled: list[PooledUnit] = []
    errors: list[tuple[str, str]] = []
    for (key_entities, datatype, _level), members in groups.items():
        group = dict(key_entities)
        label = "_".join(
            [f"{k}-{v}" for k, v in _ordered(group).items()] + [f"datatype-{datatype}"]
        )
        try:
            plan, made = _plan_group(label, group, members, cfg, design, prepared, channel_units)
        except Exception as exc:
            reason = f"error: {type(exc).__name__}: {exc}"
            text = traceback.format_exc()
            if cfg.execution.fail_fast:
                raise DesignPlanningError(label, reason, text, ignored) from exc
            errors.append((label, text))
            _log.warning("design %s skipped: %s", label, reason, exc_info=True)
            plan = DesignPlan(
                label=label,
                subject=group["sub"],
                session=group.get("ses"),
                sfreq=None,
                conditions=_unprepared_records(members, design),
                compatibility=None,
                n_keep=None,
                shared_order=None,
                criterion=None,
                skipped=reason,
            )
            made = []
        if plan.skipped is not None and not plan.skipped.startswith("error: "):
            _log.warning("design %s skipped: %s", label, plan.skipped)
        elif plan.skipped is None:
            _log.info(
                "design %s planned: n_keep %d (%.1f s), shared order %d",
                label,
                plan.n_keep,
                _seconds(plan.n_keep, plan.sfreq),
                plan.shared_order,
            )
        plans.append(plan)
        pooled.extend(made)
    return DesignResult(plans=plans, units=pooled, ignored=ignored, errors=tuple(errors))


def _plan_group(
    label: str,
    group: Mapping[str, str],
    members: Sequence[InputUnit],
    cfg: PipelineConfig,
    design: DesignConfig,
    prepared: Callable[[InputUnit], TimeSeries],
    channel_units: Callable[[InputUnit], ChannelUnits | None],
) -> tuple[DesignPlan, list[PooledUnit]]:
    """Plan one group; errors other than a member without valid samples propagate."""
    entity = design.condition_entity
    by_condition = {c: [m for m in members if m.entities()[entity] == c] for c in design.conditions}
    criterion = cfg.estimation.order if isinstance(cfg.estimation.order, str) else None

    def skip(
        reason: str,
        sfreq: float | None = None,
        records: tuple[ConditionRecord, ...] = (),
        compatibility: str | None = None,
    ) -> tuple[DesignPlan, list[PooledUnit]]:
        plan = DesignPlan(
            label=label,
            subject=group["sub"],
            session=group.get("ses"),
            sfreq=sfreq,
            conditions=records,
            compatibility=compatibility,
            n_keep=None,
            shared_order=None,
            criterion=criterion,
            skipped=reason,
        )
        return plan, []

    for condition, found in by_condition.items():
        if not found:
            return skip(
                f"missing condition {condition}", records=_unprepared_records(members, design)
            )

    ready: list[tuple[InputUnit, TimeSeries]] = []  # discovery order, both conditions
    kept: dict[str, list[tuple[InputUnit, TimeSeries]]] = {c: [] for c in design.conditions}
    dropped: dict[str, list[dict[str, str]]] = {c: [] for c in design.conditions}
    for unit in members:
        condition = unit.entities()[entity]
        try:
            ts = prepared(unit)
        except NoValidSamplesError as exc:
            reason = f"NoValidSamplesError: {exc}"
            dropped[condition].append({"label": unit.label(), "reason": reason})
            _log.warning("design %s: dropping %s: %s", label, unit.label(), reason)
            continue
        ready.append((unit, ts))
        kept[condition].append((unit, ts))

    def records(
        n_after: int | None = None, orders: Mapping[str, int] | None = None
    ) -> tuple[ConditionRecord, ...]:
        out = []
        for c in design.conditions:
            member_records = tuple(
                MemberRecord(
                    label=u.label(),
                    entities=u.entities(),
                    sha256=u.sha256,
                    n_times=ts.n_times,
                    n_valid=_n_valid(ts),
                )
                for u, ts in kept[c]
            )
            out.append(
                ConditionRecord(
                    condition=c,
                    members=member_records,
                    dropped=tuple(dropped[c]),
                    n_valid_before=sum(_n_valid(ts) for _, ts in kept[c]),
                    n_valid_after=n_after,
                    order=None if orders is None else orders[c],
                )
            )
        return tuple(out)

    for condition in design.conditions:
        if not kept[condition]:
            first_sfreq = ready[0][1].sfreq if ready else None
            return skip(f"missing condition {condition}", first_sfreq, records())

    sfreq = ready[0][1].sfreq
    compatibility = _check_compatibility(ready, channel_units)
    if compatibility is not None:
        return skip(f"incompatible: {compatibility}", sfreq, records(), compatibility)

    concat = {
        c: _concatenate([u for u, _ in kept[c]], [ts for _, ts in kept[c]])
        for c in design.conditions
    }
    n_keep = min(_n_valid(ts) for ts in concat.values())
    if n_keep < design.min_valid_seconds * sfreq:
        # floored, so a group just below the minimum never reads "60.0 s < 60 s"
        have = math.floor(n_keep / sfreq * 10) / 10
        reason = f"too little valid data: {have:.1f} s < {design.min_valid_seconds:g} s"
        return skip(reason, sfreq, records())

    cut = {c: keep_first_valid(ts, n_keep) for c, ts in concat.items()}
    selections: dict[str, OrderSelection | None] = {}
    orders: dict[str, int] = {}
    for c, ts in cut.items():
        selection = select_shared_order(ts, cfg.estimation)
        selections[c] = selection
        orders[c] = int(cfg.estimation.order) if selection is None else int(selection.order)
    shared_order = max(orders.values())
    chosen = next(c for c in design.conditions if orders[c] == shared_order)
    selection = selections[chosen]

    plan = DesignPlan(
        label=label,
        subject=group["sub"],
        session=group.get("ses"),
        sfreq=sfreq,
        conditions=records(n_keep, orders),
        compatibility=None,
        n_keep=n_keep,
        shared_order=shared_order,
        criterion=criterion,
        skipped=None,
    )
    group_units = [u for c in design.conditions for u in by_condition[c]]
    units = [
        PooledUnit(
            subject=group["sub"],
            session=group.get("ses"),
            condition=c,
            entities_=pooled_entities(group, design, c),
            members=tuple(u for u, _ in kept[c]),
            datatype=members[0].datatype,
            level=members[0].level,
            files=tuple(f for u, _ in kept[c] for f in u.files),
            sha256=_unit_digest(c, group_units),
            n_keep=n_keep,
            shared_order=shared_order,
            selection=selection,
        )
        for c in design.conditions
    ]
    return plan, units
