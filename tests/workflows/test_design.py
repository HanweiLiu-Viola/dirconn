"""Design planning of paired conditions (``dirconn.workflows.design``), without BIDS files."""

from __future__ import annotations

import codecs
import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from dirconn import TimeSeries
from dirconn.data.channels import ChannelMeta
from dirconn.workflows.config import (
    DesignConfig,
    EstimationConfig,
    ExecutionConfig,
    PipelineConfig,
)
from dirconn.workflows.design import (
    DesignPlan,
    DesignPlanningError,
    PooledUnit,
    keep_first_valid,
    plan_design,
    pooled_entities,
    pooled_series,
    read_channel_units,
)
from dirconn.workflows.inputs import InputUnit
from dirconn.workflows.participant import plan_tasks
from dirconn.workflows.steps.prepare import NoValidSamplesError

SF = 256.0
OFF, ON = "MedOff", "MedOn"
CHANNELS = (
    ChannelMeta("STN-L", type="dbs", node_kind="direct", region="STN", hemisphere="lh"),
    ChannelMeta("M1-L", type="misc", node_kind="cortical", region="precentral", hemisphere="lh"),
)
UNITS_OK = (("STN-L", "dbs", "V"), ("M1-L", "misc", "V"))


def truncate_valid(valid: np.ndarray, n_keep: int) -> np.ndarray:
    """Hand reference (02_connectivity.py): keep the first n_keep valid samples."""
    out = valid.copy()
    idx = np.flatnonzero(valid)
    out[idx[n_keep:]] = False
    return out


def make_unit(
    acq: str | None = OFF,
    *,
    sub: str = "01",
    ses: str | None = None,
    task: str = "rest",
    run: str | None = "1",
    sha: str | None = None,
) -> InputUnit:
    bare = InputUnit(
        subject=sub,
        session=ses,
        task=task,
        run=run,
        datatype="eeg",
        level="roi",
        root=Path("/fake"),
        files=(),
        sha256="",
        acquisition=acq,
    )
    label = bare.label()
    files = (
        Path(f"/fake/sub-{sub}/{label}_eeg.fif"),
        Path(f"/fake/sub-{sub}/{label}_channels.tsv"),
    )
    return dataclasses.replace(bare, files=files, sha256=sha or f"sha-{label}")


def series(
    n_valid: int,
    *,
    seed: int = 0,
    sfreq: float = SF,
    channels: tuple[ChannelMeta, ...] = CHANNELS,
    gap: int = 512,
) -> TimeSeries:
    """White noise with ``n_valid`` valid samples and one invalid gap of ``gap`` samples."""
    rng = np.random.default_rng(seed)
    n = n_valid + gap
    valid = np.ones(n, dtype=bool)
    start = n_valid // 3
    valid[start : start + gap] = False
    return TimeSeries.from_array(
        rng.standard_normal((len(channels), n)), sfreq, channels=channels, valid=valid
    )


def ar3(seconds: float, *, seed: int) -> TimeSeries:
    """A strong bivariate AR(3) process (a lag-3 drive from node 0 to node 1)."""
    rng = np.random.default_rng(seed)
    burn = 500
    n = int(seconds * SF) + burn
    a1 = np.array([[0.5, 0.0], [0.0, 0.4]])
    a2 = np.array([[-0.3, 0.0], [0.0, -0.2]])
    a3 = np.array([[0.4, 0.0], [0.6, 0.3]])
    e = rng.standard_normal((2, n))
    x = np.zeros((2, n))
    for t in range(3, n):
        x[:, t] = a1 @ x[:, t - 1] + a2 @ x[:, t - 2] + a3 @ x[:, t - 3] + e[:, t]
    return TimeSeries.from_array(x[:, burn:], SF, channels=CHANNELS)


def lookup(table: dict[str, object], calls: list[str] | None = None):
    """A ``prepared`` callable that reads a table keyed by unit label (exceptions are raised)."""

    def prepared(unit: InputUnit) -> TimeSeries:
        if calls is not None:
            calls.append(unit.label())
        value = table[unit.label()]
        if isinstance(value, BaseException):
            raise value
        assert isinstance(value, TimeSeries)
        return value

    return prepared


def same_units(unit: InputUnit):
    return UNITS_OK


def config(
    *, order: int | str = "bic", fail_fast: bool = False, **design: object
) -> PipelineConfig:
    return PipelineConfig(
        design=DesignConfig(conditions=(OFF, ON), **design),  # type: ignore[arg-type]
        estimation=EstimationConfig(order=order, order_max=8),  # type: ignore[arg-type]
        execution=ExecutionConfig(fail_fast=fail_fast),
    )


def pair(n_off: int = int(70 * SF), n_on: int = int(70 * SF), **unit_kw: str):
    """One OFF and one ON unit of a subject, with their table entries."""
    off, on = make_unit(OFF, **unit_kw), make_unit(ON, **unit_kw)
    return [off, on], {off.label(): series(n_off, seed=1), on.label(): series(n_on, seed=2)}


def the_unit(result, condition: str, sub: str = "01") -> PooledUnit:
    (unit,) = [u for u in result.units if u.condition == condition and u.subject == sub]
    return unit


def test_keep_first_valid_matches_the_hand_truncation():
    rng = np.random.default_rng(0)
    n = 3000
    cuts = np.sort(rng.choice(np.arange(100, n - 100, 10), size=6, replace=False))
    valid = np.zeros(n, dtype=bool)
    segments = np.full(n, -1, dtype=np.int64)
    for seg_id, (a, b) in zip((4, 9, 17), zip(cuts[::2], cuts[1::2], strict=True), strict=True):
        valid[a:b] = True
        segments[a:b] = seg_id
    ts = TimeSeries(
        data=rng.standard_normal((1, 2, n)),
        sfreq=SF,
        channels=CHANNELS,
        segmentation="continuous",
        segments=segments[None],
    )
    n_valid = int(valid.sum())
    first_len = int(cuts[1] - cuts[0])
    n_keep = first_len + int(rng.integers(1, cuts[3] - cuts[2]))  # cut inside segment 2

    out = keep_first_valid(ts, n_keep)

    expected = truncate_valid(valid, n_keep)
    assert np.array_equal(np.asarray(out.valid)[0], expected)
    assert np.array_equal(out.data, ts.data)
    assert out.segments is not None
    assert np.array_equal(out.segments[0] >= 0, expected)
    assert np.array_equal(np.unique(out.segments[out.segments >= 0]), [0, 1])
    assert out.history[-1]["step"] == "with_valid"
    assert out.history[-1]["n_invalidated"] == n_valid - n_keep
    assert np.array_equal(np.asarray(keep_first_valid(ts, n_valid).valid)[0], valid)
    with pytest.raises(ValueError, match="n_keep"):
        keep_first_valid(ts, n_valid + 1)
    epoched = TimeSeries.from_array(
        np.zeros((2, 2, 100)), SF, channels=CHANNELS, segmentation="epoched"
    )
    with pytest.raises(ValueError, match="continuous"):
        keep_first_valid(epoched, 10)


def test_n_keep_is_the_smaller_condition_and_keeps_the_first_samples():
    units = [make_unit(OFF, run="1"), make_unit(OFF, run="2"), make_unit(ON, run="1")]
    table = {
        units[0].label(): series(int(70 * SF), seed=1),
        units[1].label(): series(int(50 * SF), seed=2),
        units[2].label(): series(int(90 * SF), seed=3),
    }
    result = plan_design(units, config(), lookup(table), channel_units=same_units)

    (plan,) = result.plans
    assert plan.skipped is None
    assert plan.n_keep == 90 * 256
    off, on = plan.conditions
    assert (off.condition, on.condition) == (OFF, ON)
    assert off.n_valid_before == 120 * 256
    assert on.n_valid_before == 90 * 256
    assert off.n_valid_after == on.n_valid_after == 90 * 256
    assert [m.label for m in off.members] == [units[0].label(), units[1].label()]

    pooled_off = the_unit(result, OFF)
    assert pooled_off.n_keep == 90 * 256
    ts = pooled_series(pooled_off, lookup(table))
    concat = TimeSeries.concatenate([table[units[0].label()], table[units[1].label()]])
    expected = truncate_valid(np.asarray(concat.valid)[0], 90 * 256)
    assert np.array_equal(np.asarray(ts.valid)[0], expected)
    assert np.array_equal(ts.data, concat.data)


def test_shared_order_is_the_max_of_the_conditions():
    off, on = make_unit(OFF), make_unit(ON)
    table = {off.label(): series(int(90 * SF), seed=4, gap=0), on.label(): ar3(90, seed=5)}
    result = plan_design([off, on], config(), lookup(table), channel_units=same_units)

    (plan,) = result.plans
    assert plan.skipped is None
    orders = {c.condition: c.order for c in plan.conditions}
    print(f"BIC orders: {orders}")  # recorded in the task report
    assert orders[OFF] != orders[ON]
    assert plan.shared_order == max(orders.values())
    assert plan.criterion == "bic"
    for condition in (OFF, ON):
        pooled = the_unit(result, condition)
        assert pooled.shared_order == plan.shared_order
        assert pooled.selection is not None
        assert pooled.selection.order == plan.shared_order


def test_order_fixed_in_the_config_is_used_as_is():
    units, table = pair()
    result = plan_design(units, config(order=4), lookup(table), channel_units=same_units)

    (plan,) = result.plans
    assert plan.shared_order == 4
    assert plan.criterion is None
    assert [c.order for c in plan.conditions] == [4, 4]
    for condition in (OFF, ON):
        pooled = the_unit(result, condition)
        assert pooled.shared_order == 4
        assert pooled.selection is None


def test_too_little_valid_data_skips_the_subject():
    units, table = pair(n_on=int(59.9 * 256))
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    (plan,) = result.plans
    assert plan.skipped is not None
    assert plan.skipped.startswith("too little valid data")
    assert plan.skipped == "too little valid data: 59.8 s < 60 s"  # 59.898 s, floored
    assert result.units == []

    # just below the minimum: the seconds are floored, never rounded up to the minimum
    units, table = pair(n_on=int(59.96 * 256))
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    (plan,) = result.plans
    assert plan.skipped == "too little valid data: 59.9 s < 60 s"

    units, table = pair(n_on=60 * 256)
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    (plan,) = result.plans
    assert plan.skipped is None
    assert plan.n_keep == 60 * 256
    assert len(result.units) == 2


def _other_region() -> tuple[ChannelMeta, ...]:
    return (CHANNELS[0], dataclasses.replace(CHANNELS[1], region="postcentral"))


@pytest.mark.parametrize(
    ("case", "prefix"),
    [
        ("sfreq", "incompatible: sfreq"),
        ("region", "incompatible: node 1 region"),
        ("units", "incompatible: channels.tsv units"),
        ("type", "incompatible: channels.tsv type"),
        ("epoched", "incompatible: segmentation"),
    ],
)
def test_incompatible_members_skip_the_subject(case, prefix):
    units, table = pair()
    on = units[1]
    n = int(70 * SF)
    if case == "sfreq":
        table[on.label()] = series(n, seed=2, sfreq=250.0)
    elif case == "region":
        table[on.label()] = series(n, seed=2, channels=_other_region())
    elif case == "epoched":
        table[on.label()] = TimeSeries.from_array(
            np.zeros((3, 2, 256)), SF, channels=CHANNELS, segmentation="epoched"
        )

    def channel_units(unit: InputUnit):
        if unit != on:
            return UNITS_OK
        if case == "units":
            return (("STN-L", "dbs", "uV"), ("M1-L", "misc", "V"))
        if case == "type":
            return (("STN-L", "dbs", "V"), ("M1-L", "eeg", "V"))
        return UNITS_OK

    result = plan_design(units, config(), lookup(table), channel_units=channel_units)

    (plan,) = result.plans
    assert plan.skipped is not None
    assert plan.skipped.startswith(prefix), plan.skipped
    assert plan.compatibility is not None
    assert plan.skipped == f"incompatible: {plan.compatibility}"
    assert result.units == []


def test_member_without_valid_samples_is_dropped():
    units = [make_unit(OFF, run="1"), make_unit(OFF, run="2"), make_unit(ON, run="1")]
    table: dict[str, object] = {
        units[0].label(): series(int(70 * SF), seed=1),
        units[1].label(): NoValidSamplesError("crop_to_valid: no valid sample."),
        units[2].label(): series(int(70 * SF), seed=3),
    }
    result = plan_design(units, config(), lookup(table), channel_units=same_units)

    (plan,) = result.plans
    assert plan.skipped is None
    off = plan.conditions[0]
    assert [m.label for m in off.members] == [units[0].label()]
    assert len(off.dropped) == 1
    assert off.dropped[0]["label"] == units[1].label()
    assert "no valid sample" in off.dropped[0]["reason"]
    assert [m.label() for m in the_unit(result, OFF).members] == [units[0].label()]

    table[units[2].label()] = NoValidSamplesError("crop_to_valid: no valid sample.")
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    (plan,) = result.plans
    assert plan.skipped == "missing condition MedOn"
    assert result.units == []


def test_a_failing_member_skips_only_its_subject(caplog):
    units1, table = pair(sub="01")
    units2, table2 = pair(sub="02")
    table.update(table2)
    table[units1[0].label()] = RuntimeError("boom")
    units = units1 + units2

    with caplog.at_level(logging.WARNING, logger="dirconn.workflows.design"):
        result = plan_design(units, config(), lookup(table), channel_units=same_units)

    by_subject = {p.subject: p for p in result.plans}
    assert by_subject["01"].skipped == "error: RuntimeError: boom"
    assert by_subject["02"].skipped is None
    assert {u.subject for u in result.units} == {"02"}
    assert any("boom" in r.getMessage() for r in caplog.records)

    # the record of the failed group still names the recordings involved, without counts
    data = by_subject["01"].to_dict()
    json.dumps(data, sort_keys=True, allow_nan=False)
    assert [c["Condition"] for c in data["Conditions"]] == [OFF, ON]
    for cond, member in zip(data["Conditions"], units1, strict=True):
        (record,) = cond["Members"]
        assert record["Label"] == member.label()
        assert record["Sha256"] == member.sha256
        assert record["NTimes"] is None
        assert record["NValid"] is None
        assert cond["NValidBefore"] is None

    # the traceback is kept for the crash file of the participant run
    ((label, text),) = result.errors
    assert label == by_subject["01"].label
    assert "Traceback" in text and "RuntimeError: boom" in text

    with pytest.raises(DesignPlanningError, match="boom") as raised:
        plan_design(units, config(fail_fast=True), lookup(table), channel_units=same_units)
    assert raised.value.plan == by_subject["01"].label
    assert raised.value.reason == "error: RuntimeError: boom"
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_units_outside_the_design_are_ignored(caplog):
    units, table = pair()
    no_acq = make_unit(None, run="2")
    other = make_unit("MedX", run="1")
    epoched = make_unit("MedY", run="1")
    table[no_acq.label()] = series(int(70 * SF), seed=7)
    table[other.label()] = series(int(70 * SF), seed=8)
    table[epoched.label()] = TimeSeries.from_array(
        np.zeros((3, 2, 256)), SF, channels=CHANNELS, segmentation="epoched"
    )
    calls: list[str] = []

    with caplog.at_level(logging.WARNING, logger="dirconn.workflows.design"):
        result = plan_design(
            [*units, no_acq, other, epoched],
            config(),
            lookup(table, calls),
            channel_units=same_units,
        )

    assert result.ignored == [
        {"label": no_acq.label(), "reason": "no acq entity"},
        {"label": other.label(), "reason": "acq 'MedX' not in design.conditions"},
        {"label": epoched.label(), "reason": "acq 'MedY' not in design.conditions"},
    ]
    assert sorted(calls) == sorted(u.label() for u in units)
    (plan,) = result.plans
    assert plan.skipped is None
    assert len(result.units) == 2
    assert sum(r.levelno == logging.WARNING for r in caplog.records) >= 3


def test_pooled_entities_and_label():
    design = DesignConfig(conditions=(OFF, ON))
    entities = pooled_entities({"sub": "01"}, design, OFF)
    assert entities == {"sub": "01", "task": "pooled", "acq": "MedOff"}
    assert list(entities) == ["sub", "task", "acq"]

    units, table = pair()
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    assert result.plans[0].label == "sub-01_datatype-eeg"
    assert the_unit(result, OFF).label() == "sub-01_task-pooled_acq-MedOff"
    assert the_unit(result, OFF).entities() == {"sub": "01", "task": "pooled", "acq": "MedOff"}
    assert the_unit(result, ON).label() == "sub-01_task-pooled_acq-MedOn"

    units, table = pair(ses="02")
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    assert result.plans[0].label == "sub-01_ses-02_datatype-eeg"
    assert result.plans[0].session == "02"
    assert the_unit(result, OFF).label() == "sub-01_ses-02_task-pooled_acq-MedOff"

    rest, table = pair(task="rest")
    move, table2 = pair(task="move")
    table.update(table2)
    result = plan_design(
        rest + move, config(combine_over=("run",)), lookup(table), channel_units=same_units
    )
    assert sorted(p.label for p in result.plans) == [
        "sub-01_task-move_datatype-eeg",
        "sub-01_task-rest_datatype-eeg",
    ]
    assert len(result.units) == 4
    for pooled in result.units:
        assert pooled.label() == f"sub-01_task-{pooled.entities()['task']}_acq-{pooled.condition}"
        assert {m.task for m in pooled.members} == {pooled.entities()["task"]}


def test_pooled_sha256_covers_both_conditions():
    units, table = pair()
    first = plan_design(units, config(order=2), lookup(table), channel_units=same_units)
    changed_on = dataclasses.replace(units[1], sha256="sha-changed")
    second = plan_design(
        [units[0], changed_on], config(order=2), lookup(table), channel_units=same_units
    )
    assert the_unit(first, OFF).sha256 != the_unit(second, OFF).sha256
    # the two conditions of a group are two units: their digests (and task keys) must differ
    assert the_unit(first, OFF).sha256 != the_unit(first, ON).sha256
    again = plan_design(units, config(order=2), lookup(table), channel_units=same_units)
    assert the_unit(first, OFF).sha256 == the_unit(again, OFF).sha256


def test_plan_tasks_gives_the_two_conditions_distinct_keys():
    units1, table = pair(sub="01")
    units2, table2 = pair(sub="02")
    table.update(table2)
    cfg = config(order=2)
    result = plan_design(units1 + units2, cfg, lookup(table), channel_units=same_units)
    assert len(result.units) == 4

    tasks = plan_tasks(result.units, cfg)
    keys = [task.key for task in tasks]
    assert len(tasks) == 4 * (1 + len(cfg.estimation.methods))
    assert len(set(keys)) == len(keys)


def test_members_are_concatenated_in_discovery_order():
    off_units = [make_unit(OFF, run=r) for r in ("2", "1", "3")]
    on = make_unit(ON, run="1")
    table = {u.label(): series(int(30 * SF), seed=i) for i, u in enumerate(off_units)}
    table[on.label()] = series(int(70 * SF), seed=9)
    result = plan_design([*off_units, on], config(order=2), lookup(table), channel_units=same_units)

    ts = pooled_series(the_unit(result, OFF), lookup(table))
    (concat,) = [step for step in ts.history if step["step"] == "concatenate"]
    parts = concat["parts"]
    assert [
        {k: part[k] for k in u.entities()} for part, u in zip(parts, off_units, strict=True)
    ] == [u.entities() for u in off_units]
    assert [part["run"] for part in parts] == ["2", "1", "3"]
    assert ts.history[-1]["step"] == "with_valid"


def test_plan_to_dict_is_deterministic_json():
    units, table = pair(n_off=int(80 * SF))
    result = plan_design(units, config(), lookup(table), channel_units=same_units)
    (plan,) = result.plans
    assert isinstance(plan, DesignPlan)
    first = json.dumps(plan.to_dict(), sort_keys=True, allow_nan=False)
    second = json.dumps(plan.to_dict(), sort_keys=True, allow_nan=False)
    assert first == second
    data = plan.to_dict()
    assert data["Label"] == "sub-01_datatype-eeg"
    for record, cond in zip(plan.conditions, data["Conditions"], strict=True):
        assert cond["NValidAfter"] == record.n_valid_after
        assert cond["NValidAfterSeconds"] == record.n_valid_after / plan.sfreq
        assert cond["NValidBeforeSeconds"] == record.n_valid_before / plan.sfreq
    assert data["NKeepSeconds"] == plan.n_keep / plan.sfreq

    # a plan skipped before any member was prepared has no sampling rate: seconds are None
    lonely = make_unit(OFF, sub="03")
    result = plan_design([lonely], config(), lookup({}), channel_units=same_units)
    (plan,) = result.plans
    assert plan.skipped == "missing condition MedOn"
    data = plan.to_dict()
    json.dumps(data, sort_keys=True, allow_nan=False)
    assert data["SamplingFrequency"] is None
    assert data["NKeepSeconds"] is None


def test_read_channel_units_reads_the_tsv(tmp_path):
    tsv = tmp_path / "sub-01_task-rest_channels.tsv"
    tsv.write_text("name\ttype\tunits\nSTN-L\tDBS\tV\nM1-L\tMISC\tn/a\n", encoding="utf-8")
    data = tmp_path / "sub-01_task-rest_eeg.fif"
    unit = dataclasses.replace(make_unit(OFF), files=(data, tsv))
    assert read_channel_units(unit) == (("STN-L", "DBS", "V"), ("M1-L", "MISC", "n/a"))

    tsv.write_text("name\ttype\nSTN-L\tDBS\n", encoding="utf-8")
    assert read_channel_units(unit) == (("STN-L", "DBS", None),)
    assert read_channel_units(dataclasses.replace(unit, files=(data,))) is None

    # a byte order mark (common in files written by spreadsheet programs) is not part of "name"
    tsv.write_text("\ufeffname\ttype\tunits\nSTN-L\tDBS\tV\n", encoding="utf-8")
    assert tsv.read_bytes().startswith(codecs.BOM_UTF8)
    assert read_channel_units(unit) == (("STN-L", "DBS", "V"),)
