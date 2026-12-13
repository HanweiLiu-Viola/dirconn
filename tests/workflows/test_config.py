"""Tests for the typed pipeline configuration."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pydantic
import pytest

from dirconn.stats.correction import METHODS as CORRECTIONS
from dirconn.stats.significance import _NAMED_SURROGATES
from dirconn.workflows.config import (
    CORRECTION_METHODS,
    SURROGATES,
    ControlsConfig,
    DesignConfig,
    EstimationConfig,
    ExcludeEntry,
    FreqGrid,
    PipelineConfig,
    PrepareConfig,
    StatisticsConfig,
    analysis_hash,
    apply_overrides,
    config_hash,
    dump_config,
    load_config,
)


def test_default_config_loads_and_hashes():
    cfg = load_config(None)
    assert cfg == PipelineConfig()
    assert len(config_hash(cfg)) == 16
    assert config_hash(cfg) == config_hash(PipelineConfig())


def test_surrogate_and_correction_names_match_the_library():
    assert set(SURROGATES) == set(_NAMED_SURROGATES) | {"block_shuffle"}
    assert tuple(CORRECTION_METHODS) == tuple(CORRECTIONS)
    StatisticsConfig(surrogate="aaft", correction="bonferroni")
    StatisticsConfig(surrogate="block_shuffle", block_seconds=2.5)
    assert StatisticsConfig().surrogate == "auto" and StatisticsConfig().block_seconds == 5.0
    for bad in (
        {"surrogate": "block_perm"},
        {"correction": "holm"},
        {"block_seconds": 0},
    ):
        with pytest.raises(pydantic.ValidationError):
            StatisticsConfig(**bad)


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[estimation]\nbogus = 1\n", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_config(path)
    with pytest.raises(pydantic.ValidationError):
        PipelineConfig.model_validate({"nonsense": {}})


def test_unknown_method_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="nope"):
        EstimationConfig(methods=("gc", "nope"))


def test_params_for_a_method_not_in_methods_is_rejected():
    # R7: checked by PipelineConfig, which also knows controls.time_reversal_methods
    with pytest.raises(pydantic.ValidationError, match="params"):
        PipelineConfig(estimation=EstimationConfig(methods=("gc",), params={"rpdc": {"x": 1}}))


def test_time_reversal_methods_accept_only_supported_methods():
    assert ControlsConfig().time_reversal_methods == ("gc",)
    with pytest.raises(pydantic.ValidationError, match="dtf") as exc:
        ControlsConfig(time_reversal_methods=("dtf",))
    assert "gc" in str(exc.value) and "ssgc" in str(exc.value)
    with pytest.raises(pydantic.ValidationError, match="nope"):
        ControlsConfig(time_reversal_methods=("nope",))
    with pytest.raises(pydantic.ValidationError, match="gc"):
        ControlsConfig(time_reversal_methods=("gc", "gc"))
    with pytest.raises(pydantic.ValidationError, match="empty"):
        ControlsConfig(time_reversal=True, time_reversal_methods=())
    ControlsConfig(time_reversal=False, time_reversal_methods=())
    assert ControlsConfig(time_reversal_methods=("ssgc", "gc")).time_reversal_methods == (
        "ssgc",
        "gc",
    )


def test_params_may_configure_a_time_reversal_method():
    estimation = EstimationConfig(
        methods=("gc",), params={"ssgc": {"check_order_stability": False}}
    )
    cfg = PipelineConfig(
        estimation=estimation,
        controls=ControlsConfig(time_reversal_methods=("gc", "ssgc")),
    )
    assert cfg.estimation.params == {"ssgc": {"check_order_stability": False}}
    with pytest.raises(pydantic.ValidationError, match="not in methods"):
        PipelineConfig(
            estimation=estimation,
            controls=ControlsConfig(time_reversal=False, time_reversal_methods=("gc", "ssgc")),
        )


def test_params_for_an_unknown_method_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="nope"):
        EstimationConfig(methods=("gc",), params={"nope": {"x": 1}})


def test_reduce_keeps_frequency_resolved_contrasts_antisymmetric():
    # max(-x) = -min(x) and peak_freq is a frequency: neither keeps a contrast antisymmetric
    both = ControlsConfig(time_reversal_methods=("gc", "ssgc"))
    for reduce in ("max", "peak_freq"):
        with pytest.raises(pydantic.ValidationError, match="ssgc") as exc:
            PipelineConfig(estimation=EstimationConfig(reduce=reduce), controls=both)
        assert "mean" in str(exc.value) and "median" in str(exc.value)
    # gc is not frequency resolved; the time reversal off; mean and median keep the antisymmetry
    PipelineConfig(estimation=EstimationConfig(reduce="max"))
    PipelineConfig(
        estimation=EstimationConfig(reduce="max"),
        controls=ControlsConfig(time_reversal=False, time_reversal_methods=("ssgc",)),
    )
    for reduce in ("mean", "median"):
        PipelineConfig(estimation=EstimationConfig(reduce=reduce), controls=both)


def test_band_above_nyquist_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="Nyquist") as exc:
        PipelineConfig(
            prepare=PrepareConfig(resample_hz=250.0),
            estimation=EstimationConfig(bands={"gamma": (80.0, 200.0)}),
        )
    assert "gamma" in str(exc.value)
    assert "200" in str(exc.value)
    assert "125" in str(exc.value)


def test_bad_bands_and_schema_version_are_rejected():
    for bands in ({}, {"x": (8.0, 4.0)}, {"x": (-1.0, 4.0)}):
        with pytest.raises(pydantic.ValidationError):
            EstimationConfig(bands=bands)
    with pytest.raises(pydantic.ValidationError):
        PipelineConfig(schema_version=2)


def test_config_is_frozen():
    cfg = PipelineConfig()
    with pytest.raises(pydantic.ValidationError):
        cfg.schema_version = 2  # type: ignore[misc]


def test_override_changes_nested_field():
    cfg = apply_overrides(
        PipelineConfig(), ["estimation.methods=gc,rpdc", "statistics.n_surrogates=20"]
    )
    assert cfg.estimation.methods == ("gc", "rpdc")
    assert cfg.statistics.n_surrogates == 20
    assert PipelineConfig().statistics.n_surrogates == 200


def test_override_types_none_bool_and_params():
    cfg = apply_overrides(
        PipelineConfig(),
        [
            "prepare.resample_hz=null",
            "prepare.zscore=false",
            "estimation.order=aic",
            "estimation.params.gc.method=state_space",
            "estimation.params.gc.n=3",
            "prepare.lock.events=a,b",
        ],
    )
    assert cfg.prepare.resample_hz is None
    assert cfg.prepare.zscore is False
    assert cfg.estimation.order == "aic"
    assert cfg.estimation.params == {"gc": {"method": "state_space", "n": 3}}
    assert cfg.prepare.lock.events == ("a", "b")


def test_override_unknown_path_or_bad_form_raises_value_error():
    with pytest.raises(ValueError, match="estimation.nope"):
        apply_overrides(PipelineConfig(), ["estimation.nope=1"])
    with pytest.raises(ValueError, match="no_equals"):
        apply_overrides(PipelineConfig(), ["no_equals"])
    with pytest.raises(ValueError):
        apply_overrides(PipelineConfig(), ["statistics.n_surrogates=many"])


def test_dump_then_load_round_trips(tmp_path):
    cfg = apply_overrides(
        PipelineConfig(),
        ["estimation.methods=gc,te", "estimation.order=7", "prepare.lock.events=a,b"],
    )
    path = tmp_path / "out.toml"
    dump_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg
    assert config_hash(loaded) == config_hash(cfg)


def test_estimation_params_subtable_round_trips(tmp_path):
    path = tmp_path / "in.toml"
    path.write_text(
        '[estimation]\nmethods = ["gc", "rpdc"]\n\n[estimation.gc]\nmethod = "state_space"\n'
        "\n[estimation.rpdc]\nalpha = 0.5\nflag = true\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.estimation.params == {
        "gc": {"method": "state_space"},
        "rpdc": {"alpha": 0.5, "flag": True},
    }
    out = tmp_path / "out.toml"
    dump_config(cfg, out)
    assert "[estimation.gc]" in out.read_text(encoding="utf-8")
    assert load_config(out) == cfg
    assert config_hash(load_config(out)) == config_hash(cfg)


def test_analysis_hash_ignores_output_and_execution():
    base = PipelineConfig()
    other = apply_overrides(base, ["output.long_table=false", "execution.seed=1"])
    assert analysis_hash(base) == analysis_hash(other)
    assert config_hash(base) != config_hash(other)
    changed = apply_overrides(base, ["statistics.alpha=0.01"])
    assert analysis_hash(base) != analysis_hash(changed)
    input_changed = apply_overrides(base, ["input.level=sensor"])
    assert analysis_hash(base) == analysis_hash(input_changed)


def test_none_fields_round_trip_through_dump(tmp_path):
    cfg = apply_overrides(PipelineConfig(), ["prepare.resample_hz=null", "input.description=null"])
    assert cfg.prepare.resample_hz is None
    assert cfg.input.description is None
    path = tmp_path / "out.toml"
    dump_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg
    assert config_hash(loaded) == config_hash(cfg)


def test_null_sentinel_is_accepted_in_toml(tmp_path):
    path = tmp_path / "in.toml"
    path.write_text(
        '[prepare]\nresample_hz = "NULL"\n\n[input]\ndescription = "null"\n', encoding="utf-8"
    )
    cfg = load_config(path)
    assert cfg.prepare.resample_hz is None
    assert cfg.input.description is None


def test_keys_with_spaces_and_dots_round_trip(tmp_path):
    cfg = PipelineConfig(
        prepare=PrepareConfig(resample_hz=250.0),
        estimation=EstimationConfig(
            bands={
                "beta low": (13.0, 20.0),
                "beta.low": (20.0, 30.0),
                "muμ": (8.0, 12.0),
                "theta\n": (4.0, 8.0),  # quoted, not written as a bare key
            },
            params={"gc": {"odd.key": 1, "with space": "x"}},
        ),
    )
    path = tmp_path / "out.toml"
    dump_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg
    assert config_hash(loaded) == config_hash(cfg)


@pytest.mark.parametrize(
    "override",
    [
        "statistics.alpha=0",
        "statistics.alpha=1",
        "statistics.n_surrogates=0",
        "estimation.order=0",
        "estimation.order_max=0",
        "prepare.lock.tmin=2",
        "prepare.pad_bad_seconds=-1",
        "prepare.resample_hz=0",
        "prepare.resample_hz=-5",
    ],
)
def test_out_of_range_values_are_rejected(override):
    with pytest.raises(pydantic.ValidationError):
        apply_overrides(PipelineConfig(), [override])


def test_bad_exclude_freqs_are_rejected():
    for ranges in (((50.0, 40.0),), ((-1.0, 5.0),), ((5.0, 5.0),)):
        with pytest.raises(pydantic.ValidationError):
            EstimationConfig(exclude_freqs=ranges)
    EstimationConfig(exclude_freqs=((49.0, 51.0),))


def test_control_methods_are_rejected_as_estimation_methods():
    with pytest.raises(pydantic.ValidationError, match=r"\[controls\]") as exc:
        EstimationConfig(methods=("gc", "trgc"))
    assert "trgc" in str(exc.value)


def test_analytic_test_of_a_frequency_resolved_method_is_rejected():
    stats = StatisticsConfig(test="analytic")
    PipelineConfig(estimation=EstimationConfig(methods=("gc",)), statistics=stats)
    with pytest.raises(pydantic.ValidationError, match="analytic") as exc:
        PipelineConfig(estimation=EstimationConfig(methods=("gc", "pdc")), statistics=stats)
    assert "['pdc']" in str(exc.value)
    PipelineConfig(
        estimation=EstimationConfig(methods=("pdc",)), statistics=StatisticsConfig(test="none")
    )


def test_exclude_changes_the_analysis_hash_only_when_set():
    base = PipelineConfig()
    other = base.model_copy(update={"input": base.input.model_copy(update={"level": "sensor"})})
    assert analysis_hash(base) == analysis_hash(other)
    excl = base.model_copy(
        update={
            "input": base.input.model_copy(
                update={"exclude": (ExcludeEntry(sub="01", task="rest", reason="x"),)}
            )
        }
    )
    assert analysis_hash(excl) != analysis_hash(base)


def test_exclude_round_trips_through_dump_config(tmp_path):
    path = tmp_path / "in.toml"
    path.write_text(
        '[[input.exclude]]\nsub = "01"\ntask = "rest"\nreason = "no ROI"\n\n'
        '[[input.exclude]]\nsub = "02"\nses = "1"\ntask = "rest"\nacq = "MedOn"\nrun = "2"\n'
        'reason = "too short"\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert [e.sub for e in cfg.input.exclude] == ["01", "02"]
    dump_config(cfg, tmp_path / "c.toml")
    assert load_config(tmp_path / "c.toml") == cfg


def test_exclude_reason_is_required():
    with pytest.raises(ValueError, match="reason"):
        PipelineConfig.model_validate({"input": {"exclude": [{"sub": "01", "task": "rest"}]}})


HAND_GRID = {"start": 1.0, "stop": 60.0, "step": 0.5}


def test_freq_grid_is_the_hand_grid_bitwise():
    g = FreqGrid(start=1.0, stop=60.0, step=0.5).values()
    assert g.tobytes() == np.arange(1.0, 60.5, 0.5).tobytes()
    assert g.size == 119


def test_freq_grid_needs_a_whole_number_of_steps():
    with pytest.raises(pydantic.ValidationError, match="whole number of steps"):
        FreqGrid(start=1.0, stop=60.3, step=0.5)
    for bad in (
        {"start": 10.0, "stop": 10.0, "step": 0.5},
        {"start": 10.0, "stop": 5.0, "step": 0.5},
        {"start": -1.0, "stop": 5.0, "step": 0.5},
        {"start": 1.0, "stop": 5.0, "step": 0.0},
        {"start": 1.0, "stop": float("inf"), "step": 0.5},
    ):
        with pytest.raises(pydantic.ValidationError):
            FreqGrid(**bad)


def test_freqs_above_the_resample_nyquist_are_refused():
    estimation = EstimationConfig(freqs=FreqGrid(**HAND_GRID))
    with pytest.raises(pydantic.ValidationError, match="Nyquist") as exc:
        PipelineConfig(prepare=PrepareConfig(resample_hz=100.0), estimation=estimation)
    assert "60" in str(exc.value) and "50" in str(exc.value)
    # R14: the Nyquist frequency itself is allowed
    cfg = PipelineConfig(prepare=PrepareConfig(resample_hz=120.0), estimation=estimation)
    assert cfg.estimation.freqs == FreqGrid(**HAND_GRID)


def test_freqs_conflict_with_method_frequency_params():
    grid = FreqGrid(**HAND_GRID)
    for key, value in (("fmax", 40.0), ("freqs", [1.0, 2.0]), ("n_freqs", 64)):
        params = {"ssgc": {key: value}}
        EstimationConfig(methods=("ssgc",), params=params)  # fine without a grid
        with pytest.raises(pydantic.ValidationError, match="estimation.freqs") as exc:
            EstimationConfig(methods=("ssgc",), params=params, freqs=grid)
        assert key in str(exc.value) and "ssgc" in str(exc.value)


@pytest.mark.parametrize("grid", [(0.1, 50.0, 0.1), (1.0, 50.0, 0.1)])
def test_freq_grid_never_ends_above_stop(grid):
    start, stop, step = grid
    values = FreqGrid(start=start, stop=stop, step=step).values()
    assert values[-1] <= stop
    assert values[-1] == stop
    assert values.size == round((stop - start) / step) + 1
    assert (np.diff(values) > 0).all()  # the clamp never repeats stop


def test_bands_must_lie_inside_the_grid():
    with pytest.raises(pydantic.ValidationError, match="theta") as exc:
        EstimationConfig(freqs=FreqGrid(start=13.0, stop=30.0, step=0.5))  # default bands
    assert "estimation.freqs" in str(exc.value)
    with pytest.raises(pydantic.ValidationError, match="theta"):
        EstimationConfig(
            bands={"theta": (4.0, 8.0)}, freqs=FreqGrid(start=7.0, stop=40.0, step=0.5)
        )
    with pytest.raises(pydantic.ValidationError, match="beta"):
        EstimationConfig(
            bands={"beta": (13.0, 30.0)}, freqs=FreqGrid(start=1.0, stop=25.0, step=0.5)
        )
    EstimationConfig(freqs=FreqGrid(**HAND_GRID))  # default bands, 1-60 Hz grid
    EstimationConfig(bands={"beta": (13.0, 30.0)}, freqs=FreqGrid(start=13.0, stop=30.0, step=1.0))


def test_frequency_params_of_methods_without_a_grid_are_kept():
    grid = FreqGrid(**HAND_GRID)
    cfg = EstimationConfig(methods=("ssgc", "mtgc"), params={"mtgc": {"fmax": 40.0}}, freqs=grid)
    assert cfg.params == {"mtgc": {"fmax": 40.0}}
    with pytest.raises(pydantic.ValidationError, match="estimation.freqs"):
        EstimationConfig(methods=("ssgc", "dtf"), params={"dtf": {"fmax": 40.0}}, freqs=grid)


def test_set_override_changes_a_grid_that_is_set():
    cfg = PipelineConfig(estimation=EstimationConfig(freqs=FreqGrid(**HAND_GRID)))
    changed = apply_overrides(cfg, ["estimation.freqs.stop=40", "estimation.freqs.step=1"])
    assert changed.estimation.freqs == FreqGrid(start=1.0, stop=40.0, step=1.0)


def test_freqs_round_trip_through_toml(tmp_path):
    path = tmp_path / "in.toml"
    path.write_text(
        '[estimation]\nmethods = ["ssgc"]\n\n[estimation.freqs]\nstart = 1\nstop = 60\n'
        "step = 0.5\n\n[estimation.ssgc]\nconditional = false\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.estimation.freqs == FreqGrid(**HAND_GRID)
    assert cfg.estimation.params == {"ssgc": {"conditional": False}}  # freqs is not a method
    out = tmp_path / "out.toml"
    dump_config(cfg, out)
    assert "[estimation.freqs]" in out.read_text(encoding="utf-8")
    assert load_config(out) == cfg
    assert config_hash(load_config(out)) == config_hash(cfg)
    # without a grid
    plain = PipelineConfig()
    assert plain.estimation.freqs is None
    dump_config(plain, out)
    assert load_config(out) == plain
    # the grid is part of the analysis
    gridless = cfg.estimation.model_copy(update={"freqs": None})
    assert analysis_hash(cfg) != analysis_hash(cfg.model_copy(update={"estimation": gridless}))


# the example of the spec, section B2.1, verbatim
SPEC_DESIGN_TOML = """\
[design]
condition_entity = "acq"
conditions = ["MedOff", "MedOn"]
combine_over = ["task", "run"]
combined_task_label = "pooled"
shared_order = "max"
match_samples = "first"   # 0.3.0 只实现这一种
min_valid_seconds = 60
"""


def _hash_before_design(cfg: PipelineConfig) -> str:
    """``analysis_hash`` as computed before the ``[design]`` section existed."""
    dump = cfg.model_dump(mode="json")
    hashed = {k: dump[k] for k in ("prepare", "estimation", "statistics", "controls")}
    if cfg.input.exclude:
        hashed["input_exclude"] = dump["input"]["exclude"]
    blob = json.dumps(hashed, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def test_design_section_round_trips(tmp_path):
    path = tmp_path / "in.toml"
    path.write_text(SPEC_DESIGN_TOML, encoding="utf-8")
    cfg = load_config(path)
    assert cfg.design is not None
    assert cfg.design.conditions == ("MedOff", "MedOn")
    assert cfg.design == DesignConfig(conditions=("MedOff", "MedOn"))  # the example = defaults
    assert cfg.design.min_valid_seconds == 60.0
    out = tmp_path / "out.toml"
    dump_config(cfg, out)
    assert "[design]" in out.read_text(encoding="utf-8")
    assert load_config(out) == cfg
    assert config_hash(load_config(out)) == config_hash(cfg)
    # unset: written as design = "null" and read back as None
    plain = PipelineConfig()
    assert plain.design is None
    dump_config(plain, out)
    assert 'design = "null"' in out.read_text(encoding="utf-8")
    assert load_config(out) == plain
    assert config_hash(load_config(out)) == config_hash(plain)


def test_design_enters_the_analysis_hash():
    base = PipelineConfig()
    excl = apply_overrides(base, ["estimation.methods=gc,pdc"]).model_copy(
        update={
            "input": base.input.model_copy(
                update={"exclude": (ExcludeEntry(sub="01", task="rest", reason="x"),)}
            )
        }
    )
    for cfg in (base, excl):
        assert cfg.design is None
        assert analysis_hash(cfg) == _hash_before_design(cfg)
    design = DesignConfig(conditions=("MedOff", "MedOn"))
    with_design = base.model_copy(update={"design": design})
    assert analysis_hash(with_design) != analysis_hash(base)
    longer = design.model_copy(update={"min_valid_seconds": 90.0})
    assert analysis_hash(base.model_copy(update={"design": longer})) != analysis_hash(with_design)


@pytest.mark.parametrize(
    "bad",
    [
        {"conditions": ("MedOff", "MedOn", "MedX")},
        {"conditions": ("MedOn", "MedOn")},
        {"conditions": ("MedOff", "MedOn"), "condition_entity": "acq", "combine_over": ("acq",)},
        {"conditions": ("MedOff", "MedOn"), "combined_task_label": "pooled_1"},
        {"conditions": ("MedOff", "MedOn"), "match_samples": "random"},
        {"conditions": ("MedOff", "MedOn"), "shared_order": "min"},
        {"conditions": ("MedOff", "MedOn"), "condition_entity": "ses"},
        # beyond the brief's list: other R2 / label cases
        {"conditions": ("MedOff",)},
        {"conditions": ("Med-Off", "MedOn")},
        {"conditions": ("", "MedOn")},
        {"conditions": ("MedOff", "MedOn"), "combine_over": ("task", "task")},
        {"conditions": ("MedOff", "MedOn"), "combine_over": ("ses",)},
        {"conditions": ("MedOff", "MedOn"), "min_valid_seconds": 0},
        {"conditions": ("MedOff", "MedOn"), "min_valid_seconds": float("nan")},
        {"conditions": ("A", "B"), "min_valid_secs": 3},  # a typo is an unknown key
        # a label is matched in full: a trailing newline is not allowed
        {"conditions": ("MedOff\n", "MedOn")},
        {"conditions": ("MedOff", "MedOn"), "combined_task_label": "pooled\n"},
        {},  # conditions is required
    ],
)
def test_design_validation(bad):
    with pytest.raises(pydantic.ValidationError):
        DesignConfig(**bad)
    with pytest.raises(pydantic.ValidationError):
        PipelineConfig.model_validate({"design": bad})


@pytest.mark.parametrize("method", ["gc", "ssgc"])
def test_design_refuses_a_per_method_order(method):
    # with [design] both conditions are fitted at the design's shared order (Ruling 19); ssgc
    # is only time-reversed here, gc both estimated and time-reversed
    data = {
        "estimation": {"methods": ["gc"], "params": {method: {"order": 5}}},
        "controls": {"time_reversal_methods": ["gc", "ssgc"]},
    }
    PipelineConfig.model_validate(data)  # without a design a per-method order is allowed
    with pytest.raises(pydantic.ValidationError, match=rf"\[estimation\.{method}\] order"):
        PipelineConfig.model_validate({**data, "design": {"conditions": ["MedOff", "MedOn"]}})
    # other parameters of the method stay allowed with a design
    PipelineConfig.model_validate(
        {
            "estimation": {"methods": ["gc"], "params": {method: {"ridge": 0.0}}},
            "controls": {"time_reversal_methods": ["gc", "ssgc"]},
            "design": {"conditions": ["MedOff", "MedOn"]},
        }
    )


def test_design_refuses_methods_without_mask_support():
    # Ruling 22: a pooled series always carries a mask (segments, the cut to n_keep)
    design = {"conditions": ["MedOff", "MedOn"]}
    data = {"estimation": {"methods": ["gc", "psi", "imcoh"]}}
    PipelineConfig.model_validate(data)  # fine without a design
    with pytest.raises(pydantic.ValidationError, match="mask") as exc:
        PipelineConfig.model_validate({**data, "design": design})
    message = str(exc.value)
    assert "psi" in message and "imcoh" in message
    assert "'gc'" not in message
    PipelineConfig.model_validate({"estimation": {"methods": ["gc", "ssgc"]}, "design": design})


GROUP_TOML = """
[group]
conditions = ["MedOff", "MedOn"]

[[group.family]]
name = "directionTrgc"
measures = ["ssgctr"]
band = "beta"
sources = ["M1"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["zero:MedOff"]
correction = "fdr_bh"
exploratory = false
"""


def test_group_section_does_not_touch_participant_hashes(tmp_path):
    base = '[estimation]\nmethods = ["gc", "ssgc"]\n\n' + SPEC_DESIGN_TOML
    without = tmp_path / "without.toml"
    without.write_text(base, encoding="utf-8")
    with_group = tmp_path / "with.toml"
    with_group.write_text(base + GROUP_TOML, encoding="utf-8")
    cfg = load_config(without)
    shared = load_config(with_group)  # participant ignores [group] (plan R1)
    assert shared == cfg
    assert config_hash(shared) == config_hash(cfg)
    assert analysis_hash(shared) == analysis_hash(cfg)
    # any other unknown top-level section is still an error
    other = tmp_path / "other.toml"
    other.write_text(base + GROUP_TOML + "\n[groups]\nalpha = 0.05\n", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_config(other)


def test_design_overrides_change_a_design_that_is_set():
    cfg = PipelineConfig(design=DesignConfig(conditions=("MedOff", "MedOn")))
    changed = apply_overrides(cfg, ["design.conditions=Off,On", "design.min_valid_seconds=30"])
    assert changed.design == DesignConfig(conditions=("Off", "On"), min_valid_seconds=30.0)
    # like estimation.freqs, the section is switched on or off in the file only
    with pytest.raises(ValueError, match="is a section"):
        apply_overrides(cfg, ["design=null"])
    with pytest.raises(ValueError, match="design.min_valid_seconds"):
        apply_overrides(PipelineConfig(), ["design.min_valid_seconds=30"])
