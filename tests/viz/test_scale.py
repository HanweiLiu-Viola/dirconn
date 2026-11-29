import dataclasses
import math
import warnings

import numpy as np
import pytest

from dirconn import DTF, DirconnWarning, TimeSeries
from dirconn.viz import _scale
from dirconn.viz._scale import Scale, grid_scale, value_range

INF = math.inf


def test_fixed_non_negative_range_ignores_the_data_maximum():
    scale = grid_scale(np.array([0.0, 0.1, 0.4]), (0.0, 1.0))
    assert scale == Scale(vmin=0.0, vmax=1.0, cmap="Reds", extend="neither", signed=False)


def test_unbounded_non_negative_range_runs_from_zero_to_the_data_maximum():
    scale = grid_scale(np.array([0.01, 0.2, 0.29]), (0.0, INF))
    assert (scale.vmin, scale.vmax) == (0.0, pytest.approx(0.29))
    assert scale.cmap == "Reds"
    assert scale.extend == "neither"
    assert not scale.signed


def test_fixed_signed_range_is_diverging_and_symmetric():
    scale = grid_scale(np.array([-0.3, 0.1, 0.5]), (-1.0, 1.0))
    assert scale == Scale(vmin=-1.0, vmax=1.0, cmap="RdBu_r", extend="neither", signed=True)


def test_fixed_signed_range_stays_diverging_when_all_values_are_positive():
    scale = grid_scale(np.array([0.1, 0.5]), (-1.0, 1.0))
    assert scale.cmap == "RdBu_r"
    assert scale.signed


def test_unbounded_signed_range_is_symmetric_around_the_largest_magnitude():
    scale = grid_scale(np.array([-0.002, 0.05, 0.18]), (-INF, INF))
    assert scale.vmin == pytest.approx(-0.18)
    assert scale.vmax == pytest.approx(0.18)
    assert scale.cmap == "RdBu_r"
    assert scale.signed
    assert scale.extend == "neither"


def test_unbounded_signed_range_with_mostly_negative_values():
    scale = grid_scale(np.array([-0.4, -0.1, 0.05]), (-INF, INF))
    assert (scale.vmin, scale.vmax) == (pytest.approx(-0.4), pytest.approx(0.4))


def test_unknown_method_non_negative_data_is_sequential_from_zero():
    scale = grid_scale(np.array([0.2, 0.7, 1.3]), None)
    assert scale == Scale(vmin=0.0, vmax=1.3, cmap="Reds", extend="neither", signed=False)


def test_unknown_method_with_a_negative_value_is_diverging_and_symmetric():
    scale = grid_scale(np.array([-0.1, 0.2, 0.6]), None)
    assert scale == Scale(vmin=-0.6, vmax=0.6, cmap="RdBu_r", extend="neither", signed=True)


def test_vmax_override_on_a_fixed_range_extends_where_data_exceed_it():
    scale = grid_scale(np.array([0.1, 0.4, 0.8]), (0.0, 1.0), vmax=0.5)
    assert (scale.vmin, scale.vmax) == (0.0, 0.5)
    assert scale.extend == "max"


def test_vmax_override_without_data_above_it_does_not_extend():
    scale = grid_scale(np.array([0.1, 0.4]), (0.0, 1.0), vmax=0.5)
    assert scale.extend == "neither"


def test_vmin_override_on_a_non_negative_scale_extends_below():
    scale = grid_scale(np.array([0.05, 0.4]), (0.0, 1.0), vmin=0.1)
    assert (scale.vmin, scale.vmax) == (0.1, 1.0)
    assert scale.extend == "min"


def test_vmin_and_vmax_overrides_with_data_on_both_sides_extend_both():
    scale = grid_scale(np.array([0.05, 0.4, 0.9]), (0.0, 1.0), vmin=0.1, vmax=0.5)
    assert scale.extend == "both"


def test_vmin_different_from_minus_vmax_on_a_signed_scale_is_refused():
    with pytest.raises(ValueError, match="centred on zero"):
        grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmin=-0.2, vmax=0.5)


def test_vmin_different_from_the_default_half_range_on_a_signed_scale_is_refused():
    with pytest.raises(ValueError, match="vmin equal to -vmax"):
        grid_scale(np.array([-0.1, 0.2]), (-INF, INF), vmin=-0.5)


def test_vmin_equal_to_minus_vmax_on_a_signed_scale_is_accepted():
    scale = grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmin=-0.5, vmax=0.5)
    assert (scale.vmin, scale.vmax) == (-0.5, 0.5)
    assert scale.signed


def test_vmax_override_on_a_signed_scale_is_the_half_range_and_extends_both_sides():
    scale = grid_scale(np.array([-0.8, 0.1, 0.9]), (-1.0, 1.0), vmax=0.5)
    assert (scale.vmin, scale.vmax) == (-0.5, 0.5)
    assert scale.extend == "both"


def test_p95_on_a_non_negative_scale_is_the_95th_percentile():
    defined = np.linspace(0.0, 1.0, 101)
    scale = grid_scale(defined, (0.0, INF), vmax="p95")
    assert scale.vmin == 0.0
    assert scale.vmax == pytest.approx(np.percentile(defined, 95))
    assert scale.extend == "max"


def test_p95_on_a_fixed_range_replaces_the_theoretical_maximum():
    defined = np.linspace(0.0, 0.5, 51)
    scale = grid_scale(defined, (0.0, 1.0), vmax="p95")
    assert scale.vmax == pytest.approx(np.percentile(defined, 95))
    assert scale.extend == "max"


def test_p95_on_a_signed_scale_uses_the_magnitudes():
    defined = np.linspace(-1.0, 1.0, 201)
    scale = grid_scale(defined, (-INF, INF), vmax="p95")
    limit = np.percentile(np.abs(defined), 95)
    assert scale.vmin == pytest.approx(-limit)
    assert scale.vmax == pytest.approx(limit)
    assert scale.cmap == "RdBu_r"
    assert scale.extend == "both"


def test_p95_on_a_signed_scale_with_outliers_on_one_side_extends_that_side():
    defined = np.concatenate([np.linspace(0.0, 0.1, 100), [-0.01, 5.0]])
    scale = grid_scale(defined, (-INF, INF), vmax="p95")
    assert scale.extend == "max"


def test_unknown_vmax_string_is_refused_naming_p95():
    with pytest.raises(ValueError, match="p95"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax="p90")


def test_data_slightly_above_a_fixed_maximum_extend_the_colour_bar():
    scale = grid_scale(np.array([0.3, 1.02]), (0.0, 1.0))
    assert (scale.vmin, scale.vmax) == (0.0, 1.0)
    assert scale.extend == "max"


def test_data_slightly_below_a_fixed_signed_minimum_extend_the_colour_bar():
    scale = grid_scale(np.array([-1.01, 0.3]), (-1.0, 1.0))
    assert scale.extend == "min"


def test_degenerate_range_of_all_zero_values_becomes_zero_to_one():
    scale = grid_scale(np.zeros(6), None)
    assert scale == Scale(vmin=0.0, vmax=1.0, cmap="Reds", extend="neither", signed=False)


def test_degenerate_p95_without_user_vmin_is_widened():
    scale = grid_scale(np.zeros(5), (0.0, INF), vmax="p95")
    assert (scale.vmin, scale.vmax) == (0.0, 1.0)


def test_no_defined_value_gives_a_usable_scale():
    scale = grid_scale(np.array([]), (0.0, INF))
    assert (scale.vmin, scale.vmax) == (0.0, 1.0)
    assert scale.extend == "neither"
    signed = grid_scale(np.array([]), (-INF, INF))
    assert (signed.vmin, signed.vmax) == (-1.0, 1.0)


def test_scale_limits_are_python_floats():
    scale = grid_scale(np.array([0.1, 0.3], dtype=np.float32), (0.0, INF))
    assert type(scale.vmin) is float
    assert type(scale.vmax) is float


def test_scale_is_frozen():
    scale = grid_scale(np.array([0.1]), (0.0, 1.0))
    with pytest.raises(AttributeError):
        scale.vmax = 2.0


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("dtf", (0.0, 1.0)),
        ("gc", (0.0, INF)),
        ("imcoh", (-1.0, 1.0)),
        ("te", (-INF, INF)),
        ("pcmci", (-1.0, 1.0)),
    ],
)
def test_value_range_of_registered_methods(method, expected):
    assert value_range(method) == expected


def test_value_range_of_an_unknown_name_is_none():
    assert value_range("nope") is None


# --- Fix round 1 -------------------------------------------------------------------------------

SFREQ = 100.0


@pytest.fixture(scope="module")
def dtf_result():
    """A cheap real DTF fit: three nodes, short white-noise data."""
    rng = np.random.default_rng(0)
    data = TimeSeries.from_array(rng.standard_normal((3, 600)), SFREQ, names=["A", "B", "C"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        return DTF(order=2).fit(data)


def test_scale_range_of_a_fitted_dtf_is_its_theoretical_range(dtf_result):
    assert _scale.scale_range(dtf_result) == (0.0, 1.0)


def test_scale_range_of_a_net_direction_is_none(dtf_result):
    assert _scale.scale_range(dtf_result.net_direction()) is None


def test_scale_range_of_a_peak_frequency_is_none(dtf_result):
    assert _scale.scale_range(dtf_result.reduce_freq((5.0, 20.0), how="peak_freq")) is None


@pytest.mark.parametrize("how", ["mean", "median", "max"])
def test_scale_range_of_a_band_reduction_keeps_the_range(dtf_result, how):
    assert _scale.scale_range(dtf_result.reduce_freq((5.0, 20.0), how=how)) == (0.0, 1.0)


@pytest.mark.parametrize(
    "step",
    [
        {"op": "abs"},
        {"step": "prepare", "generator": "phase_randomise"},
        {"step": "exclude_freqs", "ranges": [[49.0, 51.0]]},
        {"step": "shared_order_selection", "criterion": "bic"},
        {"op": "reduce_time", "segments": [[0.0, 1.0]], "how": "min"},
    ],
)
def test_scale_range_after_range_keeping_steps(dtf_result, step):
    conn = dtf_result.with_provenance(dtf_result.provenance.with_step(step))
    assert _scale.scale_range(conn) == (0.0, 1.0)


@pytest.mark.parametrize(
    "step",
    [
        {"op": "reduce_freq", "band": [5.0, 20.0], "how": "sum"},
        {"op": "reduce_time", "segments": [[0.0, 1.0]], "how": "peak_time"},
        {"step": "baseline_normalise", "how": "ratio"},
        {"op": "time_reversal_asymmetry"},
        {"op": "something_new"},
        {},
    ],
)
def test_scale_range_after_any_other_step_is_none(dtf_result, step):
    conn = dtf_result.with_provenance(dtf_result.provenance.with_step(step))
    assert _scale.scale_range(conn) is None


def test_scale_range_stops_at_the_first_range_changing_step(dtf_result):
    conn = dtf_result.net_direction()
    conn = conn.with_provenance(conn.provenance.with_step({"op": "abs"}))
    assert _scale.scale_range(conn) is None


def _as_method(conn, method, *steps):
    """``conn`` relabelled as a result of ``method``, with ``steps`` added to its provenance."""
    prov = dataclasses.replace(conn.provenance, method=method)
    for step in steps:
        prov = prov.with_step(step)
    return conn.with_provenance(prov)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("imcoh", (0.0, 1.0)), ("pcmci", (0.0, 1.0)), ("te", (0.0, INF)), ("gc", (0.0, INF))],
)
def test_scale_range_of_abs_is_non_negative(dtf_result, method, expected):
    assert _scale.scale_range(_as_method(dtf_result, method, {"op": "abs"})) == expected


def test_scale_range_of_a_signed_measure_without_abs_stays_signed(dtf_result):
    assert _scale.scale_range(_as_method(dtf_result, "imcoh")) == (-1.0, 1.0)


def test_steps_after_abs_apply_to_the_mapped_range(dtf_result):
    mean = {"op": "reduce_freq", "band": [5.0, 20.0], "how": "mean"}
    peak = {"op": "reduce_freq", "band": [5.0, 20.0], "how": "peak_freq"}
    assert _scale.scale_range(_as_method(dtf_result, "imcoh", {"op": "abs"}, mean)) == (0.0, 1.0)
    assert _scale.scale_range(_as_method(dtf_result, "imcoh", {"op": "abs"}, peak)) is None


def test_scale_range_of_an_unknown_method_is_none(dtf_result):
    prov = dataclasses.replace(dtf_result.provenance, method="ground_truth")
    assert _scale.scale_range(dtf_result.with_provenance(prov)) is None


def test_scale_range_without_provenance_is_none():
    assert _scale.scale_range(object()) is None


def test_value_range_finds_a_user_subclass():
    from dirconn.methods.base import Estimator, MethodInfo

    @dataclasses.dataclass(frozen=True)
    class ScaleTestCustom(Estimator):
        info = MethodInfo(
            name="scale_test_custom", backend="test", directed=True, value_range=(0.0, 5.0)
        )

        def _fit(self, data):  # pragma: no cover - never fitted
            raise NotImplementedError

    assert value_range("scale_test_custom") == (0.0, 5.0)


def test_non_positive_vmax_on_a_signed_scale_is_refused():
    with pytest.raises(ValueError, match="vmax"):
        grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmax=0.0)
    with pytest.raises(ValueError, match="vmax"):
        grid_scale(np.array([-0.1, 0.2]), (-INF, INF), vmax=-0.3)


def test_vmax_not_above_vmin_on_a_non_negative_scale_is_refused():
    with pytest.raises(ValueError, match="vmax"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmin=0.5, vmax=0.5)
    with pytest.raises(ValueError, match="vmax"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax=0.0)


def test_vmin_above_the_default_maximum_is_refused():
    with pytest.raises(ValueError, match="vmax"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmin=2.0)


def test_vmin_message_names_the_theoretical_half_range():
    with pytest.raises(ValueError, match=r"-1\b.*theoretical range"):
        grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmin=-0.5)


def test_vmin_message_names_the_data_maximum():
    with pytest.raises(ValueError, match=r"-0\.2\b.*data"):
        grid_scale(np.array([-0.1, 0.2]), (-INF, INF), vmin=-0.5)


def test_vmin_message_names_the_user_vmax():
    with pytest.raises(ValueError, match=r"-0\.5\b.*vmax"):
        grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmin=-0.2, vmax=0.5)


def test_vmin_with_p95_on_a_signed_scale_is_compared_with_minus_p95():
    defined = np.linspace(-1.0, 1.0, 201)
    limit = float(np.percentile(np.abs(defined), 95))
    scale = grid_scale(defined, (-INF, INF), vmin=-limit, vmax="p95")
    assert (scale.vmin, scale.vmax) == (pytest.approx(-limit), pytest.approx(limit))
    with pytest.raises(ValueError, match="p95"):
        grid_scale(defined, (-INF, INF), vmin=-1.0, vmax="p95")


def test_tiny_negatives_do_not_extend_a_non_negative_scale():
    scale = grid_scale(np.array([-1e-12, 0.2, 0.5]), (0.0, INF))
    assert scale.extend == "neither"


def test_tiny_negatives_do_not_make_an_unknown_measure_signed():
    scale = grid_scale(np.array([-1e-12, 0.2, 0.5]), None)
    assert scale.cmap == "Reds"
    assert not scale.signed
    assert scale.extend == "neither"


def test_clear_negatives_still_make_an_unknown_measure_signed():
    scale = grid_scale(np.array([-1e-6, 0.2, 0.5]), None)
    assert scale.signed


def test_non_finite_values_are_ignored():
    scale = grid_scale(np.array([np.nan, 0.2, np.inf, -np.inf, 0.4]), (0.0, INF))
    assert scale == Scale(vmin=0.0, vmax=0.4, cmap="Reds", extend="neither", signed=False)
    unknown = grid_scale(np.array([np.nan, -np.inf, 0.3]), None)
    assert not unknown.signed


def test_extend_follows_the_final_limits_after_a_user_vmax():
    defined = np.array([0.1, 0.3, 0.6])
    assert grid_scale(defined, (0.0, INF)).extend == "neither"
    assert grid_scale(defined, (0.0, INF), vmax=0.4).extend == "max"


def test_extend_follows_the_final_limits_after_p95():
    defined = np.linspace(0.0, 1.0, 101)
    assert grid_scale(defined, (0.0, 1.0)).extend == "neither"
    assert grid_scale(defined, (0.0, 1.0), vmax="p95").extend == "max"


def test_unbounded_signed_measure_with_positive_data_stays_signed():
    scale = grid_scale(np.array([0.01, 0.05, 0.18]), (-INF, INF))
    assert scale.cmap == "RdBu_r"
    assert scale.signed
    assert (scale.vmin, scale.vmax) == (pytest.approx(-0.18), pytest.approx(0.18))


@pytest.mark.parametrize("bad", [[0.5], object(), True])
def test_vmax_of_a_wrong_type_is_refused(bad):
    with pytest.raises(TypeError, match="p95"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax=bad)


@pytest.mark.parametrize("bad", ["0.5", "P95", ""])
def test_vmax_strings_other_than_p95_are_refused(bad):
    with pytest.raises(ValueError, match="p95"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_user_limits_are_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax=bad)
    with pytest.raises(ValueError, match="finite"):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmin=bad)


def test_a_vmin_equal_to_minus_the_half_range_up_to_rounding_is_accepted():
    # 0.1 + 0.2 is 0.30000000000000004: the same half range, written another way
    scale = grid_scale(np.array([-0.2, 0.1]), (-INF, INF), vmin=-(0.1 + 0.2), vmax=0.3)
    assert (scale.vmin, scale.vmax) == (pytest.approx(-0.3), pytest.approx(0.3))


def test_a_wrong_vmin_message_writes_the_expected_value_in_full():
    with pytest.raises(ValueError, match=r"vmin must be -0\.123456789 "):
        grid_scale(np.array([-0.05, 0.123456789]), (-INF, INF), vmin=-0.1)


@pytest.mark.parametrize("value_range", [None, (0.0, INF)])
def test_no_defined_values_and_a_user_vmin_name_no_defined_values(value_range):
    with pytest.raises(ValueError, match="no defined values") as error:
        grid_scale(np.array([np.nan]), value_range, vmin=0.5)
    assert "data maximum" not in str(error.value)


def test_no_defined_values_on_an_unbounded_signed_scale_name_no_defined_values():
    with pytest.raises(ValueError, match="no defined values") as error:
        grid_scale(np.array([]), (-INF, INF), vmin=-0.5)
    assert "data maximum" not in str(error.value)


def test_zero_dimensional_arrays_are_accepted_as_limits():
    scale = grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmin=np.array(0.05), vmax=np.array(0.5))
    assert (scale.vmin, scale.vmax) == (0.05, 0.5)
    assert isinstance(scale.vmin, float) and isinstance(scale.vmax, float)
    signed = grid_scale(np.array([-0.1, 0.2]), (-1.0, 1.0), vmax=np.float32(0.5))
    assert (signed.vmin, signed.vmax) == (-0.5, 0.5)


@pytest.mark.parametrize("bad", [np.array([0.5]), np.array(True), np.array("p95")])
def test_arrays_that_are_not_one_real_number_are_still_refused(bad):
    with pytest.raises((TypeError, ValueError)):
        grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmax=bad)
