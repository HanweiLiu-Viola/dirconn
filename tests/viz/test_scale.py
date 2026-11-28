import math

import numpy as np
import pytest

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


def test_degenerate_vmax_override_is_widened():
    scale = grid_scale(np.array([0.1, 0.2]), (0.0, 1.0), vmin=0.5, vmax=0.5)
    assert (scale.vmin, scale.vmax) == (0.5, 1.5)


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
