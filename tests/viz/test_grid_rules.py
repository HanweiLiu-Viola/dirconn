"""The heatmap rules of connectivity_grid, connectivity_grids and truth_comparison."""

import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PatchCollection, PathCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402

import dirconn.viz as viz  # noqa: E402
from dirconn import DTF, Connectivity, DirconnWarning, Provenance, TimeSeries  # noqa: E402
from dirconn.viz import connectivity_grid, truth_comparison  # noqa: E402
from dirconn.viz._cells import FADE_ALPHA, FADE_LEGEND  # noqa: E402
from dirconn.viz._groups import strip_extent_pt  # noqa: E402

SFREQ = 100.0


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def dtf_result():
    """A cheap real DTF fit: three nodes, short white-noise data."""
    rng = np.random.default_rng(0)
    data = TimeSeries.from_array(rng.standard_normal((3, 600)), SFREQ, names=["A", "B", "C"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        return DTF(order=2).fit(data)


def made(values, method="gc", names=None, **axes):
    """A hand-made square result of ``method`` with an undefined diagonal."""
    values = np.array(values, dtype=float)
    n = values.shape[0]
    if names is None:
        names = [f"N{k}" for k in range(n)]
    diagonal = np.eye(n, dtype=bool)
    values[diagonal] = np.nan
    return Connectivity.from_array(
        values, source=list(names), provenance=Provenance(method=method), **axes
    )


def random_result(n, method="gc", seed=0, names=None):
    rng = np.random.default_rng(seed)
    return made(rng.uniform(0.05, 1.0, (n, n)), method=method, names=names)


def every_other(n):
    """A significance mask: every other off-diagonal cell, plus the whole diagonal."""
    mask = (np.add.outer(np.arange(n), np.arange(n)) % 2).astype(bool)
    np.fill_diagonal(mask, True)  # never drawn
    return mask


def colourbar(ax):
    return ax.images[0].colorbar


def all_legends(fig):
    legends = list(fig.legends)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
        legends.extend(a for a in ax.artists if isinstance(a, Legend))
    return legends


def legend_texts(fig):
    return [t.get_text() for legend in all_legends(fig) for t in legend.get_texts()]


def stars(ax):
    return [t for t in ax.texts if t.get_text() == "*"]


def numbers(ax):
    return [t for t in ax.texts if t.get_text() != "*"]


def dots(ax):
    return [c for c in ax.collections if isinstance(c, PathCollection)]


def by_gid(artists, gid):
    return [a for a in artists if a.get_gid() == gid]


# --- colour scale ---------------------------------------------------------------------------


def test_a_dtf_fit_is_reds_from_zero_to_one(dtf_result):
    ax = connectivity_grid(dtf_result, band=(8.0, 12.0))
    image = ax.images[0]
    assert image.get_cmap().name.startswith("Reds")
    assert image.get_clim() == (0.0, 1.0)
    assert colourbar(ax).extend == "neither"  # every DTF value is inside 0..1


def test_the_extend_arrow_follows_the_data(dtf_result):
    ax = connectivity_grid(dtf_result, band=(8.0, 12.0), vmax=0.01)
    assert ax.images[0].get_clim() == (0.0, 0.01)
    assert colourbar(ax).extend == "max"


def test_gc_runs_from_zero_to_the_data_maximum():
    conn = made([[0, 0.2, 0.7], [0.1, 0, 0.3], [0.4, 0.05, 0]])
    ax = connectivity_grid(conn)
    assert ax.images[0].get_cmap().name.startswith("Reds")
    assert ax.images[0].get_clim() == (0.0, pytest.approx(0.7))


def test_the_net_direction_of_a_dtf_is_signed_from_the_data(dtf_result):
    net = dtf_result.net_direction()
    ax = connectivity_grid(net, band=(8.0, 12.0))
    drawn = net.reduce_freq((8.0, 12.0)).values[:, :, 0, 0]
    largest = np.nanmax(np.abs(drawn))
    image = ax.images[0]
    assert image.get_cmap().name.startswith("RdBu_r")
    assert image.get_clim() == (pytest.approx(-largest), pytest.approx(largest))
    assert largest < 0.9  # from the data, not the 0..1 range of the DTF


def test_vmax_p95_gives_an_extend_arrow():
    conn = random_result(10)
    ax = connectivity_grid(conn, vmax="p95")
    values = conn.values[:, :, 0, 0]
    expected = np.percentile(values[np.isfinite(values)], 95)
    assert ax.images[0].get_clim()[1] == pytest.approx(expected)
    assert colourbar(ax).extend == "max"


def test_a_given_cmap_overrides_the_default():
    ax = connectivity_grid(random_result(4), cmap="magma")
    assert ax.images[0].get_cmap().name.startswith("magma")


def test_a_wrong_user_limit_is_refused():
    with pytest.raises(ValueError, match="p95"):
        connectivity_grid(random_result(4), vmax="p90")


# --- diagonal and missing cells ---------------------------------------------------------------


def test_the_diagonal_is_light_grey_and_missing_cells_are_hatched():
    values = np.full((4, 4), 0.5)
    values[0, 2] = np.nan
    ax = connectivity_grid(made(values))
    assert to_rgba(ax.get_facecolor()) == to_rgba("white")
    (diagonal,) = by_gid(ax.images, "grid-diagonal")
    rgba = np.asarray(diagonal.get_array())
    np.testing.assert_array_equal(rgba[..., 3] > 0, np.eye(4, dtype=bool))
    grey = rgba[0, 0, :3]
    assert np.allclose(grey, grey[0]) and 0.75 < grey[0] < 0.95  # a light neutral grey
    (missing,) = by_gid(ax.collections, "grid-missing")
    assert isinstance(missing, PatchCollection)
    assert missing.get_hatch() == "////"
    assert len(missing.get_paths()) == 1  # one off-diagonal cell, one collection
    assert missing.get_paths()[0].get_extents().bounds == pytest.approx((1.5, -0.5, 1.0, 1.0))
    assert "hatched: not defined" in legend_texts(ax.figure)


def test_without_missing_cells_there_is_no_hatch_and_no_entry():
    ax = connectivity_grid(random_result(4))
    assert by_gid(ax.collections, "grid-missing") == []
    assert "hatched: not defined" not in legend_texts(ax.figure)


def test_a_rectangular_result_has_no_grey_diagonal():
    conn = Connectivity.from_array(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        source=["A", "B"],
        target=["X", "Y", "Z"],
        provenance=Provenance(method="gc"),
    )
    ax = connectivity_grid(conn)
    assert by_gid(ax.images, "grid-diagonal") == []


# --- labels ---------------------------------------------------------------------------------


def test_the_colour_bar_names_the_measure_and_the_band():
    freqs = np.array([10.0, 15.0, 20.0, 25.0])
    values = np.random.default_rng(0).uniform(0, 1, (3, 3, 4))
    conn = made(values, method="pdc", freqs=freqs)
    ax = connectivity_grid(conn, band=(13.0, 20.0))
    assert colourbar(ax).ax.get_ylabel() == "PDC, 13-20 Hz"
    ax = connectivity_grid(conn, freq=14.0)
    assert colourbar(ax).ax.get_ylabel() == "PDC, 15 Hz"


@pytest.mark.parametrize(
    ("method", "shown"),
    [("dtf", "DTF"), ("gpdc", "gPDC"), ("rpdc", "rPDC"), ("imcoh", "imcoh"), ("my_own", "my_own")],
)
def test_the_display_name_follows_the_docs_and_unknown_names_are_kept(method, shown):
    ax = connectivity_grid(random_result(3, method=method))
    assert colourbar(ax).ax.get_ylabel() == shown


def test_the_colour_bar_names_a_net_direction(dtf_result):
    ax = connectivity_grid(dtf_result.net_direction(), band=(8.0, 12.0))
    assert colourbar(ax).ax.get_ylabel() == "DTF (net direction), 8-12 Hz"


def test_a_band_already_reduced_is_named_by_its_band_not_its_centre(dtf_result):
    # like SurrogateTestResult.observed after reduce=(8, 30): one frequency, the band centre
    peak = dtf_result.reduce_freq((8.0, 30.0), how="peak_freq")
    ax = connectivity_grid(peak, freq=19.0)
    assert colourbar(ax).ax.get_ylabel() == "DTF (peak frequency), 8-30 Hz"
    plt.close("all")
    mean = dtf_result.reduce_freq((8.0, 30.0))
    assert colourbar(connectivity_grid(mean, freq=19.0)).ax.get_ylabel() == "DTF, 8-30 Hz"
    plt.close("all")
    alpha = dtf_result.reduce_freq("alpha")
    ax = connectivity_grid(alpha, freq=float(alpha.freqs[0]))
    assert colourbar(ax).ax.get_ylabel() == "DTF, alpha band"


def test_several_derivations_are_named_in_history_order(dtf_result):
    derived = dtf_result.net_direction().reduce_freq((8.0, 30.0), how="peak_freq")
    ax = connectivity_grid(derived, freq=19.0)
    assert colourbar(ax).ax.get_ylabel() == "DTF (net direction, peak frequency), 8-30 Hz"


def test_a_peak_time_is_named():
    times = np.array([0.0, 0.5, 1.0])
    values = np.random.default_rng(5).uniform(0, 1, (3, 3, 1, 3))
    peak = made(values, times=times).reduce_time((0.0, 1.0), how="peak_time")
    ax = connectivity_grid(peak, time=0.5)
    assert colourbar(ax).ax.get_ylabel().startswith("GC (peak time)")


def time_resolved(method="gc", n_times=5, freqs=None):
    times = np.linspace(0.0, 2.0, n_times)
    n_freqs = 1 if freqs is None else len(freqs)
    values = np.random.default_rng(7).uniform(0, 1, (3, 3, n_freqs, n_times))
    axes = {"times": times} if freqs is None else {"times": times, "freqs": np.asarray(freqs)}
    return made(values, method=method, **axes)


def test_a_time_span_already_reduced_is_named_by_its_span_not_its_centre():
    mean = time_resolved().reduce_time((0.5, 1.5))
    assert colourbar(connectivity_grid(mean, time=1.0)).ax.get_ylabel() == "GC, 0.5-1.5 s"
    plt.close("all")
    peak = time_resolved().reduce_time((0.0, 2.0), how="peak_time")
    assert colourbar(connectivity_grid(peak, time=1.0)).ax.get_ylabel() == "GC (peak time), 0-2 s"


def test_a_band_and_a_time_span_already_reduced_are_both_named():
    freqs = np.array([5.0, 10.0, 20.0, 30.0])
    conn = time_resolved("adtf", freqs=freqs).reduce_freq((8.0, 30.0)).reduce_time((0.0, 2.0))
    ax = connectivity_grid(conn, freq=19.0, time=1.0)
    assert colourbar(ax).ax.get_ylabel() == "ADTF, 8-30 Hz, 0-2 s"


def test_a_time_point_is_named_by_its_time_when_no_span_was_reduced():
    conn = time_resolved()
    assert colourbar(connectivity_grid(conn, time=1.0)).ax.get_ylabel() == "GC, 1 s"
    plt.close("all")
    # several segments keep several time points: each is named by its time
    two = time_resolved().reduce_time([(0.0, 0.5), (1.0, 2.0)])
    assert colourbar(connectivity_grid(two, time=1.5)).ax.get_ylabel() == "GC, 1.5 s"


def with_history(method, *steps, freqs=None):
    """A non-negative square result of ``method`` whose provenance records ``steps``."""
    n_freqs = 1 if freqs is None else len(freqs)
    values = np.random.default_rng(6).uniform(0, 1, (3, 3, n_freqs))
    for k in range(3):
        values[k, k] = np.nan
    return Connectivity.from_array(
        values,
        source=["A", "B", "C"],
        freqs=freqs,
        provenance=Provenance(method=method, history=tuple(steps)),
    )


def test_the_magnitude_of_a_signed_measure_is_named():
    ax = connectivity_grid(with_history("imcoh", {"op": "abs"}))
    assert colourbar(ax).ax.get_ylabel() == "imcoh (magnitude)"
    assert ax.images[0].get_cmap().name.startswith("Reds")  # the range rule is unchanged
    assert ax.images[0].get_clim() == (0.0, 1.0)


def test_the_magnitude_of_a_data_derived_range_is_named(dtf_result):
    from dataclasses import replace

    net = dtf_result.net_direction()
    magnitude = replace(
        net, values=np.abs(net.values), provenance=net.provenance.with_step({"op": "abs"})
    )
    ax = connectivity_grid(magnitude, band=(8.0, 12.0))
    assert colourbar(ax).ax.get_ylabel() == "DTF (net direction, magnitude), 8-12 Hz"


def test_the_magnitude_of_an_unknown_measure_is_named_and_of_a_non_negative_one_not():
    assert colourbar(connectivity_grid(with_history("mine", {"op": "abs"}))).ax.get_ylabel() == (
        "mine (magnitude)"
    )
    plt.close("all")
    once = with_history("mine", {"op": "abs"}, {"op": "abs"})
    assert colourbar(connectivity_grid(once)).ax.get_ylabel() == "mine (magnitude)"
    plt.close("all")
    assert colourbar(connectivity_grid(with_history("dtf", {"op": "abs"}))).ax.get_ylabel() == (
        "DTF"
    )


def test_the_magnitude_is_named_with_the_band_and_only_once():
    conn = with_history(
        "imcoh",
        {"op": "abs"},
        {"op": "reduce_freq", "band": [8.0, 12.0], "how": "mean", "band_name": "alpha"},
        {"op": "abs"},
        freqs=np.array([10.0]),
    )
    ax = connectivity_grid(conn, freq=10.0)
    assert colourbar(ax).ax.get_ylabel() == "imcoh (magnitude), alpha band"


@pytest.mark.parametrize(
    ("step", "shown"),
    [
        ({"step": "baseline_normalise", "how": "ratio"}, "DTF (baseline-normalised)"),
        ({"op": "time_reversal_asymmetry"}, "DTF (time-reversal asymmetry)"),
        ({"op": "degree_imbalance"}, "DTF (degree imbalance)"),
        ({"op": "abs"}, "DTF"),  # keeps the range, so it is not a derivation
        ({"op": "reduce_freq", "band": [8.0, 12.0], "how": "max"}, "DTF"),
        ({"step": "shared_order_selection"}, "DTF"),
    ],
)
def test_the_derivation_comes_from_the_steps_that_change_the_range(step, shown):
    values = np.random.default_rng(6).uniform(0, 1, (3, 3))
    np.fill_diagonal(values, np.nan)
    conn = Connectivity.from_array(
        values,
        source=["A", "B", "C"],
        provenance=Provenance(method="dtf", history=(step,)),
    )
    assert colourbar(connectivity_grid(conn)).ax.get_ylabel() == shown


def test_label_replaces_the_colour_bar_label():
    ax = connectivity_grid(random_result(3), label="Granger, 2 s window")
    assert colourbar(ax).ax.get_ylabel() == "Granger, 2 s window"


def test_there_is_no_title_unless_one_is_given():
    assert connectivity_grid(random_result(3)).get_title() == ""
    assert connectivity_grid(random_result(3), title="rest").get_title() == "rest"


def test_the_axis_labels_stay():
    ax = connectivity_grid(random_result(3))
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("target", "source")


# --- tiers by node count --------------------------------------------------------------------


def test_four_nodes_get_numbers_and_a_star_next_to_them():
    conn = random_result(4)
    mask = every_other(4)
    ax = connectivity_grid(conn, significance=mask)
    assert len(numbers(ax)) == 12  # every off-diagonal cell
    assert len(stars(ax)) == int((mask & ~np.eye(4, dtype=bool)).sum())
    assert [t.get_text() for t in ax.get_xticklabels()] == list(conn.target)
    assert all(t.get_rotation() == 0 for t in ax.get_xticklabels())


def test_ten_nodes_get_centred_stars_and_rotated_labels():
    conn = random_result(10)
    ax = connectivity_grid(conn, significance=every_other(10))
    assert numbers(ax) == []
    assert len(stars(ax)) == 50
    assert len(ax.get_xticklabels()) == 10
    assert all(t.get_rotation() == 90 for t in ax.get_xticklabels())


def test_thirty_nodes_get_dots_and_smaller_tick_labels():
    conn = random_result(30)
    ax = connectivity_grid(conn, significance=every_other(30))
    assert len(ax.texts) == 0
    (scatter,) = dots(ax)
    assert len(scatter.get_offsets()) == 450
    assert len(ax.get_yticklabels()) == 30
    assert ax.get_yticklabels()[0].get_fontsize() == pytest.approx(6.0)
    assert all(t.get_rotation() == 90 for t in ax.get_xticklabels())


def test_a_hundred_nodes_get_no_marks_and_no_tick_labels():
    conn = random_result(100)
    ax = connectivity_grid(conn, significance=every_other(100))
    assert len(ax.texts) == 0 and dots(ax) == []
    assert by_gid(ax.images, "grid-fade") == [] and len(ax.images) == 2  # matrix + diagonal
    assert list(ax.get_xticks()) == [] and list(ax.get_yticks()) == []
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("target", "source")
    assert not any("significant" in text for text in legend_texts(ax.figure))


def test_a_hundred_nodes_draw_dots_or_fade_on_request():
    conn = random_result(100)
    ax = connectivity_grid(conn, significance=every_other(100), significance_style="dot")
    assert len(dots(ax)) == 1
    assert any("significant" in text for text in legend_texts(ax.figure))
    plt.close("all")
    ax = connectivity_grid(conn, significance=every_other(100), significance_style="fade")
    assert len(ax.images) == 3  # matrix, diagonal, fade overlay
    assert any(text.startswith(FADE_LEGEND) for text in legend_texts(ax.figure))


@pytest.mark.parametrize(
    ("names", "rotation"),
    [(["A", "B", "C"], 0), (["Fz", "Cz", "Pz4x"], 0), (["Fz", "Cz", "precuneus"], 90)],
)
def test_small_matrices_rotate_only_long_labels(names, rotation):
    ax = connectivity_grid(random_result(3, names=names))
    assert all(t.get_rotation() == rotation for t in ax.get_xticklabels())


def test_annotate_forces_the_numbers_on_or_off():
    ax = connectivity_grid(random_result(10), annotate=True)
    assert len(numbers(ax)) == 90
    plt.close("all")
    ax = connectivity_grid(random_result(4), annotate=False)
    assert len(ax.texts) == 0
    with pytest.raises(ValueError, match="annotate"):
        connectivity_grid(random_result(4), annotate="yes")


def test_an_unknown_significance_style_is_refused():
    with pytest.raises(ValueError, match="significance_style"):
        connectivity_grid(random_result(4), significance=every_other(4), significance_style="x")


# --- significance ---------------------------------------------------------------------------


def test_a_source_by_target_mask_is_used_as_it_is_and_the_diagonal_never_marked():
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 1] = mask[2, 2] = True
    ax = connectivity_grid(random_result(4), significance=mask, annotate=False)
    (star,) = stars(ax)
    x, y = star.get_position()
    assert (round(x), round(y)) == (1, 0)  # row 0, column 1
    assert "* significant" in legend_texts(ax.figure)


def spectral(n_freqs=4, times=None):
    freqs = np.arange(1, n_freqs + 1) * 5.0
    n_times = 1 if times is None else len(times)
    values = np.random.default_rng(1).uniform(0, 1, (3, 3, n_freqs, n_times))
    return made(values, method="dtf", freqs=freqs, times=times)


def test_a_full_shape_mask_is_sliced_at_the_chosen_frequency():
    conn = spectral()
    mask = np.zeros(conn.values.shape, dtype=bool)
    mask[0, 1, 2, 0] = True  # only at 15 Hz
    assert len(stars(connectivity_grid(conn, freq=15.0, significance=mask))) == 1
    plt.close("all")
    assert stars(connectivity_grid(conn, freq=10.0, significance=mask)) == []


def test_a_full_shape_mask_is_sliced_at_the_chosen_time():
    conn = spectral(times=np.array([0.0, 0.5, 1.0]))
    mask = np.zeros(conn.values.shape, dtype=bool)
    mask[1, 0, 3, 2] = True
    assert len(stars(connectivity_grid(conn, freq=20.0, time=1.0, significance=mask))) == 1
    plt.close("all")
    assert stars(connectivity_grid(conn, freq=20.0, time=0.5, significance=mask)) == []


def test_a_band_needs_a_mask_of_the_band_reduced_result():
    conn = spectral()
    full = np.ones(conn.values.shape, dtype=bool)
    with pytest.raises(ValueError, match="reduce_freq"):
        connectivity_grid(conn, band=(5.0, 15.0), significance=full)
    reduced = np.zeros((3, 3, 1, 1), dtype=bool)
    reduced[2, 0] = True
    ax = connectivity_grid(conn, band=(5.0, 15.0), significance=reduced)
    assert len(stars(ax)) == 1


def test_a_band_mask_of_a_time_resolved_result_is_sliced_at_the_chosen_time():
    conn = spectral(times=np.array([0.0, 0.5, 1.0]))
    reduced = np.zeros((3, 3, 1, 3), dtype=bool)
    reduced[1, 0, 0, 2] = True  # only at 1 s
    ax = connectivity_grid(conn, band=(5.0, 15.0), time=1.0, significance=reduced)
    assert len(stars(ax)) == 1
    plt.close("all")
    assert stars(connectivity_grid(conn, band=(5.0, 15.0), time=0.0, significance=reduced)) == []


def test_a_mask_of_another_shape_names_both_shapes():
    with pytest.raises(ValueError, match=r"\(3, 4\).*\(3, 3"):
        connectivity_grid(random_result(3), significance=np.zeros((3, 4), dtype=bool))


def test_a_test_result_gives_the_mask_and_names_the_correction():
    from dirconn import GC
    from dirconn.stats.analytic import analytic_gc_test

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3, 300))
    x[:, 1, 1:] += 0.8 * x[:, 0, :-1]  # channel 0 drives channel 1 at lag 1
    data = TimeSeries.from_array(x, SFREQ, segmentation="epoched")
    result = analytic_gc_test(GC(order=2), data, alpha=0.01)
    ax = connectivity_grid(result.observed, significance=result)
    expected = result.significant()[:, :, 0, 0]
    assert expected.any()
    assert len(stars(ax)) == int(expected.sum())
    assert "* significant\n(FDR-BH, α = 0.01)" in legend_texts(ax.figure)  # two lines: narrow


class FakeTest:
    """Anything with ``alpha`` and ``significant()`` counts as a test result."""

    alpha = 0.05

    def __init__(self, mask):
        self.mask = mask

    def significant(self, alpha=None, method="fdr_bh"):
        return self.mask


def test_a_fake_test_result_on_a_spectrum_is_sliced_too():
    conn = spectral()
    mask = np.zeros(conn.values.shape, dtype=bool)
    mask[0, 2, 1, 0] = True
    ax = connectivity_grid(conn, freq=10.0, significance=FakeTest(mask))
    assert len(stars(ax)) == 1
    assert "* significant\n(FDR-BH, α = 0.05)" in legend_texts(ax.figure)


@pytest.mark.parametrize(
    ("style", "text"),
    [
        ("star", "* significant\n(FDR-BH, α = 0.05)"),
        ("dot", "significant\n(FDR-BH, α = 0.05)"),
        ("fade", "faded: not significant\n(FDR-BH, α = 0.05)"),
    ],
)
def test_the_test_detail_of_a_legend_entry_is_on_a_second_line(style, text):
    conn = random_result(4)
    ax = connectivity_grid(conn, significance=FakeTest(every_other(4)), significance_style=style)
    assert text in legend_texts(ax.figure)


def test_fade_says_what_faded_means():
    ax = connectivity_grid(random_result(4), significance=every_other(4), significance_style="fade")
    assert any(text.startswith(FADE_LEGEND) for text in legend_texts(ax.figure))
    assert stars(ax) == []


def fade_swatch(fig):
    for legend in all_legends(fig):
        for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
            if text.get_text().startswith(FADE_LEGEND):
                return np.asarray(to_rgba(handle.get_facecolor())[:3])
    raise AssertionError("no fade entry")


@pytest.mark.parametrize("method", ["imcoh", "gc"])  # RdBu_r and Reds
def test_the_fade_swatch_is_a_visibly_coloured_faded_cell(method):
    values = np.random.default_rng(7).uniform(-1, 1, (4, 4))
    conn = made(values if method == "imcoh" else np.abs(values), method=method)
    ax = connectivity_grid(conn, significance=every_other(4), significance_style="fade")
    swatch = fade_swatch(ax.figure)
    luminance = float(swatch @ [0.2126, 0.7152, 0.0722])
    assert luminance < 0.85, swatch  # not near-white
    strong = np.asarray(ax.images[0].get_cmap()(0.85)[:3])
    np.testing.assert_allclose(swatch, (1 - FADE_ALPHA) * strong + FADE_ALPHA)  # as the overlay


# --- groups ---------------------------------------------------------------------------------


def test_groups_reorder_rows_columns_labels_and_marks():
    conn = random_result(4, names=["A", "B", "C", "D"])
    groups = {"A": "g2", "B": "g1", "C": "g2", "D": "g1"}
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 1] = True  # A -> B
    ax = connectivity_grid(
        conn, groups=groups, groups_title="lobe", significance=mask, annotate=False
    )
    order = [0, 2, 1, 3]  # A, C (g2), then B, D (g1)
    drawn = np.ma.getdata(ax.images[0].get_array())
    np.testing.assert_array_equal(drawn, conn.values[:, :, 0, 0][np.ix_(order, order)])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "C", "B", "D"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "C", "B", "D"]
    (star,) = stars(ax)
    x, y = star.get_position()
    assert (round(x), round(y)) == (2, 0)  # row A, column B after reordering
    assert len(by_gid(ax.lines, "group-strip")) == 4  # two groups, left and top
    texts = legend_texts(ax.figure)
    assert "g1" in texts and "g2" in texts
    titles = [legend.get_title().get_text() for legend in all_legends(ax.figure)]
    assert "lobe" in titles


def test_large_matrices_with_groups_label_the_group_centres():
    yeo = ["Visual", "Somatomotor", "Default"]
    names = [f"r{k}" for k in range(90)]
    groups = {name: yeo[k // 30] for k, name in enumerate(names)}
    ax = connectivity_grid(random_result(90, names=names), groups=groups)
    assert list(ax.get_xticks()) == [14.5, 44.5, 74.5]
    assert [t.get_text() for t in ax.get_xticklabels()] == yeo
    assert [t.get_text() for t in ax.get_yticklabels()] == yeo


def test_groups_need_the_same_sources_and_targets():
    conn = Connectivity.from_array(
        np.ones((2, 3)), source=["A", "B"], target=["X", "Y", "Z"], provenance=Provenance("gc")
    )
    with pytest.raises(ValueError, match="same"):
        connectivity_grid(conn, groups={"A": "a", "B": "a", "X": "b", "Y": "b", "Z": "b"})


def test_group_colours_must_name_every_group():
    conn = random_result(3, names=["A", "B", "C"])
    with pytest.raises(ValueError, match="'b'"):
        connectivity_grid(conn, groups={"A": "a", "B": "b", "C": "a"}, group_colours={"a": "red"})


def test_a_title_clears_the_top_strip():
    conn = random_result(4, names=["A", "B", "C", "D"])
    groups = {"A": "a", "B": "a", "C": "b", "D": "b"}
    ax = connectivity_grid(conn, groups=groups, title="rest")
    fig = ax.figure
    fig.canvas.draw()
    title = ax.title.get_window_extent()
    strip_top = ax.get_window_extent().y1 + strip_extent_pt() * fig.dpi / 72
    assert title.y0 >= strip_top - 0.5


@pytest.mark.parametrize("n", [4, 10, 30, 120])
def test_a_figure_it_makes_with_groups_keeps_the_y_label_clear_of_the_edge(n):
    yeo = ["Visual", "Somatomotor", "Dorsal Attention", "Ventral Attention", "Default"]
    names = [f"region{k}" for k in range(n)]
    groups = {name: yeo[k * len(yeo) // n] for k, name in enumerate(names)}
    ax = connectivity_grid(random_result(n, names=names), groups=groups, groups_title="Yeo-7")
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label = ax.yaxis.label.get_window_extent(renderer)
    assert fig.bbox.x0 <= label.x0 and label.x1 <= fig.bbox.x1
    assert fig.bbox.y0 <= label.y0 and label.y1 <= fig.bbox.y1
    # more than the 0.04 in a constrained layout leaves at the edge when it runs out of width
    assert label.x0 - fig.bbox.x0 >= 0.1 * fig.dpi
    for legend in all_legends(fig):
        box = legend.get_window_extent(renderer)
        assert box.x1 <= fig.bbox.x1 and box.x0 >= fig.bbox.x0


def test_the_top_strip_stays_inside_a_figure_it_makes_without_a_title():
    yeo = ["Visual", "Somatomotor", "Default"]
    names = [f"r{k}" for k in range(120)]
    groups = {name: yeo[k // 40] for k, name in enumerate(names)}
    ax = connectivity_grid(random_result(120, names=names), groups=groups)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    strips = [line for line in by_gid(ax.lines, "group-strip") if line.get_ydata()[0] == 1]
    assert strips
    stroke = strips[0].get_linewidth() * fig.dpi / 72
    top = max(line.get_window_extent(renderer).y1 for line in strips) + stroke / 2
    assert top <= fig.bbox.y1


# --- connectivity_grids ---------------------------------------------------------------------


def test_several_results_share_one_colour_bar():
    first = random_result(4, method="gc", seed=0)
    second = made(np.random.default_rng(2).uniform(0, 3.0, (4, 4)), method="gc")
    axes = viz.connectivity_grids([first, second], ["rest", "task"])
    assert isinstance(axes, np.ndarray) and axes.shape == (2,)
    fig = axes[0].figure
    assert len(fig.axes) == 3  # two panels and one colour bar
    assert [ax.get_title() for ax in axes] == ["rest", "task"]
    top = np.nanmax(second.values)
    assert axes[0].images[0].get_clim() == (0.0, pytest.approx(top))
    assert axes[1].images[0].get_clim() == (0.0, pytest.approx(top))
    bar = [ax for ax in fig.axes if ax not in list(axes)][0]
    assert bar.get_ylabel() == "GC"


def test_panel_names_default_to_the_display_names(dtf_result):
    from dataclasses import replace

    pdc = replace(dtf_result, provenance=replace(dtf_result.provenance, method="pdc"))
    axes = viz.connectivity_grids([dtf_result, pdc], band=(8.0, 12.0))
    assert [ax.get_title() for ax in axes] == ["DTF", "PDC"]
    bar = [ax for ax in axes[0].figure.axes if ax not in list(axes)][0]
    assert bar.get_ylabel() == "DTF / PDC, 8-12 Hz"  # same finite range (0, 1): one bar


def test_identical_default_panel_names_take_each_panel_s_slice_note():
    freqs = np.array([21.5])
    full = made(np.random.default_rng(8).uniform(0, 1, (3, 3, 1)), method="dtf", freqs=freqs)
    band = {"op": "reduce_freq", "band": [13.0, 30.0], "how": "mean", "band_name": "beta"}
    beta = Connectivity.from_array(
        full.values,
        source=full.source,
        freqs=freqs,
        provenance=Provenance(method="dtf", history=(band,)),
    )
    axes = viz.connectivity_grids([full, beta], freq=21.5)
    assert [ax.get_title() for ax in axes] == ["DTF, 21.5 Hz", "DTF, beta band"]
    plt.close("all")
    axes = viz.connectivity_grids([full, beta], ["one", "two"], freq=21.5)
    assert [ax.get_title() for ax in axes] == ["one", "two"]  # names= always win


def test_default_panel_names_stay_short_when_nothing_tells_them_apart():
    a, b = random_result(3, seed=1), random_result(3, seed=2)
    axes = viz.connectivity_grids([a, b])
    assert [ax.get_title() for ax in axes] == ["GC", "GC"]  # no note that differs


def test_grids_forward_the_colour_limits_and_map():
    a, b = random_result(4), random_result(4, seed=3)
    axes = viz.connectivity_grids([a, b], vmax=0.5)
    assert [ax.images[0].get_clim() for ax in axes] == [(0.0, 0.5), (0.0, 0.5)]
    plt.close("all")
    axes = viz.connectivity_grids([a, b], cmap="magma")
    assert all(ax.images[0].get_cmap().name.startswith("magma") for ax in axes)


def test_grids_take_a_figure_size():
    a, b = random_result(4), random_result(4, seed=3)
    axes = viz.connectivity_grids([a, b], figsize=(9.0, 3.0))
    assert tuple(axes[0].figure.get_size_inches()) == (9.0, 3.0)
    plt.close("all")
    default = viz.connectivity_grids([a, b])  # unchanged: 3.4 in per column + 1.6, 3.2 + 0.8
    assert tuple(default[0].figure.get_size_inches()) == pytest.approx((8.4, 4.0))


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [4, 30, 120])
def test_grids_with_groups_keep_the_y_labels_clear_of_the_edge(n, count):
    yeo = ["Visual", "Somatomotor", "Dorsal Attention", "Ventral Attention", "Default"]
    names = [f"region{k}" for k in range(n)]
    groups = {name: yeo[k * len(yeo) // n] for k, name in enumerate(names)}
    results = [random_result(n, names=names, seed=seed) for seed in range(count)]
    axes = viz.connectivity_grids(results, groups=groups, groups_title="Yeo-7")
    fig = axes[0].figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        label = ax.yaxis.label.get_window_extent(renderer)
        assert label.x0 - fig.bbox.x0 >= 0.1 * fig.dpi  # not at the 0.04 in layout pad
    for legend in all_legends(fig):
        box = legend.get_window_extent(renderer)
        assert box.x0 >= fig.bbox.x0 and box.x1 <= fig.bbox.x1


def test_an_explicit_figure_size_wins_over_the_groups_default():
    names = ["A", "B", "C", "D"]
    groups = {"A": "a", "B": "a", "C": "b", "D": "b"}
    results = [random_result(4, names=names), random_result(4, names=names, seed=3)]
    axes = viz.connectivity_grids(results, groups=groups, figsize=(9.0, 3.0))
    assert tuple(axes[0].figure.get_size_inches()) == (9.0, 3.0)


def test_results_with_different_ranges_cannot_share_a_bar(dtf_result):
    gc = random_result(3)
    with pytest.raises(ValueError, match=r"DTF.*GC|GC.*DTF"):
        viz.connectivity_grids([dtf_result, gc], band=(8.0, 12.0))


def test_unbounded_ranges_of_different_measures_do_not_share_a_bar():
    gc, rpdc = random_result(3, method="gc"), random_result(3, method="rpdc", seed=1)
    with pytest.raises(ValueError, match=r"GC: \(0, inf\).*rPDC: \(0, inf\)"):
        viz.connectivity_grids([gc, rpdc])


def test_different_derivations_of_one_measure_do_not_share_a_bar(dtf_result):
    net = dtf_result.net_direction().reduce_freq((8.0, 30.0))
    peak = dtf_result.reduce_freq((8.0, 30.0), how="peak_freq")
    with pytest.raises(ValueError, match=r"DTF \(net direction\).*DTF \(peak frequency\)"):
        viz.connectivity_grids([net, peak], freq=19.0)


def test_the_same_derivation_of_one_measure_shares_a_bar(dtf_result):
    net = dtf_result.net_direction()
    axes = viz.connectivity_grids([net, net], ["rest", "task"], band=(8.0, 12.0))
    bar = [ax for ax in axes[0].figure.axes if ax not in list(axes)][0]
    assert bar.get_ylabel() == "DTF (net direction), 8-12 Hz"


def test_two_unknown_ranges_share_a_bar_only_for_the_same_measure():
    a = random_result(3, method="mine")
    b = random_result(3, method="yours")
    with pytest.raises(ValueError, match="mine"):
        viz.connectivity_grids([a, b])
    axes = viz.connectivity_grids([a, random_result(3, method="mine", seed=4)])
    assert len(axes) == 2


def test_names_must_match_the_results():
    with pytest.raises(ValueError, match="names"):
        viz.connectivity_grids([random_result(3), random_result(3)], ["one"])


def test_grids_take_one_significance_per_result():
    a, b = random_result(4), random_result(4, seed=3)
    axes = viz.connectivity_grids([a, b], significance=[every_other(4), None])
    assert len(stars(axes[0])) == 8 and stars(axes[1]) == []
    with pytest.raises(ValueError, match="one per result"):
        viz.connectivity_grids([a, b], significance=[every_other(4)])


# --- truth_comparison -----------------------------------------------------------------------


def truth_and_estimate():
    truth = made([[0, 1, 0], [0, 0, 1], [0, 0, 0]], method="truth", names=["A", "B", "C"])
    estimate = made(
        [[0, 0.6, 0.1], [0.05, 0, 0.4], [0.1, 0.2, 0]], method="dtf", names=["A", "B", "C"]
    )
    return truth, estimate


def test_the_truth_panel_has_two_colours_a_legend_and_no_colour_bar():
    truth, estimate = truth_and_estimate()
    left, right = truth_comparison(estimate, truth=truth)
    image = left.images[0]
    assert to_rgba(image.get_cmap()(image.norm(0.0))) == to_rgba("white")
    assert to_rgba(image.get_cmap()(image.norm(1.0))) == to_rgba("0.3")
    assert len(by_gid(left.images, "grid-diagonal")) == 1
    assert [t.get_text() for t in left.get_legend().get_texts()] == [
        "no connection",
        "true connection",
    ]
    assert image.colorbar is None
    assert len(left.texts) == 0
    fig = left.figure
    assert len(fig.axes) == 3  # truth, estimate and the estimate's colour bar
    assert left.get_title() == "" and right.get_title() == ""


def test_the_estimate_panel_follows_the_grid_rules_and_takes_its_options():
    truth, estimate = truth_and_estimate()
    left, right = truth_comparison(estimate, truth=truth)
    assert right.images[0].get_cmap().name.startswith("Reds")
    assert right.images[0].get_clim() == (0.0, 1.0)
    assert len(numbers(right)) == 6
    plt.close("all")
    left, right = truth_comparison(estimate, truth=truth, annotate=False, label="estimate")
    assert len(right.texts) == 0
    assert colourbar(right).ax.get_ylabel() == "estimate"


def test_groups_apply_to_both_panels():
    truth, estimate = truth_and_estimate()
    groups = {"A": "x", "B": "y", "C": "x"}
    left, right = truth_comparison(estimate, truth=truth, groups=groups)
    for ax in (left, right):
        assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "C", "B"]
        assert len(by_gid(ax.lines, "group-strip")) == 4
    order = [0, 2, 1]
    np.testing.assert_array_equal(
        np.ma.getdata(left.images[0].get_array()), truth.values[:, :, 0, 0][np.ix_(order, order)]
    )


# --- legends never overlap ------------------------------------------------------------------


def overlaps(a, b):
    return a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5


def check_legends_clear(fig, panels, inside=True):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = all_legends(fig)
    assert legends
    others = []
    for ax in panels:
        others.append(ax.get_window_extent())
        others += [t.get_window_extent() for t in ax.get_xticklabels() if t.get_text()]
        others += [t.get_window_extent() for t in ax.get_yticklabels() if t.get_text()]
    for ax in fig.axes:
        if ax not in panels:  # colour bars, with their ticks and label, without their legend
            others.append(ax.get_tightbbox(renderer, bbox_extra_artists=[]))
    boxes = [legend.get_window_extent(renderer) for legend in legends]
    if inside:  # a figure the function made has a constrained layout that makes room
        for box in boxes:
            assert fig.bbox.x0 - 0.5 <= box.x0 and box.x1 <= fig.bbox.x1 + 0.5, box
            assert fig.bbox.y0 - 0.5 <= box.y0 and box.y1 <= fig.bbox.y1 + 0.5, box
    for box in boxes:
        for other in others:
            assert not overlaps(box, other), (box, other)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not overlaps(a, b), (a, b)


def legend_case(n=10):
    names = [f"region{k}" for k in range(n)]
    values = np.random.default_rng(0).uniform(0, 1, (n, n))
    values[0, 3] = np.nan
    conn = made(values, names=names)
    groups = {name: ("Visual" if k < n // 2 else "Default") for k, name in enumerate(names)}
    return conn, groups, every_other(n)


@pytest.mark.parametrize("n", [4, 10, 30])
def test_legends_clear_the_matrix_ticks_and_colour_bar_in_a_figure_it_makes(n):
    conn, groups, mask = legend_case(n)
    ax = connectivity_grid(conn, significance=mask, groups=groups, groups_title="network")
    check_legends_clear(ax.figure, [ax])


@pytest.mark.parametrize("colorbar", [True, False])
def test_legends_clear_everything_on_given_axes(colorbar):
    conn, groups, mask = legend_case(10)
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    connectivity_grid(conn, ax=ax, significance=mask, groups=groups, colorbar=colorbar)
    check_legends_clear(fig, [ax], inside=False)  # no layout engine: nothing makes room


@pytest.mark.parametrize("style", ["star", "fade"])  # "fade" has the longest entry
@pytest.mark.parametrize("n", [4, 10])
def test_legends_clear_the_colour_bar_in_a_tall_narrow_figure(n, style):
    conn, groups, mask = legend_case(n)
    fig, ax = plt.subplots(figsize=(4.0, 10.0))
    connectivity_grid(
        conn, ax=ax, significance=FakeTest(mask), significance_style=style, groups=groups
    )
    check_legends_clear(fig, [ax], inside=False)


@pytest.mark.parametrize("n", [4, 10])
def test_legends_clear_everything_in_a_figure_it_makes_resized_tall_and_narrow(n):
    conn, groups, mask = legend_case(n)
    ax = connectivity_grid(
        conn, significance=FakeTest(mask), significance_style="fade", groups=groups
    )
    ax.figure.set_size_inches(4.0, 10.0)
    check_legends_clear(ax.figure, [ax])
    assert ax.get_window_extent().width > 100  # the layout did not squeeze the matrix away


@pytest.mark.parametrize("n", [4, 10])
def test_long_legends_keep_the_matrix_size_on_axes_of_a_constrained_figure(n):
    conn, _, mask = legend_case(n)
    plain, plain_axes = plt.subplots(1, 2, layout="constrained")  # default size
    for ax in plain_axes:
        connectivity_grid(conn, ax=ax)  # only the short "hatched" entry
    plain.canvas.draw()
    width = min(ax.get_window_extent().width for ax in plain_axes)  # set by ticks and bar
    fig, axes = plt.subplots(1, 2, layout="constrained")
    for ax in axes:
        connectivity_grid(conn, ax=ax, significance=FakeTest(mask), significance_style="fade")
    check_legends_clear(fig, list(axes))  # inside the figure, clear of both colour bars
    assert width > 140
    assert all(ax.get_window_extent().width >= width - 1 for ax in axes)  # the legend costs 0


@pytest.mark.parametrize("n", [4, 10])
def test_star_legends_stay_inside_a_constrained_figure_on_its_axes(n):
    conn, _, mask = legend_case(n)
    fig, axes = plt.subplots(1, 2, layout="constrained")
    for ax in axes:
        connectivity_grid(conn, ax=ax, significance=FakeTest(mask), significance_style="star")
    check_legends_clear(fig, list(axes))


@pytest.mark.parametrize("fake", [False, True])
@pytest.mark.parametrize("n", [4, 10])
def test_legends_clear_the_colour_bar_on_axes_of_a_tall_constrained_figure(n, fake):
    conn, groups, mask = legend_case(n)
    fig = plt.figure(figsize=(4.0, 10.0), layout="constrained")
    ax = fig.add_subplot()
    if fake:
        connectivity_grid(
            conn, ax=ax, significance=FakeTest(mask), significance_style="fade", groups=groups
        )
    else:
        connectivity_grid(conn, ax=ax, significance=mask, groups=groups)
    check_legends_clear(fig, [ax])


def test_legends_clear_everything_in_several_panels():
    conn, groups, mask = legend_case(10)
    axes = viz.connectivity_grids(
        [conn, conn], ["a", "b"], significance=[mask, mask], groups=groups, groups_title="net"
    )
    check_legends_clear(axes[0].figure, list(axes))


def test_legends_clear_everything_in_a_truth_comparison():
    truth, estimate = truth_and_estimate()
    left, right = truth_comparison(estimate, truth=truth, significance=every_other(3))
    check_legends_clear(left.figure, [left, right])
