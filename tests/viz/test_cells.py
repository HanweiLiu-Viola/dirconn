import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Annotation  # noqa: E402

from dirconn.viz._cells import (  # noqa: E402
    FADE_LEGEND,
    Tier,
    draw_cells,
    format_value,
    ink,
    resolve_significance,
    tier,
)

MINUS = "−"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def matrix3():
    values = np.array([[np.nan, 0.66, 0.0048], [0.4, np.nan, -0.0018], [0.15, 0.9, np.nan]])
    return values


def drawn(matrix, **kwargs):
    fig, ax = plt.subplots()
    cmap = matplotlib.colormaps["RdBu_r"]
    norm = Normalize(-1.0, 1.0)
    ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm)
    draw_cells(ax, matrix, cmap=cmap, norm=norm, **kwargs)
    return fig, ax


def numbers_of(ax):
    return [t for t in ax.texts if not isinstance(t, Annotation) and t.get_text() != "*"]


def stars_of(ax):
    return [t for t in ax.texts if t.get_text() == "*"]


class TestFormatValue:
    @pytest.mark.parametrize(
        ("value", "text"),
        [
            (0.66, "0.66"),
            (0.4, "0.40"),
            (0.0048, "0.0048"),
            (-0.0018, f"{MINUS}0.0018"),
            (0.00053, "<0.001"),
            (-0.0005, f">{MINUS}0.001"),
            (0.0, "0"),
            (-0.0, "0"),
            (0.15, "0.15"),
            (1.0, "1.00"),
            (12.345, "12.35"),
            (-0.66, f"{MINUS}0.66"),
            (0.001, "0.0010"),
            (0.0995, "0.10"),
        ],
    )
    def test_two_significant_digits_at_least_two_decimals(self, value, text):
        assert format_value(value) == text

    def test_tiny_negative_is_never_minus_zero(self):
        text = format_value(-0.00001)
        assert text == f">{MINUS}0.001"
        assert not text.startswith(("-0", f"{MINUS}0"))

    def test_ascii_minus_never_appears(self):
        for value in (-0.0018, -0.0005, -0.4, -12.3):
            assert "-" not in format_value(value)

    def test_nan_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            format_value(float("nan"))


class TestTier:
    @pytest.mark.parametrize("n", [1, 4, 6])
    def test_small_numbers_and_star_next_to_them(self, n):
        assert tier(n) == Tier(
            numbers=True, mark="star_number", rotate_x=0, tick_fontsize=None, tick_labels=True
        )

    @pytest.mark.parametrize("n", [7, 20])
    def test_medium_centred_star_rotated_labels(self, n):
        assert tier(n) == Tier(
            numbers=False, mark="star_centre", rotate_x=90, tick_fontsize=None, tick_labels=True
        )

    @pytest.mark.parametrize("n", [21, 40, 60])
    def test_large_dot_and_smaller_ticks(self, n):
        t = tier(n)
        assert (t.numbers, t.mark, t.rotate_x, t.tick_labels) == (False, "dot", 90, True)
        assert t.tick_fontsize == pytest.approx(max(4.0, 9.0 - n / 10))

    def test_tick_font_size_floor(self):
        assert tier(60).tick_fontsize == pytest.approx(4.0)
        assert tier(21).tick_fontsize == pytest.approx(6.9)

    @pytest.mark.parametrize("n", [61, 120])
    def test_very_large_nothing_by_default(self, n):
        t = tier(n)
        assert (t.numbers, t.mark, t.tick_labels) == (False, "none", False)

    def test_zero_nodes_rejected(self):
        with pytest.raises(ValueError):
            tier(0)


class TestInk:
    def test_white_on_dark(self):
        assert ink((0.4, 0.0, 0.0)) == "white"
        assert ink((0.4, 0.0, 0.0, 1.0)) == "white"

    def test_near_black_on_light(self):
        assert ink((1.0, 0.95, 0.95)) == "0.1"
        assert ink((1.0, 0.95, 0.95, 1.0)) == "0.1"


class TestResolveSignificance:
    def test_plain_mask(self):
        mask = np.array([[False, True], [False, False]])
        out, legend = resolve_significance(mask)
        np.testing.assert_array_equal(out, mask)
        assert out.dtype == bool
        assert legend == "* significant"

    def test_object_with_significant(self):
        mask = np.zeros((2, 2, 1, 1), dtype=bool)
        mask[0, 1] = True

        class Fake:
            alpha = 0.05

            def significant(self, alpha=None, method="fdr_bh"):
                assert method == "fdr_bh" and alpha is None
                return mask

        out, legend = resolve_significance(Fake())
        np.testing.assert_array_equal(out, mask)
        assert legend == "* significant (FDR-BH, α = 0.05)"

    def test_real_test_result(self):
        from dirconn import GC
        from dirconn.stats.analytic import analytic_gc_test
        from tests.helpers import coupled

        result = analytic_gc_test(GC(order=2), coupled(n_trials=4, n_times=100), alpha=0.01)
        out, legend = resolve_significance(result)
        np.testing.assert_array_equal(out, result.significant())
        assert legend == "* significant (FDR-BH, α = 0.01)"

    @pytest.mark.parametrize("bad", [np.zeros((2, 2)), [[0.1, 0.2]], "mask", None])
    def test_anything_else_is_a_type_error(self, bad):
        with pytest.raises(TypeError):
            resolve_significance(bad)


class TestDrawNumbers:
    def test_one_number_per_defined_cell(self):
        matrix = matrix3()
        _, ax = drawn(matrix, numbers=True, significant=None, mark="none")
        texts = numbers_of(ax)
        assert len(texts) == 6
        positions = {t.get_position() for t in texts}
        for i, j in zip(*np.nonzero(np.isnan(matrix)), strict=True):
            assert (j, i) not in positions
        by_position = {t.get_position(): t.get_text() for t in texts}
        assert by_position[(1, 0)] == "0.66"
        assert by_position[(2, 1)] == f"{MINUS}0.0018"

    def test_ink_follows_the_cell_colour(self):
        matrix = np.array([[np.nan, 0.95], [0.05, np.nan]])
        _, ax = drawn(matrix, numbers=True, significant=None, mark="none")
        colour = {t.get_position(): t.get_color() for t in numbers_of(ax)}
        assert colour[(1, 0)] == "white"  # dark red end of RdBu_r
        assert colour[(0, 1)] == "0.1"  # pale centre

    def test_star_sits_right_of_the_number(self):
        matrix = matrix3()
        significant = np.zeros((3, 3), dtype=bool)
        significant[1, 2] = True  # the longest number, -0.0018
        significant[0, 0] = True  # undefined: never marked
        fig, ax = drawn(matrix, numbers=True, significant=significant, mark="star")
        stars = stars_of(ax)
        assert len(stars) == 1
        star = stars[0]
        assert isinstance(star, Annotation)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        number = star.xycoords
        assert number.get_text() == f"{MINUS}0.0018"
        assert star.get_window_extent(renderer).x0 >= number.get_window_extent(renderer).x1 - 0.5

    def test_no_double_stars(self):
        matrix = matrix3()
        significant = ~np.isnan(matrix)
        _, ax = drawn(matrix, numbers=True, significant=significant, mark="star")
        assert all(t.get_text() == "*" for t in stars_of(ax))
        assert len(stars_of(ax)) == 6


class TestDrawMarks:
    def test_centred_star_without_numbers(self):
        matrix = matrix3()
        significant = np.zeros((3, 3), dtype=bool)
        significant[0, 1] = True
        _, ax = drawn(matrix, numbers=False, significant=significant, mark="star")
        assert numbers_of(ax) == []
        stars = stars_of(ax)
        assert len(stars) == 1
        x, y = stars[0].get_position()
        assert x == 1
        assert y == pytest.approx(0.12)
        assert stars[0].get_horizontalalignment() == "center"

    def test_dot_per_significant_cell(self):
        matrix = matrix3()
        significant = np.array([[True, True, False], [False, False, True], [False, True, False]])
        _, ax = drawn(matrix, numbers=False, significant=significant, mark="dot")
        assert stars_of(ax) == []
        assert len(ax.collections) == 1
        offsets = np.asarray(ax.collections[0].get_offsets())
        # (0, 0) is undefined and gets no dot
        assert sorted(map(tuple, offsets.tolist())) == [(1.0, 0.0), (1.0, 2.0), (2.0, 1.0)]
        assert ax.get_xlim() == pytest.approx((-0.5, 2.5))  # the marks do not move the image
        assert ax.get_ylim() == pytest.approx((2.5, -0.5))

    def test_fade_covers_non_significant_defined_cells(self):
        matrix = matrix3()
        significant = np.zeros((3, 3), dtype=bool)
        significant[0, 1] = True
        significant[2, 0] = True
        _, ax = drawn(matrix, numbers=False, significant=significant, mark="fade")
        patches = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(patches) == 4  # six defined cells, two significant
        assert all(p.get_alpha() == pytest.approx(0.6) for p in patches)
        corners = {p.get_xy() for p in patches}
        assert (0.5, -0.5) not in corners  # cell (0, 1)
        assert (-0.5, 1.5) not in corners  # cell (2, 0)
        assert (1.5, -0.5) in corners  # cell (0, 2)
        assert stars_of(ax) == []
        assert FADE_LEGEND == "faded: not significant"

    def test_none_draws_no_marks(self):
        matrix = matrix3()
        significant = ~np.isnan(matrix)
        _, ax = drawn(matrix, numbers=False, significant=significant, mark="none")
        assert len(ax.texts) == len(ax.collections) == len(ax.patches) == 0

    def test_without_significance_no_marks(self):
        _, ax = drawn(matrix3(), numbers=False, significant=None, mark="fade")
        assert len(ax.texts) == len(ax.collections) == len(ax.patches) == 0

    def test_unknown_mark_rejected(self):
        with pytest.raises(ValueError, match="mark"):
            drawn(matrix3(), numbers=False, significant=None, mark="stars")

    def test_mask_shape_must_match(self):
        with pytest.raises(ValueError, match="shape"):
            drawn(matrix3(), numbers=False, significant=np.zeros((2, 2), bool), mark="dot")
