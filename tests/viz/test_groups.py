import numpy as np
import pytest

from dirconn.viz import _groups
from dirconn.viz._groups import (
    OKABE_ITO,
    YEO7_COLOURS,
    group_colours,
    group_order,
    group_spans,
)
from dirconn.viz.brain import YEO_NETWORKS

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


class TestGroupOrder:
    def test_groups_become_contiguous_in_order_of_first_appearance(self):
        order, groups = group_order(["a", "b", "c", "d"], {"a": "X", "b": "Y", "c": "X", "d": "Y"})
        assert order == [0, 2, 1, 3]
        assert groups == ["X", "X", "Y", "Y"]

    def test_the_input_order_is_kept_inside_a_group(self):
        nodes = ["d", "c", "b", "a", "e"]
        order, groups = group_order(nodes, {"a": "Y", "b": "X", "c": "Y", "d": "X", "e": "Y"})
        assert [nodes[i] for i in order] == ["d", "b", "c", "a", "e"]
        assert groups == ["X", "X", "Y", "Y", "Y"]

    def test_ungrouped_input_order_is_unchanged_when_already_contiguous(self):
        order, _ = group_order(["a", "b", "c"], {"a": "X", "b": "X", "c": "Y"})
        assert order == [0, 1, 2]

    def test_a_node_without_a_group_is_an_error_that_names_it(self):
        with pytest.raises(ValueError, match="'c'") as info:
            group_order(["a", "b", "c", "d"], {"a": "X", "b": "Y"})
        assert "'d'" in str(info.value)
        assert "'a'" not in str(info.value)

    def test_extra_keys_in_the_mapping_are_ignored(self):
        order, groups = group_order(["a", "b"], {"a": "X", "b": "Y", "zzz": "Z"})
        assert order == [0, 1]
        assert groups == ["X", "Y"]


class TestGroupSpans:
    def test_each_contiguous_group_gives_first_and_one_past_last(self):
        assert group_spans(["X", "X", "Y", "Y", "Y"]) == [("X", 0, 2), ("Y", 2, 5)]

    def test_a_single_group(self):
        assert group_spans(["X", "X"]) == [("X", 0, 2)]

    def test_no_nodes_no_spans(self):
        assert group_spans([]) == []


class TestGroupColours:
    def test_the_yeo_table_names_exactly_the_dirconn_networks(self):
        assert set(YEO7_COLOURS) == set(YEO_NETWORKS.values())

    def test_yeo_names_get_the_canonical_colours(self):
        colours = group_colours(["Default", "Visual"])
        assert colours["Default"] == pytest.approx((205 / 255, 62 / 255, 78 / 255))
        assert colours["Visual"] == pytest.approx((120 / 255, 18 / 255, 134 / 255))
        assert list(colours) == ["Default", "Visual"]

    def test_other_names_get_okabe_ito_in_order(self):
        colours = group_colours(["motor", "STN", "frontal"])
        assert colours == {"motor": OKABE_ITO[0], "STN": OKABE_ITO[1], "frontal": OKABE_ITO[2]}

    def test_a_mix_of_yeo_and_other_names_gets_okabe_ito(self):
        colours = group_colours(["Default", "STN"])
        assert colours == {"Default": OKABE_ITO[0], "STN": OKABE_ITO[1]}

    def test_eight_groups_fit_the_palette(self):
        names = [f"g{i}" for i in range(8)]
        assert list(group_colours(names).values()) == list(OKABE_ITO)

    def test_more_than_eight_groups_is_an_error_suggesting_what_to_do(self):
        with pytest.raises(ValueError, match="colours="):
            group_colours([f"g{i}" for i in range(9)])

    def test_explicit_colours_override_both_defaults(self):
        assert group_colours(["Default", "Visual"], {"Default": "k", "Visual": "#123456"}) == {
            "Default": "k",
            "Visual": "#123456",
        }
        names = [f"g{i}" for i in range(9)]
        explicit = {name: "red" for name in names}
        assert group_colours(names, explicit) == explicit

    def test_explicit_colours_must_cover_every_group(self):
        with pytest.raises(ValueError, match="'b'"):
            group_colours(["a", "b"], {"a": "red"})

    def test_repeated_names_count_once(self):
        assert group_colours(["X", "X", "Y"]) == {"X": OKABE_ITO[0], "Y": OKABE_ITO[1]}


def matrix_axes(groups, layout=None, labels=None, origin="upper", dpi=100, fontsize=None):
    n = len(groups)
    fig, ax = plt.subplots(layout=layout, dpi=dpi)
    ax.imshow(np.arange(n * n, dtype=float).reshape(n, n), origin=origin)
    names = labels if labels is not None else [f"node {i}" for i in range(n)]
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names, fontsize=fontsize)
    return fig, ax


def strips(ax):
    """Strip segments: patches (data-unit strips) or lines tagged as strips (point strips)."""
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    return rects + [line for line in ax.lines if line.get_gid() == "group-strip"]


def boundaries(ax):
    return [line for line in ax.lines if line.get_gid() != "group-strip"]


def extent(artist):
    """Window extent in pixels, including the stroke width of a line (butt caps: across only)."""
    fig = artist.figure
    box = artist.get_window_extent(fig.canvas.get_renderer())
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    if isinstance(artist, Line2D):
        half = artist.get_linewidth() * fig.dpi / 72 / 2
        if box.width < box.height:
            x0, x1 = x0 - half, x1 + half
        else:
            y0, y1 = y0 - half, y1 + half
    return x0, y0, x1, y1


def colour(artist):
    return artist.get_facecolor() if isinstance(artist, Rectangle) else to_rgba(artist.get_color())


def left_strips(ax):
    """Left strip segments, top first."""
    edge = ax.get_window_extent().x0
    found = [a for a in strips(ax) if extent(a)[2] <= edge + 0.5]
    return sorted(found, key=lambda a: -extent(a)[1])


def top_strips(ax):
    """Top strip segments, leftmost first."""
    edge = ax.get_window_extent().y1
    found = [a for a in strips(ax) if extent(a)[1] >= edge - 0.5]
    return sorted(found, key=lambda a: extent(a)[0])


def assert_labels_clear_the_strip(fig, ax):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = left_strips(ax)
    assert left
    strip_x0 = min(extent(a)[0] for a in left)
    labels = [t for t in ax.get_yticklabels() if t.get_text()]
    assert labels
    for label in labels:
        assert label.get_window_extent(renderer).x1 <= strip_x0


LONG_LABELS = ["a", "long region name", "lh.precuneus", "b"]
SPANS = [(-0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]


class TestDrawGroups:
    groups = ["X", "X", "Y", "Z"]
    colours = {"X": "#E69F00", "Y": "#56B4E9", "Z": "#009E73"}

    def test_one_boundary_line_each_way_per_group_change(self):
        _, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        lines = boundaries(ax)
        assert len(lines) == 4  # two changes, horizontal and vertical
        horizontal = sorted(line.get_ydata()[0] for line in lines if np.ptp(line.get_ydata()) == 0)
        vertical = sorted(line.get_xdata()[0] for line in lines if np.ptp(line.get_xdata()) == 0)
        assert horizontal == [1.5, 2.5]
        assert vertical == [1.5, 2.5]
        for line in lines:
            assert to_rgba(line.get_color()) == to_rgba("0.3")
            assert line.get_linewidth() == pytest.approx(0.8)

    def test_the_boundaries_cross_the_whole_matrix(self):
        _, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        for line in boundaries(ax):
            data = line.get_xdata() if np.ptp(line.get_ydata()) == 0 else line.get_ydata()
            assert (min(data), max(data)) == (-0.5, 3.5)

    def test_a_single_group_has_no_boundary(self):
        _, ax = matrix_axes(["X", "X", "X"])
        _groups.draw_groups(ax, ["X", "X", "X"], {"X": "red"})
        assert boundaries(ax) == []

    def test_a_single_group_still_draws_both_strips_and_the_pad(self):
        fig, ax = matrix_axes(["X", "X", "X"], labels=["a", "long region name", "b"])
        _groups.draw_groups(ax, ["X", "X", "X"], {"X": "red"})
        fig.canvas.draw()
        assert len(left_strips(ax)) == 1
        assert len(top_strips(ax)) == 1
        assert_labels_clear_the_strip(fig, ax)

    def test_the_view_of_the_matrix_is_unchanged(self):
        _, ax = matrix_axes(self.groups)
        before = (ax.get_xlim(), ax.get_ylim())
        _groups.draw_groups(ax, self.groups, self.colours)
        assert (ax.get_xlim(), ax.get_ylim()) == before

    def test_strip_segments_on_the_left_and_on_top_in_the_group_colours(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        assert len(strips(ax)) == 6  # three spans on each of two sides
        expected = [to_rgba(self.colours[g]) for g in ["X", "Y", "Z"]]
        assert [colour(a) for a in left_strips(ax)] == expected  # top row first
        assert [colour(a) for a in top_strips(ax)] == expected  # first column first
        figure, axes = fig.bbox, ax.get_window_extent()
        for artist in left_strips(ax):  # clipped: the figure across the strip, the axes along it
            box = artist.get_clip_box()
            assert artist.get_clip_on() and box is not None
            assert (box.x0, box.x1) == pytest.approx((figure.x0, figure.x1))
            assert (box.y0, box.y1) == pytest.approx((axes.y0, axes.y1))
        for artist in top_strips(ax):
            box = artist.get_clip_box()
            assert artist.get_clip_on() and box is not None
            assert (box.y0, box.y1) == pytest.approx((figure.y0, figure.y1))
            assert (box.x0, box.x1) == pytest.approx((axes.x0, axes.x1))

    def test_strip_segments_cover_their_groups(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        to_pixels = ax.transData.transform
        rows = [sorted(to_pixels([(0, a), (0, b)])[:, 1]) for a, b in SPANS]
        drawn = [[extent(a)[1], extent(a)[3]] for a in left_strips(ax)]
        np.testing.assert_allclose(drawn, rows, atol=0.5)
        columns = [sorted(to_pixels([(a, 0), (b, 0)])[:, 0]) for a, b in SPANS]
        drawn = [[extent(a)[0], extent(a)[2]] for a in top_strips(ax)]
        np.testing.assert_allclose(drawn, columns, atol=0.5)

    @pytest.mark.parametrize("layout", [None, "constrained"])
    @pytest.mark.parametrize("dpi", [72, 200])
    @pytest.mark.parametrize("fontsize", [None, 16])
    def test_y_tick_labels_sit_left_of_the_strip(self, layout, dpi, fontsize):
        fig, ax = matrix_axes(
            self.groups, layout=layout, labels=LONG_LABELS, dpi=dpi, fontsize=fontsize
        )
        _groups.draw_groups(ax, self.groups, self.colours)
        assert_labels_clear_the_strip(fig, ax)

    @pytest.mark.parametrize("layout", [None, "constrained"])
    def test_a_wider_strip_is_still_cleared(self, layout):
        fig, ax = matrix_axes(self.groups, layout=layout, labels=LONG_LABELS)
        _groups.draw_groups(ax, self.groups, self.colours, strip_width=12.0)
        assert_labels_clear_the_strip(fig, ax)

    @pytest.mark.parametrize("layout", [None, "constrained"])
    def test_y_tick_labels_clear_the_strip_after_the_figure_is_resized(self, layout):
        fig, ax = matrix_axes(self.groups, layout=layout, labels=LONG_LABELS)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        fig.set_size_inches(12, 10)
        assert_labels_clear_the_strip(fig, ax)

    def test_the_strip_thickness_on_screen_does_not_depend_on_the_number_of_nodes(self):
        widths = []
        for n in (6, 60):
            groups = ["X"] * (n // 2) + ["Y"] * (n - n // 2)
            fig, ax = matrix_axes(groups)
            _groups.draw_groups(ax, groups, {"X": "red", "Y": "blue"})
            fig.canvas.draw()
            x0, _, x1, _ = extent(left_strips(ax)[0])
            widths.append(x1 - x0)
        assert widths[0] == pytest.approx(widths[1], abs=0.5)

    def test_strip_extent_is_gap_plus_width_in_points(self):
        assert _groups.strip_extent_pt(strip_width=4.0, strip_gap=1.5) == pytest.approx(5.5)
        assert _groups.strip_extent_pt() == pytest.approx(
            _groups.STRIP_WIDTH_PT + _groups.STRIP_GAP_PT
        )

    def test_the_top_strip_reaches_strip_extent_above_the_matrix(self):
        fig, ax = matrix_axes(self.groups, dpi=100)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        reach = max(extent(a)[3] for a in top_strips(ax)) - ax.get_window_extent().y1
        assert reach == pytest.approx(_groups.strip_extent_pt() * 100 / 72, abs=0.5)

    def test_origin_lower_puts_the_top_strip_above_the_matrix(self):
        fig, ax = matrix_axes(self.groups, origin="lower")
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        image_top = ax.images[0].get_window_extent(fig.canvas.get_renderer()).y1
        top = top_strips(ax)
        assert len(top) == 3
        for artist in top:
            assert extent(artist)[1] >= image_top - 0.5
        # row 0 is at the bottom now: the left strip lists the groups bottom to top
        expected = [to_rgba(self.colours[g]) for g in ["Z", "Y", "X"]]
        assert [colour(a) for a in left_strips(ax)] == expected

    def test_rows_outside_the_view_get_no_strip(self):
        fig, ax = matrix_axes(self.groups)
        ax.set_ylim(1.5, -0.5)  # only rows 0 and 1 (group X) are shown
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        left = left_strips(ax)
        assert [colour(a) for a in left] == [to_rgba(self.colours["X"])]
        box = ax.get_window_extent()
        _, y0, _, y1 = extent(left[0])
        assert y0 >= box.y0 - 0.5 and y1 <= box.y1 + 0.5
        assert len(top_strips(ax)) == 3  # all columns are still shown

    @staticmethod
    def pixel(fig, x, y):
        """RGB at window position ``(x, y)`` (pixels from the lower left corner)."""
        rgba = np.asarray(fig.canvas.buffer_rgba())
        return rgba[int(round(fig.bbox.height - y)), int(round(x)), :3] / 255.0

    def test_a_later_y_limit_does_not_draw_hidden_rows_outside_the_axes(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)  # every row is in view
        ax.set_ylim(1.5, -0.5)  # now only rows 0 and 1 (group X) are shown
        fig.canvas.draw()
        centre = (_groups.STRIP_GAP_PT + _groups.STRIP_WIDTH_PT / 2) * fig.dpi / 72
        x = ax.get_window_extent().x0 - centre
        visible = self.pixel(fig, x, ax.transData.transform((0, 0.5))[1])
        assert visible == pytest.approx(to_rgba(self.colours["X"])[:3], abs=0.02)
        for row in (1.7, 2.0, 2.3):  # group Y, below the axes now (Z is off the figure)
            y = ax.transData.transform((0, row))[1]
            assert fig.bbox.y0 < y < ax.get_window_extent().y0
            hidden = self.pixel(fig, x, y)
            assert hidden != pytest.approx(to_rgba(self.colours["Y"])[:3], abs=0.1)

    def test_a_later_x_limit_does_not_draw_hidden_columns_outside_the_axes(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        ax.set_xlim(-0.5, 1.5)  # only columns 0 and 1 (group X)
        fig.canvas.draw()
        centre = (_groups.STRIP_GAP_PT + _groups.STRIP_WIDTH_PT / 2) * fig.dpi / 72
        y = ax.get_window_extent().y1 + centre
        visible = self.pixel(fig, ax.transData.transform((0.5, 0))[0], y)
        assert visible == pytest.approx(to_rgba(self.colours["X"])[:3], abs=0.02)
        for column, name in ((2, "Y"), (3, "Z")):  # right of the axes now
            x = ax.transData.transform((column, 0))[0]
            assert x > ax.get_window_extent().x1
            hidden = self.pixel(fig, x, y)
            assert hidden != pytest.approx(to_rgba(self.colours[name])[:3], abs=0.1)

    def test_the_layout_box_of_a_strip_includes_its_stroke(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        stroke = _groups.STRIP_WIDTH_PT * fig.dpi / 72
        box = ax.get_window_extent()
        for artist in left_strips(ax):
            tight = artist.get_tightbbox(renderer)
            assert tight.width == pytest.approx(stroke, abs=0.5)
            assert tight.x1 == pytest.approx(box.x0 - _groups.STRIP_GAP_PT * fig.dpi / 72, abs=0.5)
        for artist in top_strips(ax):
            tight = artist.get_tightbbox(renderer)
            assert tight.height == pytest.approx(stroke, abs=0.5)
            assert tight.y1 == pytest.approx(
                box.y1 + _groups.strip_extent_pt() * fig.dpi / 72, abs=0.5
            )
        axes_box = ax.get_tightbbox(renderer)
        assert axes_box.y1 >= box.y1 + _groups.strip_extent_pt() * fig.dpi / 72 - 0.5

    @pytest.mark.parametrize("layout", [None, "constrained"])
    def test_x_tick_labels_stay_below_the_matrix(self, layout):
        fig, ax = matrix_axes(self.groups, layout=layout, labels=LONG_LABELS)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bottom = ax.get_window_extent().y0
        labels = [t for t in ax.get_xticklabels() if t.get_text()]
        assert len(labels) == len(LONG_LABELS)
        for label in labels:
            assert label.get_window_extent(renderer).y1 <= bottom

    def test_y_tick_marks_do_not_reach_the_strip(self):
        groups = ["X"] * 30 + ["Y"] * 30
        fig, ax = matrix_axes(groups)
        _groups.draw_groups(ax, groups, {"X": "red", "Y": "blue"})
        fig.canvas.draw()
        tick_px = ax.yaxis.get_major_ticks()[0].tick1line.get_markersize() * fig.dpi / 72
        strip_x1 = max(extent(a)[2] for a in left_strips(ax))
        assert tick_px <= ax.get_window_extent().x0 - strip_x1 + 1e-6

    def test_a_figure_with_strips_can_be_pickled(self):
        import pickle

        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        copy = pickle.loads(pickle.dumps(fig))
        copy.canvas.draw()
        assert len(strips(copy.axes[0])) == 6

    def test_a_group_without_a_colour_is_an_error(self):
        _, ax = matrix_axes(self.groups)
        with pytest.raises(ValueError, match="'Z'"):
            _groups.draw_groups(ax, self.groups, {"X": "red", "Y": "blue"})


class TestGroupHandles:
    def test_handles_carry_the_names_and_colours_in_order(self):
        colours = {"Visual": YEO7_COLOURS["Visual"], "Default": YEO7_COLOURS["Default"]}
        handles = _groups.group_handles(colours)
        assert [h.get_label() for h in handles] == ["Visual", "Default"]
        assert [h.get_facecolor() for h in handles] == [to_rgba(c) for c in colours.values()]

    def test_handles_work_in_a_legend(self):
        _, ax = plt.subplots()
        legend = ax.legend(
            handles=_groups.group_handles({"X": "red", "Y": "blue"}), title="Yeo-7 (atlas-derived)"
        )
        assert [t.get_text() for t in legend.get_texts()] == ["X", "Y"]
        assert legend.get_title().get_text() == "Yeo-7 (atlas-derived)"
