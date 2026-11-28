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


def matrix_axes(groups, layout=None, labels=None):
    n = len(groups)
    fig, ax = plt.subplots(layout=layout)
    ax.imshow(np.arange(n * n, dtype=float).reshape(n, n))
    names = labels if labels is not None else [f"node {i}" for i in range(n)]
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    return fig, ax


def strips(ax):
    return [p for p in ax.patches if isinstance(p, Rectangle)]


class TestDrawGroups:
    groups = ["X", "X", "Y", "Z"]
    colours = {"X": "#E69F00", "Y": "#56B4E9", "Z": "#009E73"}

    def test_one_boundary_line_each_way_per_group_change(self):
        _, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        lines = ax.lines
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
        for line in ax.lines:
            data = line.get_xdata() if np.ptp(line.get_ydata()) == 0 else line.get_ydata()
            assert (min(data), max(data)) == (-0.5, 3.5)

    def test_a_single_group_has_no_boundary(self):
        _, ax = matrix_axes(["X", "X", "X"])
        _groups.draw_groups(ax, ["X", "X", "X"], {"X": "red"})
        assert len(ax.lines) == 0

    def test_the_view_of_the_matrix_is_unchanged(self):
        _, ax = matrix_axes(self.groups)
        before = (ax.get_xlim(), ax.get_ylim())
        _groups.draw_groups(ax, self.groups, self.colours)
        assert (ax.get_xlim(), ax.get_ylim()) == before

    def test_strip_segments_on_the_left_and_on_top_in_the_group_colours(self):
        _, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        rects = strips(ax)
        assert len(rects) == 6  # three spans on each of two sides
        left = [r for r in rects if r.get_x() + r.get_width() <= -0.5]
        top = [r for r in rects if max(r.get_y(), r.get_y() + r.get_height()) <= -0.5]
        assert len(left) == 3 and len(top) == 3
        expected = [to_rgba(self.colours[g]) for g in ["X", "Y", "Z"]]
        assert [r.get_facecolor() for r in sorted(left, key=lambda r: r.get_y())] == expected
        assert [r.get_facecolor() for r in sorted(top, key=lambda r: r.get_x())] == expected
        for rect in rects:
            assert rect.get_clip_on() is False

    def test_strip_segments_cover_their_groups(self):
        _, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        left = sorted(
            (r for r in strips(ax) if r.get_x() + r.get_width() <= -0.5), key=lambda r: r.get_y()
        )
        spans = [(r.get_y(), r.get_y() + r.get_height()) for r in left]
        assert spans == [(-0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]

    @pytest.mark.parametrize("layout", [None, "constrained"])
    @pytest.mark.parametrize("strip_width", [0.35, 1.0])
    def test_y_tick_labels_sit_left_of_the_strip(self, layout, strip_width):
        fig, ax = matrix_axes(
            self.groups, layout=layout, labels=["a", "long region name", "lh.precuneus", "b"]
        )
        _groups.draw_groups(ax, self.groups, self.colours, strip_width=strip_width)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        left = [r for r in strips(ax) if r.get_x() + r.get_width() <= -0.5]
        strip_x0 = min(r.get_window_extent(renderer).x0 for r in left)
        labels = [t for t in ax.get_yticklabels() if t.get_text()]
        assert len(labels) == 4
        for label in labels:
            assert label.get_window_extent(renderer).x1 <= strip_x0

    def test_x_tick_labels_stay_below_the_matrix(self):
        fig, ax = matrix_axes(self.groups)
        _groups.draw_groups(ax, self.groups, self.colours)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bottom = ax.get_window_extent(renderer).y0
        for label in ax.get_xticklabels():
            assert label.get_window_extent(renderer).y1 <= bottom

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
