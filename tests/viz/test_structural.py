import io
import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from dirconn.data.exceptions import DirconnWarning  # noqa: E402
from dirconn.graph import Graph  # noqa: E402
from dirconn.viz import structural_connectome, structural_matrix, structural_node_map  # noqa: E402

COORDS = np.array([[-4.0, 3.0, 11.0], [8.0, 12.0, -6.0], [-9.0, 24.0, 2.0], [0.0, 1.0, 4.0]])
WEIGHTS = np.array([[0, 3, 3, 0], [3, 0, 7, 0], [3, 7, 0, 0], [0, 0, 0, 0]])
NAMES = ["roi-9", "roi-4", "roi-3", "roi-2"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _graph(*, kind="structural", directed=False, coords=COORDS, weights=WEIGHTS):
    kwargs = {"coords": coords, "coord_units": "mm"} if coords is not None else {}
    with pytest.warns(DirconnWarning, match="fewer than"):
        return Graph.from_array(weights, NAMES, kind=kind, directed=directed, **kwargs)


def test_viz_import_does_not_load_matplotlib():
    code = "import sys; import dirconn.viz; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_matrix_keeps_input_order_masks_diagonal_and_renders():
    matrix = WEIGHTS.copy()
    np.fill_diagonal(matrix, 100)
    _, supplied = plt.subplots()
    ax = structural_matrix(matrix, ax=supplied, title="Example")
    assert ax is supplied
    image = ax.images[-1]
    plotted = image.get_array()
    outside = ~np.eye(len(matrix), dtype=bool)
    np.testing.assert_array_equal(plotted[outside], matrix[outside])
    assert np.ma.getmaskarray(plotted).diagonal().all()
    np.testing.assert_array_equal(matrix.diagonal(), 100)
    assert image.norm.vmin == 0
    assert image.norm.vmax == 7
    assert image.get_cmap().name.startswith("Reds")
    assert image.colorbar.ax.get_ylabel() == "weight"
    assert image.colorbar.extend == "neither"
    assert ax.get_title() == "Example"
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "2", "3", "4"]
    content = io.BytesIO()
    ax.figure.savefig(content, format="png")
    assert content.getvalue().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([], "square"),
        ([[0, 0]], "square"),
        ([[0, 0], [1, 0]], "symmetric"),
        ([[0, -1], [-1, 0]], "non-negative"),
        ([[0, np.nan], [np.nan, 0]], "finite"),
        ([[0, 1j], [1j, 0]], "real numbers"),
    ],
)
def test_matrix_rejects_invalid_weights(matrix, message):
    with pytest.raises(ValueError, match=message):
        structural_matrix(matrix)


def test_matrix_has_no_title_by_default_and_marks_weights_above_vmax():
    ax = structural_matrix(WEIGHTS, vmax=5, label="streamlines")
    image = ax.images[-1]
    assert ax.get_title() == ""
    assert image.norm.vmax == 5
    assert image.colorbar.extend == "max"
    assert image.colorbar.ax.get_ylabel() == "streamlines"


@pytest.mark.parametrize("limit", [0, -1, np.inf, "2"])
def test_matrix_rejects_invalid_limits(limit):
    with pytest.raises(ValueError, match="vmax"):
        structural_matrix(WEIGHTS, vmax=limit)


def test_matrix_rejects_a_limit_that_is_not_a_number():
    with pytest.raises(TypeError, match="vmax"):
        structural_matrix(WEIGHTS, vmax=[2])


def test_connectome_uses_node_order_millimetres_and_row_major_ties():
    ax = structural_connectome(_graph(), projection=(2, 0), max_edges=2)
    assert ax.get_xlabel() == "z (mm)"
    assert ax.get_ylabel() == "x (mm)"
    edges = [item for item in ax.collections if isinstance(item, LineCollection)]
    assert len(edges) == 1
    projected = COORDS[:, [2, 0]]
    np.testing.assert_allclose(edges[0].get_segments(), [projected[[1, 2]], projected[[0, 1]]])
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), projected)
    assert edges[0].get_linewidths()[0] > edges[0].get_linewidths()[1]
    ax.figure.canvas.draw()


def test_connectome_draws_all_nodes_in_an_edgeless_graph():
    ax = structural_connectome(_graph(weights=np.zeros_like(WEIGHTS)), max_edges=10)
    assert len(ax.collections) == 1
    np.testing.assert_allclose(ax.collections[0].get_offsets(), COORDS[:, :2])


@pytest.mark.parametrize("edge_limit", [0, -2, 1.5, True])
def test_connectome_rejects_invalid_edge_limits(edge_limit):
    with pytest.raises(ValueError, match="positive integer"):
        structural_connectome(_graph(), max_edges=edge_limit)


@pytest.mark.parametrize("projection", [(0, 0), (0, 3), (0,), (False, 1), ("x", "y")])
def test_structural_projections_reject_invalid_axes(projection):
    graph = _graph()
    with pytest.raises(ValueError, match="distinct spatial axes"):
        structural_connectome(graph, max_edges=1, projection=projection)
    with pytest.raises(ValueError, match="distinct spatial axes"):
        structural_node_map([0, 1, 2, 3], graph, projection=projection)


def test_connectome_rejects_wrong_graph_kind_direction_and_missing_coordinates():
    with pytest.raises(ValueError, match="structural Graph"):
        structural_connectome(_graph(kind="functional"), max_edges=1)
    with pytest.raises(ValueError, match="undirected"):
        structural_connectome(_graph(directed=True), max_edges=1)
    with pytest.raises(ValueError, match="coordinates"):
        structural_connectome(_graph(coords=None), max_edges=1)
    with pytest.raises(ValueError, match="coordinates"):
        structural_node_map([0, 1, 2, 3], _graph(coords=None))


def test_node_map_colors_in_roi_order_and_marks_missing_values():
    _, supplied = plt.subplots()
    ax = structural_node_map([2, np.nan, 4, 7], _graph(), projection=(1, 2), ax=supplied)
    assert ax is supplied
    missing, colored = ax.collections
    np.testing.assert_allclose(missing.get_offsets(), COORDS[[1], 1:])
    np.testing.assert_allclose(colored.get_offsets(), COORDS[[0, 2, 3], 1:])
    np.testing.assert_array_equal(colored.get_array(), [2, 4, 7])
    assert colored.get_clim() == (0, 7)
    assert colored.get_cmap().name == "Reds"
    assert colored.colorbar.ax.get_ylabel() == "value"
    ax.figure.canvas.draw()


def test_node_map_centres_signed_values_on_zero():
    ax = structural_node_map([-2, np.nan, 4, 7], _graph(), vmax=5, label="z")
    colored = ax.collections[-1]
    assert colored.get_clim() == (-5, 5)
    assert colored.get_cmap().name == "RdBu_r"
    assert colored.colorbar.extend == "max"
    assert colored.colorbar.ax.get_ylabel() == "z"


def test_node_map_validates_values_and_color_limits():
    graph = _graph()
    with pytest.raises(ValueError, match="one real value"):
        structural_node_map([0, 1], graph)
    with pytest.raises(ValueError, match="NaN"):
        structural_node_map([0, 1, 2, np.inf], graph)
    with pytest.raises(ValueError, match="colour range is empty"):
        structural_node_map([0, 1, 2, 3], graph, vmin=4, vmax=3)
    with pytest.raises(ValueError, match="centred on zero"):
        structural_node_map([-1, 1, 2, 3], graph, vmin=-4, vmax=9)
    ax = structural_node_map([np.nan] * 4, graph)
    assert ax.collections[-1].get_clim() == (0, 1)
    ax.figure.canvas.draw()
