"""plot_null: one box for each density, the observed value, p_adj or the status (rule G3-11)."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from dirconn import DirconnWarning
from dirconn.graph import Graph, graph_test

pytest.importorskip("matplotlib")
pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

GRID = (0.2, 0.3, 0.4)


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(2)
    w = np.triu(rng.uniform(size=(12, 12)), 1)
    g = Graph.from_array(w + w.T, [f"n{i}" for i in range(12)], directed=False, kind="structural")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        return graph_test(g, ["clustering", "path_length"], n_null=19, densities=GRID, seed=1)


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def test_one_box_and_one_note_for_each_density(result):
    import matplotlib.pyplot as plt

    ax = plot_null_ax(result, "clustering")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0.2", "0.3", "0.4"]
    assert len(ax.patches) == len(GRID)  # one box (patch_artist) per density
    notes = _texts(ax)
    assert len(notes) == len(GRID) and all(n.startswith("p_adj = ") for n in notes)
    assert "AUC (descriptive)" in ax.get_title()
    plt.close("all")


def test_an_invalid_row_shows_its_status(result):
    import matplotlib.pyplot as plt

    broken = copy.deepcopy(result)
    table = broken.table
    first = table.index[(table["metric"] == "clustering") & (table["role"] == "primary")][0]
    table.loc[first, ["observed", "p", "p_adj"]] = np.nan
    table.loc[first, "status"] = "invalid:disconnected"
    broken.null_values.loc[{"metric": "clustering", "density": GRID[0]}] = np.nan
    ax = plot_null_ax(broken, "clustering")
    assert _texts(ax)[0] == "invalid:disconnected"
    assert len(ax.patches) == len(GRID) - 1
    plt.close("all")


def test_the_result_is_not_modified(result):
    import matplotlib.pyplot as plt

    before = result.table.copy()
    values = result.null_values.copy()
    plot_null_ax(result, "clustering")
    assert result.table.equals(before)
    assert result.null_values.identical(values)
    plt.close("all")


def test_errors(result):
    from dirconn.viz import plot_null

    with pytest.raises(ValueError, match="not a metric"):
        plot_null(result, "modularity")
    with pytest.raises(ValueError, match="GraphTestResult"):
        plot_null(result.table, "clustering")


def plot_null_ax(result, metric):
    import matplotlib

    matplotlib.use("Agg")
    from dirconn.viz import plot_null

    return plot_null(result, metric)
