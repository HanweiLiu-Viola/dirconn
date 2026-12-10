"""Graph figures: nodes on a circle with arrows for the chosen edges, and null distributions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from dirconn.data.result import Connectivity
from dirconn.viz._backend import _pyplot
from dirconn.viz.matrices import _select, display_name


def network_graph(
    conn: Connectivity,
    *,
    threshold: float | None = None,
    mask: Any = None,
    freq: float | None = None,
    band: str | Sequence[float] | None = None,
    time: float | None = None,
    ax: Any = None,
) -> Any:
    """Draw the nodes on a circle with an arrow from source to target for every chosen edge.

    The edges are chosen explicitly, never by a default: ``threshold`` keeps the cells with a value
    of at least that, ``mask`` is a boolean ``(n, n)`` array. The width of an arrow grows with the
    value. The first node is at the top and the others follow clockwise. The title names the
    measure as the documentation writes it (:func:`dirconn.viz.matrices.display_name`), the
    slice and how the edges were chosen.
    """
    if threshold is not None and mask is not None:
        raise ValueError("Choose the edges to draw with threshold or mask, not both.")
    if threshold is None and mask is None:
        raise ValueError("Choose the edges to draw with threshold or mask.")
    if conn.is_complex:
        raise ValueError("Complex values cannot be drawn as a graph; take abs() or real first.")
    if conn.source != conn.target:
        raise ValueError(
            "A network graph needs the same nodes as sources and targets, in the same order."
        )
    matrix, notes = _select(conn, freq, band, time)
    n = len(conn.source)
    matrix = matrix.copy()
    np.fill_diagonal(matrix, np.nan)
    if mask is not None:
        chosen = np.asarray(mask)
        if chosen.dtype != bool:
            raise ValueError("mask must be a boolean array.")
        if chosen.shape != (n, n):
            raise ValueError(f"mask has shape {chosen.shape}; expected {(n, n)}.")
        notes.append("edges: mask")
    else:
        level = float(threshold)  # type: ignore[arg-type]
        with np.errstate(invalid="ignore"):
            chosen = matrix >= level
        notes.append(f"edges: value >= {level:g}")
    edges = chosen & np.isfinite(matrix)

    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    points = np.column_stack([np.cos(angles), np.sin(angles)])
    ax.scatter(points[:, 0], points[:, 1], s=500, facecolor="white", edgecolor="0.2", zorder=3)
    for name, (x, y) in zip(conn.source, points, strict=True):
        ax.text(1.28 * x, 1.28 * y, name, ha="center", va="center")
    largest = float(matrix[edges].max()) if edges.any() else 0.0
    for i, j in zip(*np.nonzero(edges), strict=True):
        width = 0.5 + 4.0 * float(matrix[i, j]) / largest if largest > 0 else 1.0
        ax.annotate(
            "",
            xy=points[j],
            xytext=points[i],
            arrowprops={
                "arrowstyle": "-|>",
                "lw": width,
                "color": "0.2",
                "shrinkA": 14,
                "shrinkB": 14,
                "connectionstyle": "arc3,rad=0.15",
            },
        )
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(", ".join([display_name(conn.provenance.method), *notes]))
    return ax


def plot_null(result: Any, metric: str, *, ax: Any = None) -> Any:
    """Draw the null distribution and the observed value of one metric at each density.

    Parameters
    ----------
    result : GraphTestResult
        The result of :func:`dirconn.graph.graph_test`. No default.
    metric : str
        A graph-level metric of ``result.table``. No default.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on. Default None: a new figure.

    Input constraints
    -----------------
    - ``metric`` is in ``result.table["metric"]``.

    Behavior
    --------
    - One box plot of the valid null values for each density, in ascending order of density,
      with the observed value as a red diamond and ``p_adj`` above the box.
    - A row with an invalid observed value or no valid null value shows its ``status`` in place
      of ``p_adj``.
    - The AUC is not drawn as a test: the title gives the observed AUC and the mean of the null
      AUC, marked "descriptive".
    - The function does not modify ``result``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ValueError
        If ``result`` is not a :class:`~dirconn.graph.GraphTestResult` or ``metric`` is not in
        it.
    """
    from dirconn.graph.testing import GraphTestResult

    if not isinstance(result, GraphTestResult):
        raise ValueError(f"result must be a GraphTestResult, got {type(result).__name__}.")
    table = result.table
    metrics = list(dict.fromkeys(table["metric"]))
    if metric not in metrics:
        raise ValueError(f"{metric!r} is not a metric of the result. Use one of {metrics}.")
    rows = table[(table["metric"] == metric) & (table["role"] == "primary")]
    rows = rows.sort_values("density").reset_index(drop=True)
    auc = table[(table["metric"] == metric) & (table["role"] == "descriptive")]
    null = result.null_values.sel(metric=metric)

    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    positions = np.arange(len(rows), dtype=float)
    for k, row in rows.iterrows():
        values = np.asarray(null.sel(density=row["density"]).values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            ax.boxplot(
                values,
                positions=[positions[k]],
                widths=0.5,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": "0.85", "edgecolor": "0.3"},
                medianprops={"color": "0.2"},
                whiskerprops={"color": "0.3"},
                capprops={"color": "0.3"},
            )
        observed = float(row["observed"])
        if np.isfinite(observed):
            ax.scatter(positions[k], observed, marker="D", color="C3", zorder=3)
        if row["status"] == "ok" and np.isfinite(row["p_adj"]):
            note = f"p_adj = {float(row['p_adj']):.3g}"
        else:
            note = str(row["status"])
        ax.annotate(
            note,
            xy=(positions[k], 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize="small",
        )
    ax.set_xticks(positions, [f"{d:g}" for d in rows["density"]])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("density")
    ax.set_ylabel(metric)
    null_name = str(rows["null"].iloc[0]) if len(rows) else "null"
    title = f"{metric}: observed (red) and {null_name} null model"
    if len(auc):
        row = auc.iloc[0]
        title += (
            f"\nAUC (descriptive): observed {float(row['observed']):.3g}, "
            f"null mean {float(row['null_mean']):.3g}"
        )
    ax.set_title(title, pad=18)
    return ax
