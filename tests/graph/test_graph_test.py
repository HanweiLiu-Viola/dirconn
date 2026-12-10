"""graph_test: p-values, families, input checks, streams, mixing diagnostics and warnings."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from dirconn import DirconnWarning
from dirconn.graph import (
    Graph,
    GraphInputError,
    GraphMetricError,
    NullModelError,
    graph_metrics,
    null_replicate,
    null_rng,
    threshold,
)
from dirconn.graph.testing import (
    DIAGNOSTIC_COLUMNS,
    MIXING_COLUMNS,
    PILOT_REPLICATES,
    TABLE_COLUMNS,
    _test_row,
    empirical_pvalues,
    graph_test,
)
from dirconn.stats.correction import adjust_pvalues

pytest.importorskip("networkx")

pytestmark = pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning")

GRID = (0.2, 0.3, 0.4)
METRICS = ["global_efficiency", "clustering"]


def _graph(w, directed=False):
    names = [f"n{i:02d}" for i in range(len(w))]
    return Graph.from_array(np.asarray(w, dtype=float), names, directed=directed, kind="structural")


def _random_weights(n, seed, directed=False):
    rng = np.random.default_rng(seed)
    w = rng.random((n, n))
    np.fill_diagonal(w, 0)
    if not directed:
        w = np.triu(w, 1)
        w = w + w.T
    return w


def _quiet_test(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        return graph_test(*args, **kwargs)


@pytest.fixture(scope="module")
def base():
    g = _graph(_random_weights(14, 0))
    return g, _quiet_test(g, METRICS, n_null=19, densities=GRID, seed=5)


# ---------------------------------------------------------------------- p-values (6.9.5, T7)


@pytest.mark.parametrize(
    ("observed", "null", "alternative", "p"),
    [
        (3.0, [1, 2, 3, 3, 4], "greater", 4 / 6),  # ties count as >=
        (3.0, [1, 2, 3, 3, 4], "less", 5 / 6),  # ties count as <=
        (3.0, [1, 2, 3, 3, 4], "two-sided", 1.0),  # min(1, 2 * 4/6)
        (5.0, [1, 2, 3, 3, 4], "greater", 1 / 6),
        (5.0, [1, 2, 3, 3, 4], "two-sided", 2 / 6),
        (0.0, [1, 2, 3, 3, 4], "less", 1 / 6),
        (0.0, [1, 2, 3, 3, 4], "greater", 6 / 6),
        (4.0, [4, 4, 4, 1], "greater", 4 / 5),
    ],
)
def test_empirical_p_values_by_hand(observed, null, alternative, p):
    got, _ = empirical_pvalues(observed, np.asarray(null, dtype=float), alternative)
    assert got == pytest.approx(p, abs=1e-15)


def test_z_score_uses_ddof_1():
    null = np.array([1.0, 2.0, 3.0, 3.0, 4.0])
    _, z = empirical_pvalues(5.0, null)
    assert z == pytest.approx((5.0 - 2.6) / math.sqrt(1.3))


def test_constant_null_gives_nan_z_without_a_runtime_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p, z = empirical_pvalues(2.0, np.array([2.0, 2.0, 2.0]))
        assert p == 1.0 and math.isnan(z)
        p, z = empirical_pvalues(2.0, np.array([2.0]))
        assert p == 1.0 and math.isnan(z)
        assert all(math.isnan(v) for v in empirical_pvalues(2.0, np.array([])))
        assert all(math.isnan(v) for v in empirical_pvalues(math.nan, np.array([1.0, 2.0])))


def test_row_without_valid_replicates_is_invalid():
    row = _test_row(
        "clustering", 0.1, "degree", "primary", 0.3, "ok", np.full(5, np.nan), "two-sided"
    )
    assert row["status"] == "invalid:no_valid_null"
    assert math.isnan(row["p"]) and row["n_valid"] == 0 and row["p_min"] == 1.0


def test_bad_alternative():
    with pytest.raises(GraphInputError, match="alternative"):
        empirical_pvalues(1.0, np.array([1.0]), "both")


# ---------------------------------------------------------------------- result structure


def test_table_columns_roles_and_order(base):
    _, res = base
    t = res.table
    assert list(t.columns) == list(TABLE_COLUMNS)
    assert t["metric"].tolist() == ["clustering"] * 4 + ["global_efficiency"] * 4
    for metric in METRICS:
        part = t[t["metric"] == metric]
        assert part["density"].iloc[:3].tolist() == list(GRID)
        assert math.isnan(part["density"].iloc[3])
        assert part["role"].tolist() == ["primary"] * 3 + ["descriptive"]
    assert (t["null"] == "degree").all()
    primary = t[t["role"] == "primary"]
    np.testing.assert_allclose(primary["p_min"], 1.0 / (primary["n_valid"] + 1))


def test_all_single_density_tests_are_one_family(base):
    _, res = base
    t = res.table
    primary = t[t["role"] == "primary"]
    assert len(primary) == len(METRICS) * len(GRID)
    np.testing.assert_allclose(primary["p_adj"], adjust_pvalues(primary["p"].to_numpy(), "fdr_bh"))


def test_auc_rows_are_descriptive_without_a_test(base):
    _, res = base
    auc = res.table[res.table["role"] == "descriptive"]
    assert auc["metric"].tolist() == sorted(METRICS) and auc["density"].isna().all()
    for column in ("null_sd", "z", "p", "p_adj", "p_min"):
        assert auc[column].isna().all(), column
    for _, row in auc.iterrows():
        null_auc = res.null_auc.sel(metric=row["metric"]).values
        assert row["null_mean"] == pytest.approx(np.nanmean(null_auc))
        assert row["n_valid"] == np.count_nonzero(~np.isnan(null_auc))
        assert row["status"] == "ok" and np.isfinite(row["observed"])


def test_null_arrays_and_diagnostics_shapes(base):
    _, res = base
    assert res.null_values.dims == ("metric", "density", "replicate")
    assert res.null_values.shape == (2, 3, 19)
    assert res.null_values.coords["metric"].values.tolist() == METRICS
    assert res.null_auc.dims == ("metric", "replicate") and res.null_auc.shape == (2, 19)
    d = res.diagnostics
    assert list(d.columns[: len(DIAGNOSTIC_COLUMNS)]) == list(DIAGNOSTIC_COLUMNS)
    levels = res.provenance["pilot_levels"]
    assert levels == [1, 2, 5, 10, 20, 50, 100]
    assert (d["stage"] == "pilot").sum() == len(levels) * PILOT_REPLICATES * len(GRID)
    assert (d["stage"] == "null").sum() == 19 * len(GRID)
    assert list(res.mixing.columns) == list(MIXING_COLUMNS)
    assert res.mixing["density"].tolist() == list(GRID)


def test_null_auc_is_the_trapezoid_of_the_null_values(base):
    _, res = base
    x = np.asarray(GRID)
    for metric in METRICS:
        values = res.null_values.sel(metric=metric).values
        expected = np.trapezoid(values, x=x, axis=0)
        np.testing.assert_allclose(res.null_auc.sel(metric=metric).values, expected)


def test_observed_values_equal_graph_metrics_of_the_thresholded_graph(base):
    g, res = base
    t = res.table
    for d in GRID:
        frame = graph_metrics(threshold(g, density=d), METRICS, seed=5)
        for metric, value in zip(frame["metric"], frame["value"], strict=True):
            row = t[(t["metric"] == metric) & (t["density"] == d)]
            assert row["observed"].iloc[0] == value


def test_same_arguments_give_the_same_result_and_the_input_is_not_modified():
    w = _random_weights(14, 1)
    g = _graph(w)
    a = _quiet_test(g, METRICS, n_null=9, densities=GRID, seed=2)
    b = _quiet_test(g, METRICS, n_null=9, densities=GRID, seed=2)
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.diagnostics, b.diagnostics)
    np.testing.assert_array_equal(a.null_values.values, b.null_values.values)
    np.testing.assert_array_equal(g.weights, w)


def test_provenance_records_the_arguments(base):
    _, res = base
    p = res.provenance
    assert p["seed"] == 5 and p["n_null"] == 19 and p["densities"] == list(GRID)
    assert p["reference_level"] == 100 and p["n_swaps_per_edge"] == 10
    assert p["binarize"] is True and p["normalize"] == "max" and p["length"] == "inverse"
    assert set(p["versions"]) >= {"numpy", "dirconn", "networkx"}


# ------------------------------------------------------------- streams and settings (T8, T9)


def test_replicates_can_be_made_again_with_null_rng_and_the_same_settings():
    w = _random_weights(14, 3) * 0.9  # weights below 1 for length="neglog"
    g = _graph(w)
    kwargs = dict(binarize=False, normalize="none", length="neglog")
    res = _quiet_test(g, METRICS, n_null=5, densities=GRID, seed=8, **kwargs)
    for d in GRID:
        thresholded = threshold(g, density=d, binarize=False)
        observed = graph_metrics(thresholded, METRICS, normalize="none", length="neglog", seed=8)
        rows = res.table[res.table["density"] == d].set_index("metric")
        for metric, value in zip(observed["metric"], observed["value"], strict=True):
            assert rows.loc[metric, "observed"] == value
        for r in range(5):
            rng = null_rng(8, r, d)
            rep = null_replicate(thresholded, rng=rng, n_swaps_per_edge=10)
            louvain = int(rng.integers(2**32))
            frame = graph_metrics(
                rep.graph, METRICS, normalize="none", length="neglog", seed=louvain
            )
            got = res.null_values.sel(density=d, replicate=r).values
            np.testing.assert_array_equal(got, frame["value"].to_numpy())


def test_a_density_does_not_depend_on_the_rest_of_the_grid(base):
    g, res = base
    smaller = _quiet_test(g, METRICS, n_null=19, densities=(0.2, 0.4), seed=5)
    for d in (0.2, 0.4):
        np.testing.assert_array_equal(
            smaller.null_values.sel(density=d).values, res.null_values.sel(density=d).values
        )


def test_the_pilot_run_does_not_depend_on_n_null(base):
    g, res = base
    other = _quiet_test(g, METRICS, n_null=7, densities=GRID, seed=5)
    a = res.diagnostics[res.diagnostics["stage"] == "pilot"].reset_index(drop=True)
    b = other.diagnostics[other.diagnostics["stage"] == "pilot"].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_modularity_uses_a_louvain_seed_from_the_replicate_stream():
    g = _graph(_random_weights(14, 4))
    res = _quiet_test(g, ["modularity"], n_null=3, densities=GRID, seed=6)
    d = GRID[1]
    rng = null_rng(6, 2, d)
    rep = null_replicate(threshold(g, density=d), rng=rng)
    expected = graph_metrics(rep.graph, ["modularity"], seed=int(rng.integers(2**32)))
    assert res.null_values.sel(density=d, replicate=2).item() == expected["value"].iloc[0]


def test_pilot_levels_contain_the_user_level_and_the_reference_level():
    g = _graph(_random_weights(12, 5))
    res = _quiet_test(
        g, ["clustering"], n_null=2, densities=(0.3, 0.4), seed=1, n_swaps_per_edge=15
    )
    assert res.provenance["reference_level"] == 150
    assert res.provenance["pilot_levels"] == [1, 2, 5, 10, 15, 20, 50, 100, 150]
    main = res.diagnostics[res.diagnostics["stage"] == "null"]
    assert (main["n_swaps_per_edge"] == 15).all()


# ---------------------------------------------------------------------- input checks (T1)


@pytest.mark.parametrize("kind", ["binary", "one_weight", "no_edges"])
def test_graphs_with_fewer_than_two_weights_raise(kind):
    w = (_random_weights(12, 0) > 0.6).astype(float)
    if kind == "one_weight":
        w = w * 0.5
    elif kind == "no_edges":
        w = np.zeros((12, 12))
    with pytest.raises(GraphInputError, match="different weight"):
        graph_test(_graph(w), ["clustering"], n_null=2, seed=0)


def test_ties_at_the_cut_issue_one_warning():
    w = _random_weights(12, 2)
    w[w < 0.6] = 0.3  # many equal weights below the strong edges
    w[np.eye(12, dtype=bool)] = 0
    g = _graph(w)
    with pytest.warns(DirconnWarning, match="tied edges"):
        res = graph_test(g, ["clustering"], n_null=2, densities=(0.3, 0.5), seed=0)
    assert (res.mixing["ties_at_cut"] > 0).any()


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (dict(densities=(0.2,)), GraphInputError, "at least 2"),
        (dict(densities=(0.3, 0.2)), GraphInputError, "strictly increasing"),
        (dict(densities=(0.2, 1.2)), GraphInputError, r"\(0, 1\]"),
        (dict(densities="0.2"), GraphInputError, "string"),
        (dict(seed=-1), GraphInputError, "seed"),
        (dict(n_null=0), GraphInputError, "n_null"),
        (dict(n_swaps_per_edge=0), GraphInputError, "n_swaps_per_edge"),
        (dict(alternative="up"), GraphInputError, "alternative"),
        (dict(correction="holm"), GraphInputError, "correction"),
        (dict(alpha=1.5), GraphInputError, "alpha"),
        (dict(binarize="yes"), GraphInputError, "binarize"),
        (dict(null="strength"), NullModelError, "G4"),
        (dict(null="geometry"), NullModelError, "G5"),
    ],
)
def test_argument_checks(kwargs, error, match):
    g = _graph(_random_weights(12, 0))
    args = dict(n_null=2, seed=0)
    args.update(kwargs)
    with pytest.raises(error, match=match):
        graph_test(g, ["clustering"], **args)


def test_seed_is_required():
    with pytest.raises(TypeError):
        graph_test(_graph(_random_weights(12, 0)), ["clustering"], n_null=2)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("metrics", "directed", "binarize", "match"),
    [
        (["degree"], False, True, "graph-level"),
        (["assortativity"], False, False, "does not support weighted"),
        (["modularity"], True, True, "does not support directed"),
    ],
)
def test_metric_checks_use_the_thresholded_graph(metrics, directed, binarize, match):
    g = _graph(_random_weights(12, 0, directed), directed)
    with pytest.raises(GraphMetricError, match=match):
        graph_test(g, metrics, n_null=2, seed=0, binarize=binarize)


# ---------------------------------------------------------------------- invalid values (T6)


def test_invalid_observed_values_have_nan_p_and_stay_out_of_the_family():
    g = _graph(_random_weights(14, 0))
    res = _quiet_test(g, ["path_length", "clustering"], n_null=9, densities=(0.05, 0.4), seed=1)
    t = res.table
    low = t[(t["metric"] == "path_length") & (t["density"] == 0.05)].iloc[0]
    assert low["status"] == "invalid:disconnected"
    assert math.isnan(low["p"]) and math.isnan(low["p_adj"]) and math.isnan(low["z"])
    auc = t[(t["metric"] == "path_length") & t["density"].isna()].iloc[0]
    assert auc["status"] == "invalid:disconnected" and math.isnan(auc["p"])
    primary = t[(t["role"] == "primary") & t["p"].notna()]
    np.testing.assert_allclose(primary["p_adj"], adjust_pvalues(primary["p"].to_numpy()))


def test_invalid_replicates_reduce_n_valid_and_warn():
    # a weighted ring: the thresholded observed graph is one cycle (connected); many
    # replicates are unions of cycles (disconnected), so path_length is invalid for them
    n = 16
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i + 1) % n] = w[(i + 1) % n, i] = 1.0 + i / 100
    rng = np.random.default_rng(0)
    noise = np.triu(rng.random((n, n)) * 0.1, 2)
    noise[0, n - 1] = 0
    w = w + noise + noise.T
    g = _graph(w)
    d1, d2 = 16 / 120, 17 / 120
    with pytest.warns(DirconnWarning, match="n_valid / n_null"):
        res = graph_test(g, ["path_length"], n_null=20, densities=(d1, d2), seed=0)
    row = res.table[(res.table["density"] == d1)].iloc[0]
    assert row["status"] == "ok" and 0 < row["n_valid"] < 20
    assert row["p_min"] == 1.0 / (row["n_valid"] + 1)


def test_a_density_without_successful_swaps_is_degenerate():
    # strong star edges: the thresholded graphs are stars, so every swap is rejected
    n = 12
    w = np.triu(np.random.default_rng(0).random((n, n)) * 0.1, 1)
    w[0, 1:] = 2.0 + np.arange(n - 1) / 100
    w = w + w.T
    g = _graph(w)
    with pytest.warns(DirconnWarning, match="no main replicate has a successful edge swap"):
        res = graph_test(g, ["clustering"], n_null=5, densities=(0.1, 0.15), seed=0)
    assert (res.mixing["mixing_status"] == "degenerate").all()
    t = res.table
    primary = t[t["role"] == "primary"]
    assert (primary["p"] == 1.0).all() and t["z"].isna().all()


# ---------------------------------------------------------------------- mixing (6.9.4, T4)


def _weighted_ring_lattice(n, k, seed):
    rng = np.random.default_rng(seed)
    w = np.triu(rng.random((n, n)) * 0.5, 1)
    for i in range(n):
        for step in range(1, k // 2 + 1):
            a, b = sorted((i, (i + step) % n))
            w[a, b] = 1.0 + rng.random()
    return w + w.T


def test_ring_lattice_at_one_swap_per_edge_is_not_converged():
    g = _graph(_weighted_ring_lattice(30, 4, 0))
    density = 60 / 435  # the lattice edges
    with pytest.warns(DirconnWarning, match="poor mixing"):
        res = graph_test(
            g, ["clustering"], n_null=10, densities=(0.1, density), seed=0, n_swaps_per_edge=1
        )
    assert (res.mixing["mixing_status"] == "not_converged").all()
    assert (res.mixing["d1_user"] > res.mixing["d1_ref"] + 0.02).all()


def test_mixing_table_values(base):
    _, res = base
    m = res.mixing
    pilot = res.diagnostics[res.diagnostics["stage"] == "pilot"]
    for j, d in enumerate(GRID):
        at = pilot[(pilot["density"] == d)]
        assert m["d1_user"].iloc[j] == pytest.approx(
            at[at["n_swaps_per_edge"] == 10]["overlap_observed"].mean()
        )
        assert m["d1_ref"].iloc[j] == pytest.approx(
            at[at["n_swaps_per_edge"] == 100]["overlap_observed"].mean()
        )
    assert np.allclose(m["excess_overlap"], m["d1_user"] - m["d2_ref"])
    assert m["observed_reciprocity"].isna().all()
    main = res.diagnostics[res.diagnostics["stage"] == "null"]
    counts = main.groupby("density")["unmixed"].sum().to_numpy()
    np.testing.assert_array_equal(m["n_unmixed"].to_numpy(), counts)


def test_directed_graph_reports_reciprocity():
    g = _graph(_random_weights(14, 6, directed=True), directed=True)
    res = _quiet_test(g, ["clustering", "assortativity"], n_null=4, densities=GRID, seed=3)
    assert res.mixing["observed_reciprocity"].notna().all()
    assert res.diagnostics["reciprocity"].notna().all()


# ---------------------------------------------------------------------- warnings (T6, T7)


def test_resolution_warning_uses_the_actual_n_valid():
    g = _graph(_random_weights(14, 0))
    with pytest.warns(DirconnWarning, match="Increase n_null") as record:
        graph_test(g, METRICS, n_null=19, densities=GRID, seed=5)
    messages = [str(w.message) for w in record if w.category is DirconnWarning]
    keys = ("tied edges", "successful edge swap", "poor mixing", "are unmixed", "n_valid / n_null")
    for key in (*keys, "Increase n_null"):
        assert sum(key in m for m in messages) <= 1  # at most one warning of each kind


def test_no_resolution_warning_when_p_min_is_small_enough():
    g = _graph(_random_weights(14, 0))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        graph_test(g, METRICS, n_null=19, densities=GRID, seed=5, alpha=0.9)
    assert not any("Increase n_null" in str(w.message) for w in record)
