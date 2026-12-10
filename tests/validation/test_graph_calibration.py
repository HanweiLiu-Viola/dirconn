"""Type I calibration of graph_test: criterion (rule T10), designs, summary, report, smoke run."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dirconn.graph import density_grid
from dirconn.graph.testing import _check_inputs, _ties_at_cut
from dirconn.validation import graph_calibration as gc

pytest.importorskip("networkx")

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------- criterion (T10)


@pytest.mark.parametrize(("x", "n"), [(0, 500), (25, 500), (40, 500), (500, 500), (7, 120)])
def test_clopper_pearson_matches_scipy(x, n):
    from scipy.stats import binomtest

    expected = binomtest(x, n).proportion_ci(confidence_level=0.99, method="exact")
    lower, upper = gc.clopper_pearson(x, n, 0.99)
    assert lower == pytest.approx(expected.low, abs=1e-12)
    assert upper == pytest.approx(expected.high, abs=1e-12)


def test_judge_uses_the_family_wise_confidence_and_the_rule():
    k = 12
    confidence = 1 - 0.05 / k
    cell = gc.judge(25, 500, 0.05, k)  # rate 0.05: the interval contains alpha
    assert cell["confidence"] == pytest.approx(confidence)
    lower, upper = gc.clopper_pearson(25, 500, confidence)
    assert (cell["lower"], cell["upper"]) == (lower, upper)
    assert cell["verdict"] == "pass" and cell["rate"] == 0.05
    assert gc.judge(0, 500, 0.05, k)["verdict"] == "pass"  # conservative: U <= 1.5 alpha
    high = gc.judge(60, 500, 0.05, k)  # rate 0.12
    assert high["lower"] > 0.05 and high["upper"] > 0.075 and high["verdict"] == "fail"
    small = gc.judge(30, 99, 0.05, k)
    assert small["verdict"] == "insufficient" and math.isnan(small["lower"])


def test_pass_if_and_only_if_lower_below_alpha_or_upper_below_margin():
    for x in range(0, 80):
        cell = gc.judge(x, 500, 0.05, 10)
        expected = cell["lower"] <= 0.05 or cell["upper"] <= 0.075
        assert (cell["verdict"] == "pass") == expected


def _record(study, index, p_primary, adj_primary=None):
    metrics = list(study.metrics)
    grid = list(density_grid())
    rows = [(m, d, "primary") for m in metrics for d in grid] + [
        (m, None, "descriptive") for m in metrics
    ]
    n_tests = len(metrics) * len(grid)
    p = [p_primary] * n_tests + [None] * len(metrics)
    adj_p = [adj_primary if adj_primary is not None else p_primary] * n_tests
    adj_p += [None] * len(metrics)
    n_rows = len(rows)
    return {
        "study": study.label,
        "n_nodes": study.n_nodes,
        "n_null": study.n_null,
        "index": index,
        "seed": index,
        "seconds": 1.0,
        "metric": [r[0] for r in rows],
        "density": [r[1] for r in rows],
        "role": [r[2] for r in rows],
        "p": p,
        "p_adj": adj_p,
        "n_valid": [10] * n_rows,
        "status": ["ok"] * n_rows,
        "warnings": ["unmixed"] if index % 2 else [],
        "mixing_status": ["ok"] * len(grid),
        "d1_user": [0.2] * len(grid),
        "d1_ref": [0.2] * len(grid),
        "d2_ref": [0.19] * len(grid),
        "excess_overlap": [0.01] * len(grid),
        "unmixed_fraction": [0.0] * len(grid),
    }


def test_summarize_counts_rejections_and_family_wise_rejections():
    study = gc.Study("iid", True, 30, 200, 999)
    records = [_record(study, i, 0.04 if i < 10 else 0.5) for i in range(200)]
    records[0]["p"][0] = None  # one invalid primary value (clustering at the first density)
    records[0]["status"][0] = "invalid:disconnected"
    s = gc.summarize(records, study)
    assert s["n_records"] == 200
    assert {c["family"] for c in s["cells"]} == {"primary"}
    tests = [c for c in s["cells"] if c["kind"] == "test"]
    n_densities = len(density_grid())
    assert len(tests) == len(gc.DIRECTED_METRICS) * n_densities * len(gc.ALPHAS)
    assert all(c["density"] is not None for c in tests)  # the AUC rows are not judged
    assert all(c["k"] == (len(gc.DIRECTED_METRICS) * n_densities + 1) * 2 for c in s["cells"])
    at_05 = [c for c in tests if c["alpha"] == 0.05]
    assert at_05[0]["x"] == 9 and at_05[0]["n"] == 199
    assert all(c["x"] == 10 and c["n"] == 200 for c in at_05[1:])
    family = [c for c in s["cells"] if c["kind"] == "family-wise"]
    assert [c["x"] for c in family] == [10, 0]  # p_adj 0.04 <= 0.05, not <= 0.01
    assert s["warnings"]["unmixed"] == 0.5
    assert s["invalid"][0]["fraction"] == pytest.approx(1 / 200)
    assert sum(s["p_histogram"]["clustering"]) == 200 * n_densities - 1
    assert gc.passes([s])


def test_passes_ignores_the_supplementary_design_and_insufficient_cells():
    iid = gc.Study("iid", False, 30, 200, 999)
    hetero = gc.Study("hetero", False, 30, 200, 999)
    good = gc.summarize([_record(iid, i, 0.5) for i in range(200)], iid)
    bad = gc.summarize([_record(hetero, i, 0.001) for i in range(200)], hetero)
    assert any(c["verdict"] == "fail" for c in bad["cells"])
    assert gc.passes([good, bad])
    failing = gc.summarize([_record(iid, i, 0.001, 0.5) for i in range(200)], iid)
    assert not gc.passes([failing])
    few = gc.summarize([_record(iid, i, 0.001) for i in range(50)], iid)
    assert all(c["verdict"] == "insufficient" for c in few["cells"]) and gc.passes([few])


# ---------------------------------------------------------------------- designs (T1)


@pytest.mark.parametrize(("design", "directed"), [("iid", False), ("iid", True), ("hetero", False)])
def test_the_calibration_designs_pass_the_input_checks_without_ties(design, directed):
    for index in range(3):
        study = gc.Study(design, directed, 30, 1, 999)
        rng, seed = gc._seeds(study, index)
        g = gc.observed_graph(design, directed, 30, rng)
        assert g.directed == directed and g.n_edges == g.possible_edges
        _check_inputs(
            g,
            list(study.metrics),
            "degree",
            999,
            None,
            seed,
            "two-sided",
            "fdr_bh",
            0.05,
            10,
            True,
            "max",
            "inverse",
        )
        assert all(_ties_at_cut(g, d) == 0 for d in density_grid())


def test_observed_graphs_are_reproducible_and_hetero_is_undirected_only():
    study = gc.FULL[0]
    a = gc.observed_graph("iid", False, 30, gc._seeds(study, 4)[0])
    b = gc.observed_graph("iid", False, 30, gc._seeds(study, 4)[0])
    np.testing.assert_array_equal(a.weights, b.weights)
    assert gc._seeds(study, 4)[1] != gc._seeds(study, 5)[1]
    with pytest.raises(ValueError, match="undirected"):
        gc.observed_graph("hetero", True, 30, np.random.default_rng(0))
    with pytest.raises(ValueError, match="design"):
        gc.observed_graph("lattice", False, 30, np.random.default_rng(0))


# ---------------------------------------------------------------------- report


def test_report_is_deterministic_and_states_the_result():
    study = gc.Study("iid", False, 30, 120, 999)
    s = gc.summarize([_record(study, i, 0.5) for i in range(120)], study)
    meta = {"actual_wall_s": 3600.0, "environment": {"numpy": "2"}}
    text = gc.render_report([s], meta, findings="Hand-written reading.")
    assert text == gc.render_report([s], meta, findings="Hand-written reading.")
    assert "**Result: the calibration passes**" in text
    assert "## What was observed" in text and "Hand-written reading." in text
    assert "| clustering at 0.05 | 0.05 | 0 / 120 |" in text
    assert "(AUC)" not in text


def test_results_round_trip_through_json(tmp_path):
    study = gc.Study("iid", False, 30, 120, 999)
    s = gc.summarize([_record(study, i, 0.5) for i in range(120)], study)
    path = tmp_path / "results.json"
    gc.save_results([s], {"tier": "test", "nan": math.nan}, path)
    summaries, meta = gc.load_results(path)
    assert meta == {"tier": "test", "nan": None}
    assert gc.render_report(summaries, meta) == gc.render_report([gc.clean(s)], meta)


def test_the_report_in_the_repository_is_generated_from_the_results_in_the_repository():
    results = ROOT / "docs" / "graph_calibration_results.json"
    report = ROOT / "docs" / "graph_validation.md"
    if not results.exists():
        pytest.skip("the calibration has not been run yet")
    summaries, meta = gc.load_results(results)
    findings_file = ROOT / "docs" / "graph_validation_findings.md"
    findings = findings_file.read_text(encoding="utf-8") if findings_file.exists() else ""
    assert report.read_text(encoding="utf-8") == gc.render_report(
        summaries, meta, findings=findings
    )
    assert [s["n_records"] for s in summaries] == [st.n_graphs for st in gc.FULL]
    assert meta["actual_wall_s"] > 0 and meta["gate"]["efficiency"] > 0


# ---------------------------------------------------------------------- smoke run


@pytest.mark.slow
def test_smoke_calibration():
    """The smoke version (n = 20, M = 50, R = 199) runs end to end with the T10 code.

    With M = 50, rule T10 marks every cell ``insufficient`` (fewer than 100 graphs), so this test
    checks the pipeline and that no cell fails; it cannot show calibration. The full run in
    ``docs/graph_validation.md`` does.
    """
    records = [gc.run_one((gc.SMOKE, i)) for i in range(gc.SMOKE.n_graphs)]
    summary = gc.summarize(records, gc.SMOKE)
    assert summary["n_records"] == gc.SMOKE.n_graphs
    assert all(c["n"] <= gc.SMOKE.n_graphs for c in summary["cells"])
    assert not any(c["verdict"] == "fail" for c in summary["cells"])
    assert gc.passes([summary])
