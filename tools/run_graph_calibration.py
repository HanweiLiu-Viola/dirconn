"""Run the Type I calibration of dirconn.graph.graph_test, or re-render its report.

Each observed graph is one unit of work (``dirconn.validation.graph_calibration.run_one``)::

    python tools/run_graph_calibration.py --gate-only      # time one graph, measure efficiency
    python tools/run_graph_calibration.py --tier smoke     # the 50-graph smoke version
    python tools/run_graph_calibration.py                  # the full run: gate, run, report
    python tools/run_graph_calibration.py --from-results   # re-render without running
    python tools/run_graph_calibration.py --from-records   # summarize the saved records again

Finished graphs are appended to the records file (default
``validation/graph/graph_calibration.jsonl``) as they come in, so an interrupted run resumes
where it stopped. The gate **measures** the time of one graph of each study alone and the
parallel efficiency on this machine; the results record the estimate and the actual time.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":  # BLAS threads must be limited before numpy is imported
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from dirconn.validation.graph_calibration import (  # noqa: E402
    FULL,
    SMOKE,
    Study,
    environment,
    load_results,
    passes,
    render_report,
    run_one,
    save_results,
    summarize,
    units,
)

ROOT = Path(__file__).resolve().parents[1]
Unit = tuple[Study, int]


def gate(studies: tuple[Study, ...], jobs: int) -> dict[str, Any]:
    """Time one graph of each study alone, then ``jobs`` graphs at once, and estimate the run."""
    started_gate = time.perf_counter()
    single = {s.label: float(run_one((s, 0))["seconds"]) for s in studies}
    heaviest = max(studies, key=lambda s: single[s.label])
    if jobs <= 1:
        efficiency = 1.0
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            started = time.perf_counter()
            list(pool.map(run_one, [(heaviest, i) for i in range(jobs)]))
            wall = time.perf_counter() - started
        efficiency = min(1.0, single[heaviest.label] / wall)
    work = sum(single[s.label] * s.n_graphs for s in studies)
    estimate = work / (jobs * efficiency)
    return {
        "single_graph_s": single,
        "jobs": jobs,
        "efficiency": efficiency,
        "n_graphs": sum(s.n_graphs for s in studies),
        "estimate_s": estimate,
        "gate_wall_s": time.perf_counter() - started_gate,
    }


def _key(record: dict[str, Any]) -> tuple[str, int, int, int]:
    return (
        str(record["study"]),
        int(record["n_nodes"]),
        int(record["n_null"]),
        int(record["index"]),
    )


def _unit_key(unit: Unit) -> tuple[str, int, int, int]:
    study, index = unit
    return study.label, study.n_nodes, study.n_null, index


def run(todo_units: list[Unit], jobs: int, records_path: Path) -> list[dict[str, Any]]:
    """Run the units that are not in ``records_path`` yet; return the records of all units."""
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if records_path.exists():
        with open(records_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    done[_key(item)] = item
    wanted = [_unit_key(u) for u in todo_units]
    todo = [u for u in todo_units if _unit_key(u) not in done]
    print(f"{len(wanted) - len(todo)} graphs already done, {len(todo)} to run", flush=True)
    started = time.perf_counter()
    records_path.parent.mkdir(parents=True, exist_ok=True)

    def keep(item: dict[str, Any]) -> None:
        done[_key(item)] = item
        with open(records_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(item) + "\n")
        count = sum(key in done for key in wanted)
        if count % 25 == 0 or count == len(wanted):
            print(
                f"[{time.perf_counter() - started:7.0f}s] {count}/{len(wanted)} "
                f"({item['study']} #{item['index']}, {item['seconds']:.0f} s)",
                flush=True,
            )

    if jobs <= 1:
        for unit in todo:
            keep(run_one(unit))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for future in as_completed([pool.submit(run_one, u) for u in todo]):
                keep(future.result())
    return [done[key] for key in wanted]


def main(argv: list[str] | None = None) -> int:
    """Run the calibration, or re-render a saved one, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tier", choices=("full", "smoke"), default="full")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument(
        "--records", type=Path, default=ROOT / "validation" / "graph" / "graph_calibration.jsonl"
    )
    parser.add_argument(
        "--results", type=Path, default=ROOT / "docs" / "graph_calibration_results.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "graph_validation.md")
    parser.add_argument(
        "--findings", type=Path, default=ROOT / "docs" / "graph_validation_findings.md"
    )
    parser.add_argument("--from-results", action="store_true", help="re-render, run nothing")
    parser.add_argument(
        "--from-records",
        action="store_true",
        help="summarize the saved records again and keep the run metadata; run nothing",
    )
    parser.add_argument("--gate-only", action="store_true", help="measure, estimate, run nothing")
    args = parser.parse_args(argv)

    if args.from_results:
        summaries, meta = load_results(args.results)
    elif args.from_records:
        _, meta = load_results(args.results)
        with open(args.records, encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        studies = FULL if meta.get("tier", "full") == "full" else (SMOKE,)
        summaries = [summarize(records, s) for s in studies]
        meta = {**meta, "passes": passes(summaries)}
        save_results(summaries, meta, args.results)
        summaries, meta = load_results(args.results)
        print(f"calibration {'passes' if meta['passes'] else 'FAILS'}; results in {args.results}")
    else:
        studies = FULL if args.tier == "full" else (SMOKE,)
        measured = gate(studies, args.jobs)
        per_graph = ", ".join(f"{k} {v:.1f} s" for k, v in measured["single_graph_s"].items())
        print(
            f"gate: one graph alone: {per_graph}; efficiency {measured['efficiency']:.2f} with "
            f"{measured['jobs']} workers -> estimate for {measured['n_graphs']} graphs: "
            f"{measured['estimate_s'] / 3600:.2f} h",
            flush=True,
        )
        if args.gate_only:
            return 0
        started = time.perf_counter()
        records = run(units(studies), args.jobs, args.records)
        wall = time.perf_counter() - started
        summaries = [summarize(records, s) for s in studies]
        meta = {
            "tier": args.tier,
            "gate": measured,
            "actual_wall_s": wall,
            "estimate_over_actual": measured["estimate_s"] / wall if wall > 0 else None,
            "environment": environment(),
            "passes": passes(summaries),
        }
        save_results(summaries, meta, args.results)
        summaries, meta = load_results(args.results)
        print(
            f"run: {wall / 3600:.2f} h against an estimate of "
            f"{measured['estimate_s'] / 3600:.2f} h; "
            f"calibration {'passes' if meta['passes'] else 'FAILS'}; results in {args.results}",
            flush=True,
        )

    findings = args.findings.read_text(encoding="utf-8") if args.findings.exists() else ""
    report = render_report(summaries, meta, findings=findings)
    args.output.write_text(report, encoding="utf-8", newline="\n")
    print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
