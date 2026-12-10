"""Measure the run time of graph_test on a connectome of the size of a Desikan-Killiany atlas.

Setting (docs/graph_validation.md, "Run time"): a complete weighted undirected graph of 84 nodes
with weights U(0, 1), the five metrics of the calibration, 1000 null replicates, the default six
densities, one process. The script also times node_metrics_by_density and write_graph_result.

Usage::

    python tools/time_graph_test.py --out timing.json

Run it on a machine with no other heavy load; the result is the measured wall-clock time.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from dirconn import DirconnWarning  # noqa: E402
from dirconn.graph import Graph, graph_test, node_metrics_by_density  # noqa: E402
from dirconn.io.graph_derivatives import software_versions, write_graph_result  # noqa: E402

METRICS = ["clustering", "global_efficiency", "path_length", "assortativity", "modularity"]


def main() -> None:
    """Run the measurement and write the JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-nodes", type=int, default=84)
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    upper = np.triu(rng.uniform(size=(args.n_nodes, args.n_nodes)), 1)
    names = [f"node{i:03d}" for i in range(args.n_nodes)]
    graph = Graph.from_array(upper + upper.T, names, directed=False, kind="structural")

    record: dict = {
        "setting": {
            "n_nodes": args.n_nodes,
            "n_null": args.n_null,
            "seed": args.seed,
            "metrics": METRICS,
            "densities": "default (0.05 to 0.30)",
            "processes": 1,
        },
        "machine": {
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
        },
        "software": software_versions(),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        t0 = time.perf_counter()
        nodes = node_metrics_by_density(graph, ["degree", "clustering"], seed=args.seed)
        t1 = time.perf_counter()
        result = graph_test(graph, METRICS, n_null=args.n_null, seed=args.seed)
        t2 = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        write_graph_result(
            result,
            nodes,
            graph=graph,
            inputs={},
            root=Path(folder),
            entities={"sub": "01"},
            datatype="dwi",
        )
    t3 = time.perf_counter()
    record["seconds"] = {
        "node_metrics_by_density": round(t1 - t0, 2),
        "graph_test": round(t2 - t1, 2),
        "write_graph_result": round(t3 - t2, 2),
        "total": round(t3 - t0, 2),
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["seconds"]))


if __name__ == "__main__":
    main()
