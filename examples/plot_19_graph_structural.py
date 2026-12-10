"""
==============================================================
Graph metrics of a structural network against a null model
==============================================================

A structural connectome is a matrix of connection weights between brain regions, for example the
streamline counts of MRtrix3 ``tck2connectome``. This tutorial makes a synthetic connectome whose
weights fall with the distance between the regions, and asks one question: are its graph metrics
different from the metrics of random graphs with the same degrees? It uses ``dirconn.graph``:
:class:`~dirconn.graph.Graph`, :func:`~dirconn.graph.graph_test`,
:func:`~dirconn.viz.plot_null` and :func:`~dirconn.graph.node_metrics_by_density`, and then the
``dirconn-graph`` command, which does the same from a CSV file. The terms (density, null
replicate, edge swap) are in the glossary.
"""

# %%
# Set-up: versions, quick mode and the seed.
import os

import matplotlib.pyplot as plt
import numpy as np

import dirconn
from dirconn.graph import Graph, graph_test, node_metrics_by_density
from dirconn.viz import plot_null

QUICK = os.environ.get("DIRCONN_QUICK") == "1"  # the tests set this; readers get the full version
SEED = 0
print(f"dirconn {dirconn.__version__}, numpy {np.__version__}")

# %%
# A spatially embedded network
# ----------------------------
# The nodes sit at random positions in a sphere of radius 50 mm. The weight of the edge between
# two nodes is ``exp(-distance / 20 mm)``, multiplied by log-normal noise, so near nodes are
# strongly connected and far nodes weakly. Every pair has a weight, as in a dense structural
# matrix; the thresholding below keeps the strongest edges.
N_NODES = 30 if QUICK else 60
rng = np.random.default_rng(SEED)
direction = rng.normal(size=(N_NODES, 3))
direction /= np.linalg.norm(direction, axis=1, keepdims=True)
radius = 50.0 * rng.uniform(size=N_NODES) ** (1 / 3)
coords_mm = direction * radius[:, None]
distance_mm = np.linalg.norm(coords_mm[:, None, :] - coords_mm[None, :, :], axis=2)
noise = rng.lognormal(sigma=0.5, size=(N_NODES, N_NODES))
noise = np.triu(noise, 1) + np.triu(noise, 1).T
weights = np.exp(-distance_mm / 20.0) * noise
np.fill_diagonal(weights, 0.0)
names = [f"node{i:02d}" for i in range(N_NODES)]
graph = Graph.from_array(
    weights, names, directed=False, kind="structural", coords=coords_mm, coord_units="mm"
)
print(graph.n_nodes, "nodes,", graph.n_edges, "edges with a weight more than 0")

# %%
# The test
# --------
# :func:`~dirconn.graph.graph_test` thresholds the graph at each density of a grid (default 0.05
# to 0.30), keeps the strongest edges as a binary graph, and computes each metric. It then makes
# null replicates: random graphs with the same degrees, made by edge swaps. Each density gets one
# p-value per metric, and the p-values of all metrics and densities are corrected together
# (FDR). ``seed`` is required, so a run can be repeated exactly.
N_NULL = 49 if QUICK else 499
result = graph_test(graph, ["clustering", "global_efficiency"], n_null=N_NULL, seed=SEED)
primary = result.table[result.table["role"] == "primary"]
print(primary[["metric", "density", "observed", "null_mean", "z", "p_adj"]].round(3).to_string())

# %%
# The figure shows the null values of clustering at each density as a box, the observed value as
# a red diamond, and ``p_adj`` above each box. The AUC in the title (the area under the curve of
# the metric over the densities) is a descriptive number: it has no p-value, because the null
# model treats the densities as independent and the observed graphs are not.
ax = plot_null(result, "clustering")
plt.show()

# %%
# What the numbers say. The lines below count the rejected tests of this run; they are not a
# promise about other networks.
alpha = result.provenance["alpha"]
for metric, rows in primary.groupby("metric"):
    rejected = int((rows["p_adj"] <= alpha).sum())
    print(f"{metric}: {rejected} of {len(rows)} densities with p_adj <= {alpha}")

# %%
# In this run, the rows with a small ``p_adj`` mark densities where the observed graph differs
# from random graphs with the same degrees. A rejection does not say why. Here the weights fall
# with distance, so near nodes tend to share neighbours, which can raise the clustering above the
# degree null model. The same rejection could also come from a topological structure that has
# nothing to do with space; the degree null model alone cannot tell these two apart. Whether a
# test rejects also depends on the number of nodes, on how fast the weights fall with distance,
# and on the noise. A null model that also keeps the edge lengths (``geometry``) is planned.

# %%
# Node-level metrics
# ------------------
# :func:`~dirconn.graph.node_metrics_by_density` computes node-level metrics on the same
# thresholded graphs. They have no p-value. The column ``definition`` names the formula: here
# ``clustering_und_bin`` (binary undirected clustering), because the thresholded graphs are
# binary.
nodes = node_metrics_by_density(graph, ["degree", "clustering"], seed=SEED)
print(nodes.groupby(["metric", "definition"]).size())
at_02 = nodes[(nodes["metric"] == "degree") & (nodes["density"] == 0.2)]
fig, ax = plt.subplots(layout="constrained")
ax.bar(np.arange(len(at_02)), at_02["value"], color="0.5")
ax.set_xlabel("node")
ax.set_ylabel("degree at density 0.2")
ax.set_title("Degree of each node")
plt.show()

# %%
# The same from the command line
# ------------------------------
# ``dirconn-graph`` reads a matrix file (for example the CSV of ``tck2connectome``), runs the
# same test and writes four files to ``OUTPUT_DIR/dirconn/sub-<label>/<datatype>/``: the test
# table, the node-level metrics, the null values and a JSON sidecar that is written last. Here
# the matrix and a node table with the coordinates go to a temporary folder first.
import subprocess
import sys
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
np.savetxt(folder / "connectome.csv", weights, delimiter=",")
rows = ["name\tx\ty\tz"]
rows += [f"{n}\t{x}\t{y}\t{z}" for n, (x, y, z) in zip(names, coords_mm, strict=True)]
(folder / "nodes.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
command = [
    sys.executable, "-m", "dirconn.cli.graph", str(folder / "connectome.csv"),
    "--labels", str(folder / "nodes.tsv"), "--coord-units", "mm",
    "--metrics", "clustering", "global_efficiency", "--seed", str(SEED),
    "--n-null", str(N_NULL), "--participant-label", "01", "--datatype", "dwi",
    "-o", str(folder / "out"),
]  # fmt: skip
done = subprocess.run(command, capture_output=True, text=True)
print("exit code:", done.returncode)
for path in sorted((folder / "out" / "dirconn").rglob("*.*")):
    print(path.relative_to(folder / "out"))

# %%
# Limitations
# -----------
# - The degree null model keeps the degree of every node and nothing else. A rejection shows a
#   difference from degree-preserving random graphs; it does not identify the cause.
# - The test is one p-value per metric and density. The AUC is descriptive.
# - The tutorial uses one synthetic network. On real connectomes the result depends on the
#   parcellation, the tractography and the density grid.
# - The graph records the assumptions that were not checked:
for check in graph.provenance.assumptions.checks:
    print(f"{check.name}: {check.status}")
