"""Graph analysis of connectivity matrices.

:class:`Graph` holds one graph: functional connectivity from a :class:`~dirconn.Connectivity`
result (:meth:`Graph.from_connectivity`) or structural connectivity from an external matrix
(:meth:`Graph.from_array`, :func:`dirconn.io.connectome.read_connectome`). :func:`threshold`
keeps the strongest edges, and :func:`graph_metrics` and :func:`node_metrics` compute graph
metrics, including undirected local efficiency. :func:`node_metrics` also computes participation
coefficients for a supplied community partition. :func:`node_metrics_by_density` computes
node-level metrics on the thresholded graphs of a density grid, and :func:`metric_definition`
names the formula of a metric output.
:func:`null_replicate` makes a degree-preserving null replicate, and :func:`graph_test` tests
graph-level metrics against null replicates over a density grid. The terms are defined
in ``docs/glossary.md`` and the design decisions in
``docs/decisions/0008-graph-analysis.md``.

The metrics that use networkx (betweenness, modularity) need ``pip install dirconn[graph]``.
"""

from dirconn.graph.core import Graph
from dirconn.graph.exceptions import GraphInputError, GraphMetricError, NullModelError
from dirconn.graph.metrics import (
    MetricSpec,
    graph_metrics,
    list_metrics,
    metric_definition,
    node_metrics,
)
from dirconn.graph.nodes import node_metrics_by_density
from dirconn.graph.nulls import NullReplicate, null_replicate, null_rng, pilot_rng
from dirconn.graph.testing import GraphTestResult, graph_test
from dirconn.graph.threshold import density_grid, threshold

__all__ = [
    "Graph",
    "GraphInputError",
    "GraphMetricError",
    "GraphTestResult",
    "MetricSpec",
    "NullModelError",
    "NullReplicate",
    "density_grid",
    "graph_metrics",
    "graph_test",
    "list_metrics",
    "metric_definition",
    "node_metrics",
    "node_metrics_by_density",
    "null_replicate",
    "null_rng",
    "pilot_rng",
    "threshold",
]
