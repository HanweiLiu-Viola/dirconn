"""Errors raised by :mod:`dirconn.graph`."""

from __future__ import annotations


class GraphInputError(ValueError):
    """The input matrix, labels, coordinates or conversion policy is not valid.

    The message names the failed check, the actual value and an action that solves it.
    """


class GraphMetricError(ValueError):
    """A graph metric does not support the type of the graph (directed or weighted).

    The message names the metric, the property that it does not support and an alternative.
    """


class NullModelError(ValueError):
    """A null model is not available, or it does not support the type of the graph.

    The message names the null model, the failed check and an alternative.
    """
