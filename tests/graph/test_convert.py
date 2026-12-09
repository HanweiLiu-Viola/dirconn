"""Conversion rules R1 to R7 of Graph.from_connectivity."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from dirconn import Connectivity, TimeSeries
from dirconn.data.channels import ChannelMeta
from dirconn.data.exceptions import DirconnWarning
from dirconn.data.provenance import Provenance
from dirconn.graph import Graph, GraphInputError
from dirconn.methods.base import Estimator, MethodInfo
from dirconn.methods.coherency import PSI
from dirconn.methods.granger import GC
from dirconn.methods.time_reversal import TRGC
from tests.helpers import AbsCorr

pytestmark = pytest.mark.filterwarnings("ignore::dirconn.data.exceptions.DirconnWarning")

SFREQ = 100.0
NAMES = ("x", "y", "z")


@dataclass(frozen=True)
class ComplexStub(Estimator):
    """Complex-valued, undirected stand-in for rule R6."""

    info = MethodInfo(name="complexstub", backend="test stub", directed=False, complex_valued=True)

    def _fit(self, data: TimeSeries) -> Connectivity:
        raise NotImplementedError


def _lagged(seed=0, n_times=6000, delay=3):
    """x leads y by ``delay`` samples; z is independent noise."""
    rng = np.random.default_rng(seed)
    src = rng.standard_normal(n_times + delay)
    x = np.stack([src[delay:], src[:n_times], rng.standard_normal(n_times)])
    x = x + 0.7 * rng.standard_normal((3, n_times))
    return TimeSeries.from_array(x, SFREQ, names=list(NAMES))


def _conn(values, method, freqs=None, times=None, history=()):
    values = np.array(values, dtype=float if not np.iscomplexobj(values) else complex)
    provenance = Provenance(method=method, history=history)
    return Connectivity.from_array(
        values, source=NAMES, freqs=freqs, times=times, provenance=provenance
    )


def _anti(a=0.4, b=-0.2, c=0.1):
    return np.array([[np.nan, a, b], [-a, np.nan, c], [-b, -c, np.nan]])


# ---------------------------------------------------------------------- R2 on real estimates


@pytest.mark.parametrize("estimator", [PSI(segment_length=2.0, bands=[(2, 20)]), TRGC()])
def test_r2_keeps_the_direction_of_a_lagged_system(estimator):
    conn = estimator.fit(_lagged())
    g = Graph.from_connectivity(conn)
    assert g.directed
    assert g.weights[0, 1] > 0 and g.weights[1, 0] == 0
    # at most one edge per pair
    assert not np.any((g.weights > 0) & (g.weights.T > 0))
    assert g.provenance.history[-1]["rule"] == "R2"


def test_r2_after_net_direction():
    conn = GC().fit(_lagged()).net_direction()
    g = Graph.from_connectivity(conn)
    assert g.provenance.history[-1]["rule"] == "R2"
    assert g.weights[0, 1] > 0 and g.weights[1, 0] == 0


# ---------------------------------------------------------------------- R1


def test_r1_uses_values_as_directed_weights():
    conn = GC().fit(_lagged())
    g = Graph.from_connectivity(conn)
    off = ~np.eye(3, dtype=bool)
    expected = np.clip(conn.values[:, :, 0, 0], 0, None)
    np.testing.assert_array_equal(g.weights[off], expected[off])
    assert g.directed and g.kind == "functional"


def test_r1_negative_values():
    values = np.array([[np.nan, 0.3, -0.01], [0.1, np.nan, 0.2], [0.0, 0.05, np.nan]])
    conn = _conn(values, "gc")
    with pytest.raises(GraphInputError, match="negative"):
        Graph.from_connectivity(conn)
    g = Graph.from_connectivity(conn, negative="zero")
    assert g.weights[0, 2] == 0
    assert g.provenance.history[-1]["negative_zeroed"] == 1
    with pytest.raises(GraphInputError, match="negative must be"):
        Graph.from_connectivity(conn, negative="clip")


def test_r1_rejects_a_policy():
    with pytest.raises(GraphInputError, match="takes no policy"):
        Graph.from_connectivity(_conn(np.abs(_anti()), "gc"), policy="magnitude")


# ---------------------------------------------------------------------- R3, R4


def test_r3_needs_magnitude():
    conn = _conn(_anti(), "imcoh", freqs=[10.0])
    with pytest.raises(GraphInputError, match="policy"):
        Graph.from_connectivity(conn)
    with pytest.raises(GraphInputError, match="allows policy"):
        Graph.from_connectivity(conn, policy="positive")
    g = Graph.from_connectivity(conn, policy="magnitude")
    assert not g.directed
    assert g.weights[0, 1] == g.weights[1, 0] == pytest.approx(0.4)


def test_r4_policies():
    values = np.array([[np.nan, 0.3, -0.2], [-0.1, np.nan, 0.0], [0.4, -0.5, np.nan]])
    conn = _conn(values, "pcmci")
    with pytest.raises(GraphInputError, match="policy"):
        Graph.from_connectivity(conn)
    positive = Graph.from_connectivity(conn, policy="positive").weights
    negative = Graph.from_connectivity(conn, policy="negative").weights
    magnitude = Graph.from_connectivity(conn, policy="magnitude").weights
    assert positive[0, 1] == 0.3 and positive[0, 2] == 0
    assert negative[0, 2] == 0.2 and negative[0, 1] == 0
    np.testing.assert_allclose(magnitude, positive + negative)


# ---------------------------------------------------------------------- R5, R6, R7


def test_r5_undirected_symmetric():
    conn = AbsCorr().fit(_lagged())
    g = Graph.from_connectivity(conn)
    assert not g.directed
    assert g.provenance.history[-1]["rule"] == "R5"
    values = conn.values[:, :, 0, 0].copy()
    values[0, 1] += 0.1
    with pytest.raises(GraphInputError, match="symmetric"):
        Graph.from_connectivity(_conn(values, "abscorr"))


def test_r6_complex_needs_policy():
    phase = np.exp(1j * np.array([[0, 0.5, -0.3], [-0.5, 0, 0.2], [0.3, -0.2, 0]]))
    values = 0.6 * phase
    np.fill_diagonal(values, np.nan)
    conn = _conn(values, "complexstub")
    with pytest.raises(GraphInputError, match="policy"):
        Graph.from_connectivity(conn)
    g = Graph.from_connectivity(conn, policy="abs")
    assert g.weights[0, 1] == pytest.approx(0.6)
    with pytest.raises(GraphInputError, match="imag_policy"):
        Graph.from_connectivity(conn, policy="imag")
    imag = Graph.from_connectivity(conn, policy="imag", imag_policy="magnitude")
    assert imag.weights[0, 1] == pytest.approx(0.6 * np.sin(0.5))
    assert imag.provenance.history[-1]["rule_after_complex"] == "R3"
    with pytest.raises(GraphInputError, match="only allowed"):
        Graph.from_connectivity(conn, policy="abs", imag_policy="magnitude")


def test_r7_unregistered_method():
    with pytest.raises(GraphInputError, match="R7"):
        Graph.from_connectivity(_conn(np.abs(_anti()), "my_method"))


# ---------------------------------------------------------------------- selection and nodes


def test_frequency_and_time_selection():
    rng = np.random.default_rng(0)
    values = rng.random((3, 3, 4, 2))
    conn = _conn(values, "pdc", freqs=[5.0, 10.0, 15.0, 20.0], times=[0.0, 1.0])
    with pytest.raises(GraphInputError, match="4 frequencies"):
        Graph.from_connectivity(conn, time=0.0)
    with pytest.raises(GraphInputError, match="2 time points"):
        Graph.from_connectivity(conn, freq=10.0)
    with pytest.raises(GraphInputError, match="not a coordinate"):
        Graph.from_connectivity(conn, freq=11.0, time=0.0)
    with pytest.raises(GraphInputError, match="not both"):
        Graph.from_connectivity(conn, freq=10.0, band=(5, 15), time=0.0)
    g = Graph.from_connectivity(conn, freq=10.0, time=1.0)
    assert g.weights[0, 1] == values[0, 1, 1, 1]
    banded = Graph.from_connectivity(conn, band=(5, 10), time=0.0)
    assert banded.weights[0, 1] == pytest.approx(values[0, 1, :2, 0].mean())


def test_nan_off_diagonal_is_rejected():
    values = np.abs(_anti())
    values[0, 1] = np.nan
    with pytest.raises(GraphInputError, match="NaN or infinite"):
        Graph.from_connectivity(_conn(values, "gc"))


def test_nodes_and_sensor_warning():
    conn = _conn(np.abs(_anti()), "gc")
    with pytest.raises(GraphInputError, match="mismatch"):
        Graph.from_connectivity(conn, nodes=[ChannelMeta(n) for n in ("a", "b", "c")])
    nodes = [ChannelMeta(name, node_kind="sensor") for name in NAMES]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Graph.from_connectivity(conn, nodes=nodes)
    assert any("Volume conduction" in str(w.message) for w in caught)
    assert all(issubclass(w.category, DirconnWarning) for w in caught)


def test_conversion_does_not_modify_the_result():
    conn = _conn(_anti(), "psi", freqs=[10.0])
    before = conn.values.copy()
    Graph.from_connectivity(conn)
    np.testing.assert_array_equal(conn.values, before)
