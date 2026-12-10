"""End-to-end check of functional graphs: hub recovery from simulated data (rule G3-12).

The checks measure the recovery of the hub, not the recovery of all edges:

- gc: the node with the largest out-degree of the graph at density 0.20 is the hub. The check
  does not ask whether the four kept edges are the true edges.
- psi: each of the four true pairs has the edge from the hub to the target. The check does not
  ask whether other pairs have edges.

The truth, the seeds (0 to 49) and the criterion (lower Clopper-Pearson 95 % limit of the success
rate at least 0.8, that is at least 46 of 50) were fixed in ADR 0008 before the first run.

Result of the first run (2026-12-10): gc 50/50, pass. psi 44/50, lower limit 0.757: the
criterion is not met. A post-hoc diagnostic (validation/graph/psi_diagnostic/report.md) found no
implementation error: the AR(2) dynamics of the targets cancel most of the delay slope near the
hub rhythm. The psi benchmark stays unchanged and is an expected failure (``xfail``, strict):
only :class:`CriterionNotMet` counts as the expected failure, and a pass (XPASS) fails the run.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import beta

import dirconn
from dirconn import DirconnWarning, Edge, Network, dk_node
from dirconn.graph import Graph, threshold
from dirconn.simulation import NodeDynamics, simulate

pytestmark = [
    pytest.mark.slow,
    pytest.mark.filterwarnings("ignore:The graph has .* nodes:UserWarning"),
]

HUB = "cuneus-rh"
TARGETS = ("precuneus-rh", "insula-rh", "lingual-rh", "pericalcarine-rh")
FREQS = {HUB: 10.0, "precuneus-rh": 15.0, "insula-rh": 20.0, "lingual-rh": 25.0}
FREQS["pericalcarine-rh"] = 30.0
SFREQ = 100.0
N_TIMES = 12_000  # 120 s, as tutorial 1
SNR_DB = 10.0
SEEDS = range(50)
DENSITY = 0.20
PSI_BAND = (1.0, 49.0)
PSI_SEGMENT_S = 2.0  # as tutorials 9 and 10
LEVEL = 0.95
MIN_LOWER = 0.8


PSI_XFAIL_REASON = (
    "psi hub direction recovery does not meet the G3-12 criterion: 44/50 on 2026-12-10, lower "
    "limit 0.757 < 0.8. Cause: the target AR(2) dynamics of the simulation, not the code. See "
    "validation/graph/psi_diagnostic/report.md and ADR 0008."
)


class CriterionNotMet(AssertionError):
    """The success count of a benchmark is below its acceptance criterion."""


def _check_criterion(name: str, successes: int, n: int) -> float:
    lower = lower_limit(successes, n)
    print(f"{name}: {successes}/{n}, lower limit {lower:.3f}")
    if lower < MIN_LOWER:
        raise CriterionNotMet(f"{name}: {successes}/{n} (lower limit {lower:.3f} < {MIN_LOWER})")
    return lower


def _network() -> Network:
    return Network(
        nodes=[dk_node(HUB), *(dk_node(t) for t in TARGETS)],
        edges=[Edge(HUB, t, strength=0.4, delay_ms=10.0) for t in TARGETS],
        name="hub",
    )


def _data(seed: int):
    dynamics = {name: NodeDynamics(kind="oscillator", freq_hz=f) for name, f in FREQS.items()}
    sim = simulate(
        _network(),
        sfreq=SFREQ,
        n_times=N_TIMES,
        seed=seed,
        dynamics=dynamics,
        snr_db=SNR_DB,
        n_background=0,
        node_scale="unit",
    )
    return sim.roi_observations(snr_db=SNR_DB, seed=seed + 1)


def lower_limit(successes: int, n: int, level: float = LEVEL) -> float:
    """Lower limit of the two-sided Clopper-Pearson interval."""
    if successes == 0:
        return 0.0
    return float(beta.ppf((1 - level) / 2, successes, n - successes + 1))


def gc_hub_recovered(seed: int) -> bool:
    """Is the hub the unique node with the largest out-degree at density 0.20?"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        conn = dirconn.gc(_data(seed), order="bic")
        graph = threshold(Graph.from_connectivity(conn), density=DENSITY)
    out_degree = (graph.weights > 0).sum(axis=1)
    top = np.flatnonzero(out_degree == out_degree.max())
    return len(top) == 1 and graph.names[top[0]] == HUB


def psi_directions_recovered(seed: int) -> bool:
    """Has each true pair the edge from the hub to the target?"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirconnWarning)
        conn = dirconn.psi(_data(seed), bands=[PSI_BAND], segment_length=PSI_SEGMENT_S)
        graph = Graph.from_connectivity(conn)
    hub = graph.names.index(HUB)
    return all(graph.weights[hub, graph.names.index(t)] > 0 for t in TARGETS)


def test_the_criterion_needs_46_of_50():
    assert lower_limit(46, 50) >= MIN_LOWER > lower_limit(45, 50)


def test_gc_hub_out_degree_recovery():
    successes = sum(gc_hub_recovered(s) for s in SEEDS)
    _check_criterion("gc hub out-degree recovery", successes, len(SEEDS))


@pytest.mark.xfail(strict=True, raises=CriterionNotMet, reason=PSI_XFAIL_REASON)
def test_psi_hub_direction_recovery():
    successes = sum(psi_directions_recovered(s) for s in SEEDS)
    _check_criterion("psi hub direction recovery", successes, len(SEEDS))
