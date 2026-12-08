"""Fixtures shared by the report tests."""

from __future__ import annotations

import logging
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dirconn.reports.build import build_reportlets


@pytest.fixture(scope="session")
def reportlets_root(pipeline_run: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Dataset root of a copy of ``pipeline_run`` with both subjects' reportlets written once.

    Read-only; a test that changes files copies ``root.parent`` first.
    """
    out = tmp_path_factory.mktemp("reportlets") / "out"
    shutil.copytree(pipeline_run.root.parent, out)
    root = out / "dirconn"
    for subject in ("01", "02"):
        assert build_reportlets(root, subject)
    return root


#: (subject, task, acq, seconds, seed) of the design fixture: sub-01 gives two pooled units,
#: sub-02 lacks MedOn (a skipped plan), sub-03's MedOff file is cut short (a failed plan).
DESIGN_RECORDINGS = (
    ("01", "rest", "MedOff", 12, 1),
    ("01", "hold", "MedOff", 8, 2),
    ("01", "rest", "MedOn", 15, 3),
    ("02", "rest", "MedOff", 12, 4),
    ("03", "rest", "MedOff", 12, 5),
    ("03", "rest", "MedOn", 12, 6),
)


def _simulate(seconds: float, seed: int) -> Any:
    from dirconn import ChannelMeta, TimeSeries

    sfreq, burn = 256.0, 200
    n = int(seconds * sfreq) + burn
    e = np.random.default_rng(seed).standard_normal((3, n))
    x = np.zeros((3, n))
    for t in range(2, n):
        x[0, t] = 0.5 * x[0, t - 1] - 0.3 * x[0, t - 2] + e[0, t]
        x[1, t] = 0.4 * x[1, t - 1] + e[1, t]
        x[2, t] = 0.3 * x[2, t - 1] + 0.6 * x[0, t - 2] + e[2, t]
    channels = [
        ChannelMeta("M1_lh", node_kind="cortical", region="M1", hemisphere="lh"),
        ChannelMeta("M1_rh", node_kind="cortical", region="M1", hemisphere="rh"),
        ChannelMeta("STN_lh", node_kind="direct", region="STN", hemisphere="lh"),
    ]
    return TimeSeries.from_array(x[:, burn:], sfreq, channels=channels)


@pytest.fixture(scope="session")
def pipeline_run_design(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One participant run with ``DESIGN_CONFIG`` on a small simulated ROI dataset.

    sub-01 is pooled into ``sub-01_task-pooled_acq-MedOff`` (rest and hold) and ``...MedOn``;
    the plan of sub-02 is skipped (missing condition) and that of sub-03 fails (a FIF file cut
    short), so the run exits with 1. Returns a ``PipelineRun``; read-only.
    """
    from dirconn import write_roi_bids
    from dirconn.data.exceptions import DirconnWarning
    from dirconn.workflows.config import load_config
    from dirconn.workflows.inputs import discover
    from dirconn.workflows.log import close_logging
    from dirconn.workflows.participant import run_participant
    from dirconn.workflows.provenance import Resources
    from tests.conftest import PipelineRun
    from tests.reports._configs import DESIGN_CONFIG

    tmp = tmp_path_factory.mktemp("design_report")
    bids = tmp / "bids"
    for sub, task, acq, seconds, seed in DESIGN_RECORDINGS:
        write_roi_bids(
            _simulate(seconds, seed),
            bids / "derivatives" / "roi",
            subject=sub,
            task=task,
            acquisition=acq,
            description="DK",
        )
    (fif,) = (bids / "derivatives" / "roi" / "sub-03").rglob("*acq-MedOff*_eeg.fif")
    fif.write_bytes(fif.read_bytes()[:100])
    config_path = tmp / "config.toml"
    config_path.write_text(DESIGN_CONFIG, encoding="utf-8")
    cfg = load_config(config_path)
    units = discover(bids, level=cfg.input.level, datatypes=cfg.input.datatypes, description="DK")
    out = tmp / "out"
    logger = logging.getLogger("dirconn")
    state = (list(logger.handlers), logger.level, logger.propagate)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DirconnWarning)
            summary = run_participant(
                cfg,
                bids_dir=bids,
                out_dir=out,
                units=units,
                resources=Resources(nprocs=1, omp_nthreads=1, mem_mb=None, work_dir=out / "work"),
                argv=["dirconn-bids", str(bids), str(out), "participant"],
                verbosity=1,
            )
    finally:
        close_logging()
        logger.handlers[:] = state[0]
        logger.setLevel(state[1])
        logger.propagate = state[2]
    return PipelineRun(out / "dirconn", bids, cfg, units, summary)
