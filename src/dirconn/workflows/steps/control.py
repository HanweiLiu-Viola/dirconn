"""Control analyses run next to the main estimate."""

from __future__ import annotations

from dirconn.data.result import Connectivity
from dirconn.data.timeseries import TimeSeries
from dirconn.methods.mvar import OrderSelection
from dirconn.methods.registry import get_estimator
from dirconn.methods.time_reversal import (
    contrast_desc,
    reverse_time,
    reversed_desc,
    time_reversed_contrast,
)
from dirconn.workflows.config import ControlsConfig, EstimationConfig
from dirconn.workflows.steps.estimate import Estimate, estimate

__all__ = ["time_reversal_controls"]

#: History step recorded in the provenance of a fit on the time-reversed record.
_REVERSED_INPUT = {"step": "time_reversed_input"}


def _mark_reversed(conn: Connectivity) -> Connectivity:
    return conn.with_provenance(conn.provenance.with_step(_REVERSED_INPUT))


def _at_order(cfg: EstimationConfig, method: str, forward: Estimate) -> EstimationConfig:
    """Return ``cfg`` with the order of ``method`` fixed to the model order of ``forward``."""
    order = forward.full.provenance.model_order
    if order is None:
        return cfg
    params = {**cfg.params, method: {**cfg.params.get(method, {}), "order": int(order)}}
    return cfg.model_copy(update={"params": params})


def time_reversal_controls(
    ts: TimeSeries,
    cfg: EstimationConfig,
    controls: ControlsConfig,
    selection: OrderSelection | None,
) -> list[tuple[str, Estimate]]:
    """Compute the time reversal of each of ``controls.time_reversal_methods``, in two layers.

    For each method ``m``, in configuration order, ``F = estimate(ts, m, cfg, selection)`` is
    the fit on the record and ``R = estimate(reverse_time(ts), m, cfg_R, selection)`` the fit on
    the record reversed in time, where ``cfg_R`` is ``cfg`` with ``params[m]["order"]`` set to
    F's model order: R is fitted at F's order also when ``[estimation.<m>]`` sets an order
    criterion, as :class:`~dirconn.methods.time_reversal.TRGC` does (the order is not selected
    again on the reversed record). The contrast is ``time_reversed_contrast(F.full, R.full)``,
    reduced to ``cfg.bands`` with ``cfg.reduce`` when ``m`` is frequency resolved
    (`PipelineConfig` allows only ``"mean"`` and ``"median"`` there, which keep it
    antisymmetric). ``F`` is not returned: it is the result ``desc-<m>`` of the method task when
    ``m`` is in ``cfg.methods`` (the fit is deterministic).

    Parameters
    ----------
    ts : TimeSeries
        The prepared record.
    cfg : EstimationConfig
        Estimator parameters (``params[m]`` applies to both fits, but for the order of R),
        bands, reduction and excluded frequency ranges.
    controls : ControlsConfig
        ``time_reversal`` and ``time_reversal_methods``.
    selection : OrderSelection or None
        The record's shared order selection (`select_shared_order`); ``None`` for a fixed
        order.

    Returns
    -------
    list of (str, Estimate)
        Per method ``(reversed_desc(m), R)`` and then ``(contrast_desc(m), TR)``; empty when
        ``controls.time_reversal`` is false. ``R`` keeps the method name ``m`` in its
        provenance and records a ``{"step": "time_reversed_input"}`` history step; ``TR``
        has the method name ``contrast_desc(m)``.
    """
    if not controls.time_reversal:
        return []
    reversed_ts = reverse_time(ts)
    out: list[tuple[str, Estimate]] = []
    for method in controls.time_reversal_methods:
        forward = estimate(ts, method, cfg, selection)
        backward = estimate(reversed_ts, method, _at_order(cfg, method, forward), selection)
        backward = Estimate(
            method=backward.method,
            full=_mark_reversed(backward.full),
            bands={name: _mark_reversed(band) for name, band in backward.bands.items()},
        )
        full = time_reversed_contrast(forward.full, backward.full)
        bands = (
            {name: full.reduce_freq((lo, hi), cfg.reduce) for name, (lo, hi) in cfg.bands.items()}
            if get_estimator(method).info.frequency_resolved
            else {}
        )
        tr_desc = contrast_desc(method)
        out.append((reversed_desc(method), backward))
        out.append((tr_desc, Estimate(method=tr_desc, full=full, bands=bands)))
    return out
