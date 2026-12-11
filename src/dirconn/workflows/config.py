"""Typed pipeline configuration: pydantic models, TOML loading, overrides, hashes and dumping.

The configuration is a tree of frozen, strict models (unknown keys are errors). The defaults live
twice on purpose, in the model fields and in the commented ``_data/default_config.toml``, and a test
asserts the two agree. ``config_hash`` identifies a whole configuration, ``analysis_hash`` only the
sections that change numerical results (it keys per-task caches).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dirconn.methods.registry import REGISTRY

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

__all__ = [
    "CORRECTION_METHODS",
    "SURROGATES",
    "ControlsConfig",
    "DesignConfig",
    "EstimationConfig",
    "ExcludeEntry",
    "ExecutionConfig",
    "FreqGrid",
    "InputConfig",
    "LockConfig",
    "OutputConfig",
    "PipelineConfig",
    "PrepareConfig",
    "StatisticsConfig",
    "analysis_hash",
    "apply_overrides",
    "config_hash",
    "dump_config",
    "load_config",
]

#: Surrogate generators selectable by name (``block_shuffle`` is sized by ``block_seconds``).
SURROGATES: tuple[str, ...] = (
    "phase_randomize",
    "aaft",
    "iaaft",
    "circular_shift",
    "trial_shuffle",
    "block_shuffle",
)
#: Multiple-comparison corrections accepted by ``dirconn.stats.correction.adjust_pvalues``.
CORRECTION_METHODS: tuple[str, ...] = ("fdr_bh", "bonferroni", "none")

_SCHEMA_VERSION = 1


_NULL = "null"


def _null_sentinel(value: Any) -> Any:
    """Map the string ``"null"`` (any case) to ``None``; TOML has no null of its own."""
    if isinstance(value, str) and value.strip().lower() == _NULL:
        return None
    return value


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


_ENTITY_KEYS = ("sub", "ses", "task", "acq", "run")


class ExcludeEntry(_Section):
    """One recording left out of the run, with the reason.

    An entry names every entity the recording has: it matches a recording only when all five
    values are equal, ``None`` meaning that the recording has no such entity. Values may carry
    their BIDS prefix (``sub-01``); it is removed when read.

    Parameters
    ----------
    sub : str
        Subject label.
    ses, task, acq, run : str or None
        The other entities of the recording.
    reason : str
        Why the recording is left out; written to the provenance.
    """

    sub: str
    ses: str | None = None
    task: str | None = None
    acq: str | None = None
    run: str | None = None
    reason: str = Field(min_length=1)

    @field_validator(*_ENTITY_KEYS, mode="before")
    @classmethod
    def _strip_prefix(cls, value: Any, info: Any) -> Any:
        value = _null_sentinel(value)
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if isinstance(value, str):
            prefix = f"{info.field_name}-"
            if value.startswith(prefix):
                value = value[len(prefix) :]
            if not value:
                raise ValueError(f"{info.field_name} must not be empty.")
        return value

    def entities(self) -> dict[str, str]:
        """Return the set entities, keyed ``sub ses task acq run`` in that order."""
        values = (self.sub, self.ses, self.task, self.acq, self.run)
        return {key: v for key, v in zip(_ENTITY_KEYS, values, strict=True) if v is not None}

    def label(self) -> str:
        """Return the label of the recording it names, e.g. ``sub-01_task-rest_acq-MedOn``."""
        return "_".join(f"{key}-{value}" for key, value in self.entities().items())


class InputConfig(_Section):
    """What to analyse: node level, data types, node kinds and the parcellation description.

    Parameters
    ----------
    level : {"roi", "sensor"}
        Node level of the input time series.
    datatypes : tuple of str
        BIDS data types to include.
    node_kinds : tuple of str
        Kinds of nodes to keep (for example ``"cortical"``, ``"direct"``).
    description : str or None
        BIDS ``desc`` entity selecting the parcellation, or ``None`` for no filter.
    exclude : tuple of ExcludeEntry
        Recordings left out of the run (``[[input.exclude]]`` tables). Each entry must match
        exactly one recording of the dataset, before any participant or filter-file selection.
    """

    level: Literal["roi", "sensor"] = "roi"
    datatypes: tuple[str, ...] = ("meg", "eeg", "ieeg")
    node_kinds: tuple[str, ...] = ("cortical", "direct")
    description: str | None = "DK"
    exclude: tuple[ExcludeEntry, ...] = ()

    _description_null = field_validator("description", mode="before")(_null_sentinel)


class LockConfig(_Section):
    """Event-locked epoching.

    Parameters
    ----------
    events : tuple of str
        Event names to lock to; empty means continuous data.
    tmin, tmax : float
        Window around each event in seconds.
    """

    events: tuple[str, ...] = ()
    tmin: float = -1.0
    tmax: float = 1.0

    @model_validator(mode="after")
    def _check(self) -> LockConfig:
        if not self.tmin < self.tmax:
            raise ValueError(f"tmin must be below tmax, got ({self.tmin}, {self.tmax}).")
        return self


class PrepareConfig(_Section):
    """Preprocessing applied before estimation.

    Parameters
    ----------
    resample_hz : float or None
        Target sampling rate, or ``None`` to keep the original one.
    zscore : bool
        Standardise each channel.
    bad_segments : {"mask", "ignore"}
        Mask annotated bad segments out of the estimate, or ignore the annotations.
    pad_bad_seconds : float
        Extra seconds masked on both sides of each bad segment.
    keep_annotations : tuple of str
        Description prefixes of the annotations whose samples are kept (for example
        ``("rest",)``); empty keeps every sample. Case-sensitive.
    bad_annotations : tuple of str
        Description prefixes of the annotations whose samples are masked; case-sensitive.
        An annotation covers the samples from ``floor(onset * sfreq)`` to
        ``ceil((onset + duration) * sfreq)``, onsets counted from the first sample.
    reject_robust_z : float or None
        Spike rejection: a sample where any channel lies more than this many robust standard
        deviations (``1.4826 * MAD``) from its median over the valid samples is masked; ``None``
        turns it off.
    reject_pad_seconds : float
        Seconds masked on both sides of every rejected sample (``int(seconds * sfreq)``
        samples).
    min_valid_run_seconds : float
        Valid runs shorter than this are masked; 0 keeps every run.
    zscore_scope : {"recording"}
        The z-score uses the mean and standard deviation over all valid samples of the
        recording; invalid samples are set to 0.
    lock : LockConfig
        Event-locked epoching.
    """

    resample_hz: float | None = Field(default=250.0, gt=0)
    zscore: bool = True
    bad_segments: Literal["mask", "ignore"] = "mask"
    pad_bad_seconds: float = Field(default=0.0, ge=0)
    keep_annotations: tuple[str, ...] = ()
    bad_annotations: tuple[str, ...] = ("BAD",)
    reject_robust_z: float | None = Field(default=None, gt=0)
    reject_pad_seconds: float = Field(default=0.0, ge=0)
    min_valid_run_seconds: float = Field(default=0.0, ge=0)
    zscore_scope: Literal["recording"] = "recording"
    lock: LockConfig = LockConfig()

    _resample_null = field_validator("resample_hz", mode="before")(_null_sentinel)
    _reject_null = field_validator("reject_robust_z", mode="before")(_null_sentinel)

    @property
    def cleans(self) -> bool:
        """Whether the cleaning steps run (annotation selection, spike and short-run removal, crop).

        True when ``keep_annotations`` is set, ``reject_robust_z`` is not ``None`` or
        ``min_valid_run_seconds`` is positive.
        """
        return (
            bool(self.keep_annotations)
            or self.reject_robust_z is not None
            or self.min_valid_run_seconds > 0
        )

    @model_validator(mode="after")
    def _cleaning_needs_the_mask(self) -> PrepareConfig:
        if self.cleans and self.bad_segments == "ignore":
            raise ValueError(
                "keep_annotations, reject_robust_z and min_valid_run_seconds select valid samples "
                'and need bad_segments = "mask"; "ignore" drops the mask.'
            )
        return self

    @field_validator("keep_annotations", "bad_annotations")
    @classmethod
    def _prefixes_not_empty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not p for p in value):
            raise ValueError("an annotation prefix must not be empty (it would match everything).")
        return value


def _default_bands() -> dict[str, tuple[float, float]]:
    return {"theta": (4.0, 8.0), "beta_low": (13.0, 20.0), "beta_high": (20.0, 30.0)}


#: Keyword arguments of the spectral estimators that set the frequency axis themselves.
_FREQUENCY_KEYS = frozenset({"freqs", "fmax", "n_freqs"})


def _has_field(method: str, name: str) -> bool:
    """Whether the estimator class of ``method`` has a field ``name``."""
    cls = REGISTRY[method]
    return dataclasses.is_dataclass(cls) and any(f.name == name for f in dataclasses.fields(cls))


def _takes_freqs(method: str) -> bool:
    """Whether the estimator class of ``method`` has a ``freqs`` field (and so gets the grid)."""
    return _has_field(method, "freqs")


class FreqGrid(_Section):
    """An explicit, evenly spaced frequency grid; the TOML sub-table ``[estimation.freqs]``.

    Parameters
    ----------
    start : float
        First frequency in Hz, at least 0.
    stop : float
        Last frequency in Hz, above ``start`` and a whole number of steps from it.
    step : float
        Spacing in Hz, above 0.
    """

    start: float = Field(ge=0, allow_inf_nan=False)
    stop: float = Field(allow_inf_nan=False)
    step: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check(self) -> FreqGrid:
        if not self.stop > self.start:
            raise ValueError(f"stop must be above start, got ({self.start}, {self.stop}).")
        n = (self.stop - self.start) / self.step
        if abs(n - round(n)) > 1e-9 * max(1.0, n):
            raise ValueError(
                f"stop - start must be a whole number of steps; ({self.stop} - {self.start}) / "
                f"{self.step} = {n:g}. Change stop so that the grid ends on it."
            )
        return self

    def values(self) -> np.ndarray:
        """Return the grid, ``np.arange(start, stop + step / 2, step)`` clamped to ``stop``, in Hz.

        ``np.arange`` may put the last point a few ulps above ``stop`` (``(0.1, 50, 0.1)`` ends
        at ``50.00000000000001``); the clamp makes it end at ``stop`` exactly, so a grid ending at
        the Nyquist frequency is accepted by the estimators. Points below ``stop`` are unchanged.
        """
        return np.minimum(np.arange(self.start, self.stop + self.step / 2, self.step), self.stop)


class EstimationConfig(_Section):
    """Connectivity estimation.

    Parameters
    ----------
    methods : tuple of str
        Method names from the registry. Control estimators (``report_kind == "control"``, that
        is ``trgc``) are not allowed here; they run through the ``[controls]`` section.
    order : int or {"aic", "bic", "hqc", "cv"}
        Model order or the criterion that selects it.
    order_max : int
        Upper bound for criterion-based order selection.
    bands : dict of str to (float, float)
        Named frequency bands in Hz; each needs ``0 <= lo < hi``.
    reduce : {"mean", "median", "max", "peak_freq"}
        How a spectrum is reduced to one value per band.
    exclude_freqs : tuple of (float, float)
        Frequency ranges (for example line noise) excluded from band reduction.
    freqs : FreqGrid or None
        Explicit frequency axis of the estimators that take one (the classes with a ``freqs``
        field); ``None`` keeps each estimator's own axis. With a grid, every band must lie
        within ``[start, stop]``, and the methods that get the grid may not set ``freqs``,
        ``fmax`` or ``n_freqs`` in ``params``.
    params : dict of str to dict
        Per-method keyword arguments; the TOML sub-table ``[estimation.<method>]``. Each key
        must be a registry name, and in ``methods`` or, with ``controls.time_reversal``, in
        ``controls.time_reversal_methods`` (`PipelineConfig` checks the latter).
    """

    methods: tuple[str, ...] = ("gc",)
    order: int | Literal["aic", "bic", "hqc", "cv"] = "bic"
    order_max: int = Field(default=30, ge=1)
    bands: dict[str, tuple[float, float]] = _default_bands()
    reduce: Literal["mean", "median", "max", "peak_freq"] = "mean"
    exclude_freqs: tuple[tuple[float, float], ...] = ()
    freqs: FreqGrid | None = None
    params: dict[str, dict[str, Any]] = {}

    _freqs_null = field_validator("freqs", mode="before")(_null_sentinel)

    @model_validator(mode="before")
    @classmethod
    def _tables_to_params(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        known = set(cls.model_fields)
        moved = {k: v for k, v in data.items() if k not in known and isinstance(v, Mapping)}
        if not moved:
            return data
        out = {k: v for k, v in data.items() if k not in moved}
        out["params"] = {**dict(out.get("params") or {}), **moved}
        return out

    @field_validator("order")
    @classmethod
    def _order_positive(cls, value: int | str) -> int | str:
        if isinstance(value, int) and value < 1:
            raise ValueError(f"order must be at least 1, got {value}.")
        return value

    @model_validator(mode="after")
    def _check(self) -> EstimationConfig:
        unknown = [m for m in self.methods if m not in REGISTRY]
        if unknown:
            raise ValueError(f"unknown method(s) {unknown}; available: {sorted(REGISTRY)}.")
        if not self.methods:
            raise ValueError("methods must not be empty.")
        controls = [m for m in self.methods if REGISTRY[m].info.report_kind == "control"]
        if controls:
            raise ValueError(
                f"method(s) {controls} are controls, not estimation methods; remove them from "
                "estimation.methods and use the [controls] section (time_reversal = true "
                "writes desc-trgc)."
            )
        if not self.bands:
            raise ValueError("bands must not be empty.")
        for name, (lo, hi) in self.bands.items():
            if lo < 0 or not lo < hi:
                raise ValueError(f"band {name!r} must satisfy 0 <= lo < hi, got ({lo}, {hi}).")
        for lo, hi in self.exclude_freqs:
            if lo < 0 or not lo < hi:
                raise ValueError(
                    f"exclude_freqs range must satisfy 0 <= lo < hi, got ({lo}, {hi})."
                )
        # whether a params method is in `methods` is checked by PipelineConfig, which also knows
        # controls.time_reversal_methods (R7); only unknown names are refused here
        unknown_params = [m for m in self.params if m not in REGISTRY]
        if unknown_params:
            raise ValueError(
                f"params given for unknown method(s) {unknown_params}; "
                f"available: {sorted(REGISTRY)}."
            )
        if "bands" in self.params.get("psi", {}):
            raise ValueError(
                "psi takes its bands from estimation.bands; remove bands from [estimation.psi]."
            )
        if self.freqs is not None:
            grid = self.freqs
            for name, (lo, hi) in self.bands.items():
                if lo < grid.start or hi > grid.stop:
                    raise ValueError(
                        f"band {name!r} ({lo}, {hi}) Hz is not inside the grid estimation.freqs "
                        f"({grid.start} to {grid.stop} Hz); every band must lie within it."
                    )
            for method, kwargs in self.params.items():
                if method not in REGISTRY or not _takes_freqs(method):
                    continue  # this estimator keeps its own frequency axis
                clash = sorted(_FREQUENCY_KEYS & set(kwargs))
                if clash:
                    raise ValueError(
                        f"[estimation.{method}] sets {clash}, which conflicts with "
                        "estimation.freqs; give the frequency axis in one place only."
                    )
        return self


class StatisticsConfig(_Section):
    """Significance testing.

    Parameters
    ----------
    test : {"surrogate", "analytic", "none"}
        Kind of test.
    surrogate : str
        ``"auto"`` or a generator name from ``SURROGATES``. ``"auto"`` is ``block_shuffle`` for
        continuous records and ``trial_shuffle`` for epoched ones (both carry masks).
    block_seconds : float
        Block length of ``block_shuffle`` in seconds (converted to samples with the record's
        sampling rate).
    n_surrogates : int
        Number of surrogates.
    alpha : float
        Significance level.
    correction : str
        Multiple-comparison correction, one of ``CORRECTION_METHODS``.
    """

    test: Literal["surrogate", "analytic", "none"] = "surrogate"
    surrogate: str = "auto"
    block_seconds: float = Field(default=5.0, gt=0)
    n_surrogates: int = Field(default=200, ge=1)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    correction: str = "fdr_bh"

    @model_validator(mode="after")
    def _check(self) -> StatisticsConfig:
        if self.surrogate != "auto" and self.surrogate not in SURROGATES:
            raise ValueError(
                f"surrogate must be 'auto' or one of {SURROGATES}, got {self.surrogate!r}."
            )
        if self.correction not in CORRECTION_METHODS:
            raise ValueError(
                f"correction must be one of {CORRECTION_METHODS}, got {self.correction!r}."
            )
        return self


class ControlsConfig(_Section):
    """Control analyses.

    Parameters
    ----------
    time_reversal : bool
        Also compute time-reversed controls.
    time_reversal_methods : tuple of str
        Methods whose time reversal is computed when ``time_reversal`` is set: each is fitted
        on the time-reversed record (``desc-<m>rev``) and contrasted with its fit on the record
        (``desc-<m>tr``; ``desc-trgc`` for gc). Each must be a method whose ``MethodInfo`` has
        ``supports_time_reversal`` (gc, ssgc); no repeats; not empty when ``time_reversal`` is
        set. They need not be in ``estimation.methods``. For a frequency-resolved method (ssgc)
        `PipelineConfig` requires ``estimation.reduce`` to be ``"mean"`` or ``"median"``, which
        keep the contrast antisymmetric in its bands.
    spectral_range_check : bool
        Check that the requested bands lie within the usable spectral range.
    """

    time_reversal: bool = True
    time_reversal_methods: tuple[str, ...] = ("gc",)
    spectral_range_check: bool = True

    @model_validator(mode="after")
    def _check(self) -> ControlsConfig:
        allowed = sorted(m for m, cls in REGISTRY.items() if cls.info.supports_time_reversal)
        bad = [m for m in self.time_reversal_methods if m not in allowed]
        if bad:
            raise ValueError(
                f"time_reversal_methods {bad} do not support time reversal; allowed: {allowed}."
            )
        repeated = sorted(
            {m for m in self.time_reversal_methods if self.time_reversal_methods.count(m) > 1}
        )
        if repeated:
            raise ValueError(f"time_reversal_methods has repeated method(s) {repeated}.")
        if self.time_reversal and not self.time_reversal_methods:
            raise ValueError(
                "time_reversal_methods must not be empty when time_reversal is set; "
                "set time_reversal = false to turn the control off."
            )
        return self


#: Band reductions that keep an antisymmetric spectrum antisymmetric (``max`` of ``-x`` is
#: ``-min x``, and ``peak_freq`` gives a frequency).
_ANTISYMMETRIC_REDUCE: tuple[str, ...] = ("mean", "median")


class OutputConfig(_Section):
    """Output options.

    Parameters
    ----------
    long_table : bool
        Write the long-format results table.
    """

    long_table: bool = True


class ExecutionConfig(_Section):
    """Execution options.

    Parameters
    ----------
    seed : int
        Base random seed.
    fail_fast : bool
        Stop at the first failing task instead of recording it and continuing.
    """

    seed: int = 20261115
    fail_fast: bool = False


#: A BIDS label: letters and digits only. Use ``fullmatch``: ``$`` also matches before a final
#: newline.
_BIDS_LABEL = re.compile(r"[A-Za-z0-9]+")

_DesignEntity = Literal["task", "acq", "run"]


class DesignConfig(_Section):
    """A paired design: two conditions per subject, each pooled from several recordings.

    The optional ``[design]`` section. Recordings of a subject that share a value of
    ``condition_entity`` form one condition and are concatenated into one analysis unit;
    the two conditions are then cut to the same number of valid samples and fitted with a
    shared model order.

    Parameters
    ----------
    condition_entity : {"task", "acq", "run"}
        BIDS entity whose value names the condition. ``ses`` is not supported: it places the
        design record.
    conditions : tuple of (str, str)
        The two condition values, distinct BIDS labels (letters and digits).
    combine_over : tuple of {"task", "acq", "run"}
        Entities whose values are pooled within a condition; no repeats, and not
        ``condition_entity``.
    combined_task_label : str
        ``task`` label of the pooled units, a BIDS label.
    shared_order : {"max"}
        How the shared model order is taken from the two conditions' orders.
    match_samples : {"first"}
        How the conditions are cut to the same number of valid samples: the first ones are
        kept.
    min_valid_seconds : float
        Fewest valid seconds a condition may have after the cut; a subject below it is skipped.
    """

    condition_entity: _DesignEntity = "acq"
    conditions: tuple[str, str]
    combine_over: tuple[_DesignEntity, ...] = ("task", "run")
    combined_task_label: str = "pooled"
    shared_order: Literal["max"] = "max"
    match_samples: Literal["first"] = "first"
    min_valid_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)

    @field_validator("conditions")
    @classmethod
    def _conditions_are_labels(cls, value: tuple[str, str]) -> tuple[str, str]:
        bad = [c for c in value if not _BIDS_LABEL.fullmatch(c)]
        if bad:
            raise ValueError(f"conditions must be BIDS labels (letters and digits), got {bad}.")
        if value[0] == value[1]:
            raise ValueError(f"the two conditions must differ, got {list(value)}.")
        return value

    @field_validator("combined_task_label")
    @classmethod
    def _task_label_is_a_label(cls, value: str) -> str:
        if not _BIDS_LABEL.fullmatch(value):
            raise ValueError(
                f"combined_task_label must be a BIDS label (letters and digits), got {value!r}."
            )
        return value

    @model_validator(mode="after")
    def _check(self) -> DesignConfig:
        if len(set(self.combine_over)) != len(self.combine_over):
            raise ValueError(f"combine_over has repeated entities: {list(self.combine_over)}.")
        if self.condition_entity in self.combine_over:
            raise ValueError(
                f"combine_over must not contain the condition entity {self.condition_entity!r}; "
                "recordings of different conditions are never pooled."
            )
        return self


class PipelineConfig(_Section):
    """The full pipeline configuration.

    Parameters
    ----------
    schema_version : int
        Must be 1.
    input, prepare, estimation, statistics, controls, output, execution
        The sections; see their classes.
    design : DesignConfig or None
        The optional paired design (``[design]``); ``None`` analyses every recording on its
        own. With a design, ``[estimation.<m>]`` may not set ``order`` for an estimator with an
        ``order`` field: both conditions are fitted at the design's shared order. Nor may
        ``estimation.methods`` or ``controls.time_reversal_methods`` name a method without mask
        support (``MethodInfo.supports_mask``): a pooled series always carries a mask.
    """

    schema_version: int = _SCHEMA_VERSION
    input: InputConfig = InputConfig()
    prepare: PrepareConfig = PrepareConfig()
    estimation: EstimationConfig = EstimationConfig()
    statistics: StatisticsConfig = StatisticsConfig()
    controls: ControlsConfig = ControlsConfig()
    output: OutputConfig = OutputConfig()
    execution: ExecutionConfig = ExecutionConfig()
    design: DesignConfig | None = None

    _design_null = field_validator("design", mode="before")(_null_sentinel)

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {self.schema_version}; expected {_SCHEMA_VERSION}."
            )
        configured = set(self.estimation.methods)
        if self.controls.time_reversal:
            configured |= set(self.controls.time_reversal_methods)
        stray = [m for m in self.estimation.params if m not in configured]
        if stray:
            raise ValueError(
                f"params given for method(s) {stray} that are not in methods (nor in "
                "controls.time_reversal_methods with controls.time_reversal set)."
            )
        if self.controls.time_reversal and self.estimation.reduce not in _ANTISYMMETRIC_REDUCE:
            banded = [
                m
                for m in self.controls.time_reversal_methods
                if REGISTRY[m].info.frequency_resolved
            ]
            if banded:
                raise ValueError(
                    f"estimation.reduce = {self.estimation.reduce!r} does not keep the "
                    f"time-reversed contrast of {banded} antisymmetric in its bands; use one of "
                    f"{list(_ANTISYMMETRIC_REDUCE)}, or remove {banded} from "
                    "controls.time_reversal_methods."
                )
        if self.design is not None:
            ordered = [
                m
                for m, kwargs in self.estimation.params.items()
                if "order" in kwargs and _has_field(m, "order")
            ]
            if ordered:
                tables = ", ".join(f"[estimation.{m}] order" for m in ordered)
                raise ValueError(
                    f"{tables}: with [design] both conditions are fitted at the design's shared "
                    "order (selected by estimation.order, or estimation.order itself when fixed); "
                    f"remove {tables}."
                )
            used = list(self.estimation.methods)
            if self.controls.time_reversal:
                used += [m for m in self.controls.time_reversal_methods if m not in used]
            maskless = [m for m in used if not REGISTRY[m].info.supports_mask]
            if maskless:
                raise ValueError(
                    f"method(s) {maskless} do not support masked samples, but with [design] "
                    "every pooled series carries a mask (the boundaries between the concatenated "
                    "recordings, and the samples after the first n_keep valid ones); remove "
                    f"{maskless} from estimation.methods and controls.time_reversal_methods."
                )
        fs = self.prepare.resample_hz
        if fs is not None:
            nyquist = fs / 2.0
            for name, (_, hi) in self.estimation.bands.items():
                if hi >= nyquist:
                    raise ValueError(
                        f"band {name!r} upper edge {hi} Hz is not below the Nyquist frequency "
                        f"{nyquist} Hz (resample_hz={fs})."
                    )
            grid = self.estimation.freqs
            if grid is not None and grid.stop > nyquist:
                raise ValueError(
                    f"estimation.freqs stop {grid.stop} Hz is above the Nyquist frequency "
                    f"{nyquist} Hz (resample_hz={fs})."
                )
        if self.statistics.test == "analytic":
            banded = [m for m in self.estimation.methods if REGISTRY[m].info.frequency_resolved]
            if banded:
                raise ValueError(
                    'statistics.test = "analytic" only supports methods without frequency '
                    f"resolution; {banded} are frequency resolved and their tests would have "
                    'no band. Use test = "surrogate" (one test per band) or test = "none".'
                )
        return self


def load_config(path: Path | None) -> PipelineConfig:
    """Load a configuration from a TOML file.

    Parameters
    ----------
    path : Path or None
        TOML file. ``None`` loads the packaged ``default_config.toml``.

    Returns
    -------
    PipelineConfig
        The validated configuration. Sub-tables of ``[estimation]`` that are not declared fields
        (``[estimation.gc]``) become ``estimation.params``.

    Notes
    -----
    The top-level ``[group]`` table is dropped before validation: it configures the group level
    (`dirconn.workflows.group_config.load_group_config`), so one file can serve both levels. It
    enters neither `config_hash` nor `analysis_hash`. Every other unknown key is an error.
    """
    if path is None:
        text = (
            resources.files("dirconn.workflows._data")
            .joinpath("default_config.toml")
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = tomllib.loads(text)
    data.pop("group", None)
    return PipelineConfig.model_validate(data)


def _parse_scalar(text: str) -> Any:
    low = text.strip().lower()
    if low == "null":
        return None
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def apply_overrides(cfg: PipelineConfig, overrides: Sequence[str]) -> PipelineConfig:
    """Return a copy of ``cfg`` with ``"dotted.path=value"`` overrides applied.

    Parameters
    ----------
    cfg : PipelineConfig
        Base configuration.
    overrides : sequence of str
        Each ``"section.field=value"``, split on the first ``=``. Fields holding a tuple or list
        take comma-separated values, ``null`` means ``None`` and booleans are ``true``/``false``.
        ``estimation.params.<method>.<key>=value`` creates the nested tables.

    Returns
    -------
    PipelineConfig
        The re-validated configuration.

    Raises
    ------
    ValueError
        For a malformed override or an unknown path. Invalid values raise pydantic's
        ``ValidationError`` (a ``ValueError`` subclass).
    """
    data = cfg.model_dump()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must have the form 'section.field=value'.")
        path, raw = item.split("=", 1)
        keys = path.strip().split(".")
        in_params = keys[:2] == ["estimation", "params"] and len(keys) >= 4
        node = data
        for i, key in enumerate(keys[:-1]):
            if not isinstance(node, dict):
                raise ValueError(f"unknown config path {path!r}.")
            if key not in node:
                if in_params and i >= 2:
                    node[key] = {}
                else:
                    raise ValueError(f"unknown config path {path!r}.")
            node = node[key]
        leaf = keys[-1]
        if not isinstance(node, dict) or (leaf not in node and not in_params):
            raise ValueError(f"unknown config path {path!r}.")
        if isinstance(node[leaf] if leaf in node else None, dict):
            raise ValueError(f"config path {path!r} is a section; set one of its fields.")
        current = node.get(leaf)
        if isinstance(current, (tuple, list)):
            node[leaf] = tuple(p.strip() for p in raw.split(",")) if raw.strip() else ()
        elif in_params:
            node[leaf] = _parse_scalar(raw)
        else:
            low = raw.strip().lower()
            node[leaf] = None if low == "null" else raw
    return PipelineConfig.model_validate(data)


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def config_hash(cfg: PipelineConfig) -> str:
    """Return a 16-hex-digit digest of the whole configuration.

    Parameters
    ----------
    cfg : PipelineConfig
        Configuration to hash.

    Returns
    -------
    str
        First 16 hex characters of the SHA-256 of the canonical JSON dump.
    """
    return _digest(cfg.model_dump(mode="json"))


def analysis_hash(cfg: PipelineConfig) -> str:
    """Return a digest of the sections that determine numerical results.

    Parameters
    ----------
    cfg : PipelineConfig
        Configuration to hash.

    Returns
    -------
    str
        Digest over ``prepare``, ``estimation``, ``statistics`` and ``controls``, plus
        ``input.exclude`` when it is not empty and ``design`` when it is set; the rest of
        ``input``, ``output`` and ``execution`` leave it unchanged. A configuration without
        either keeps the digest it had before these keys existed.
    """
    dump = cfg.model_dump(mode="json")
    hashed = {k: dump[k] for k in ("prepare", "estimation", "statistics", "controls")}
    if cfg.input.exclude:
        hashed["input_exclude"] = dump["input"]["exclude"]
    if cfg.design is not None:
        hashed["design"] = dump["design"]
    return _digest(hashed)


def _scalar(value: Any) -> str:
    if value is None:
        return json.dumps(_NULL)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_scalar(v) for v in value if v is not None) + "]"
    if isinstance(value, (int, float)):
        return repr(value)
    raise TypeError(f"cannot write {type(value).__name__} value {value!r} as TOML.")


#: A TOML bare key; matched with ``fullmatch`` (``$`` would let a final newline through).
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _key(name: str) -> str:
    return name if _BARE_KEY.fullmatch(name) else json.dumps(name)


def _is_table_array(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(isinstance(v, Mapping) for v in value)
    )


def _to_toml(mapping: Mapping[str, Any], _prefix: tuple[str, ...] = ()) -> str:
    """Serialise nested mappings as TOML.

    Scalars come first, then ``[[a.b]]`` arrays of tables (sequences of mappings, whose ``None``
    values are left out), then ``[a.b]`` sub-tables depth-first.
    """
    arrays = [(k, v) for k, v in mapping.items() if _is_table_array(v)]
    scalars = [
        (k, v) for k, v in mapping.items() if not isinstance(v, Mapping) and not _is_table_array(v)
    ]
    tables = [(k, v) for k, v in mapping.items() if isinstance(v, Mapping)]
    lines: list[str] = []
    if _prefix and (scalars or not (tables or arrays)):
        lines.append("[" + ".".join(_key(p) for p in _prefix) + "]")
    lines.extend(f"{_key(k)} = {_scalar(v)}" for k, v in scalars)
    out = "\n".join(lines) + "\n" if lines else ""
    for k, rows in arrays:
        header = "[[" + ".".join(_key(p) for p in (*_prefix, k)) + "]]"
        for row in rows:
            body = [f"{_key(rk)} = {_scalar(rv)}" for rk, rv in row.items() if rv is not None]
            out += ("\n" if out else "") + "\n".join([header, *body]) + "\n"
    for k, v in tables:
        sub = _to_toml(v, (*_prefix, k))
        if sub:
            out += ("\n" if out else "") + sub
    return out


def dump_config(cfg: PipelineConfig, path: Path) -> None:
    """Write ``cfg`` as TOML such that ``load_config`` reads it back equal.

    Parameters
    ----------
    cfg : PipelineConfig
        Configuration to write. ``None`` is written as the string ``"null"`` (read back as
        ``None`` by the nullable fields) and ``estimation.params`` is written as
        ``[estimation.<method>]`` sub-tables.
    path : Path
        Destination file.
    """
    data = cfg.model_dump()
    params = data["estimation"].pop("params")
    data["estimation"].update(params)
    Path(path).write_text(_to_toml(data), encoding="utf-8")
