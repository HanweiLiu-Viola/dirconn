"""The ``[group]`` configuration: which group-level tests to run on the participant results.

The ``[group]`` section lives in the same TOML file as the participant configuration. The
participant level drops it (`dirconn.workflows.config.load_config`), so it changes neither the
config hash nor the analysis hash; the group level reads only ``[group]`` and lists the other
top-level sections it ignores (`load_group_config`).

The section holds the two conditions of the paired design, optional node exclusions, the alpha of
the report, and the hypotheses: ``[[group.family]]`` blocks (region-to-region hypotheses, one
hemisphere side each, corrected within (family, side, measure, test)) and ``[[group.matrix]]``
blocks (node-by-node panels, one correction family per (matrix, test)). Every field of a block
is required.

A test is ``zero:<c>`` (condition ``c`` against zero) or ``<a>-<b>`` (the paired difference
``a - b``). Family and matrix names, measure labels (`dirconn.workflows.measures.Measure.label`)
and test labels (`TestSpec.label`) contain only letters and digits, so they can be BIDS ``desc``
values in the output file names.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import Field, ValidationInfo, field_serializer, field_validator, model_validator

from dirconn.workflows.config import _BIDS_LABEL, _digest, _null_sentinel, _Section
from dirconn.workflows.measures import parse_measure

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

__all__ = [
    "FamilyConfig",
    "GroupConfig",
    "GroupConfigError",
    "MatrixConfig",
    "TestSpec",
    "exclude_nodes_path",
    "group_config_hash",
    "load_group_config",
    "parse_test",
]

_ZERO = re.compile(r"zero:([A-Za-z0-9]+)")
_DIFF = re.compile(r"([A-Za-z0-9]+)-([A-Za-z0-9]+)")

Correction = Literal["fdr_bh", "holm", "bonferroni", "none"]
#: A string that must not be empty.
_Text = Annotated[str, Field(min_length=1)]


def _no_repeats(value: Any, info: ValidationInfo) -> Any:
    """Refuse a tuple with repeated entries; the message names the block and the entries."""
    if isinstance(value, tuple):
        seen: set[str] = set()
        repeated: list[str] = []
        for entry in value:
            if entry in seen and entry not in repeated:
                repeated.append(entry)
            seen.add(entry)
        if repeated:
            name = info.data.get("name", "?")
            raise ValueError(f"{name}: {info.field_name} has repeated entries {repeated}.")
    return value


class GroupConfigError(ValueError):
    """A configuration file cannot be read as a group-level configuration."""


class TestSpec(NamedTuple):
    """One parsed group-level test.

    Parameters
    ----------
    kind : {"zero", "diff"}
        ``"zero"`` tests the values of condition ``a`` against zero; ``"diff"`` tests the paired
        differences ``a - b``.
    a : str
        The tested condition (``"zero"``) or the minuend (``"diff"``).
    b : str or None
        The subtrahend (``"diff"``); ``None`` for ``"zero"``.
    text : str
        The test as written in the configuration, for example ``"MedOn-MedOff"``.
    """

    kind: Literal["zero", "diff"]
    a: str
    b: str | None
    text: str

    @property
    def label(self) -> str:
        """File label of the test: ``"zero" + a`` or ``a + "Minus" + b``."""
        if self.kind == "zero":
            return "zero" + self.a
        return f"{self.a}Minus{self.b}"


# Not a pytest test class, although its name starts with "Test": test modules may import it.
TestSpec.__test__ = False  # type: ignore[attr-defined]


def parse_test(text: str, conditions: tuple[str, str]) -> TestSpec:
    """Parse a test written as ``zero:<c>`` or ``<a>-<b>``.

    Parameters
    ----------
    text : str
        The test text.
    conditions : tuple of (str, str)
        The two conditions of the design; ``c``, ``a`` and ``b`` must be among them.

    Returns
    -------
    TestSpec
        The parsed test.

    Raises
    ------
    ValueError
        If the text has neither form, names a condition that is not in ``conditions``, or
        names the same condition twice.
    """
    zero = _ZERO.fullmatch(text)
    diff = _DIFF.fullmatch(text)
    if zero is not None:
        spec = TestSpec("zero", zero.group(1), None, text)
    elif diff is not None:
        spec = TestSpec("diff", diff.group(1), diff.group(2), text)
    else:
        raise ValueError(
            f"test {text!r} must be 'zero:<condition>' or '<condition>-<condition>', "
            f"with conditions from {list(conditions)}."
        )
    named = [c for c in (spec.a, spec.b) if c is not None]
    unknown = [c for c in named if c not in conditions]
    if unknown:
        raise ValueError(
            f"test {text!r} names {unknown}, which are not among the conditions {list(conditions)}."
        )
    if spec.kind == "diff" and spec.a == spec.b:
        raise ValueError(f"the two conditions of test {text!r} must differ.")
    return spec


class FamilyConfig(_Section):
    """One ``[[group.family]]`` block: region-to-region hypotheses on one hemisphere side.

    Every field is required. The hypotheses are the pairs (source region, target region); the
    side is set by ``hemispheres``. Each (family, side, measure, test) is one correction family.

    Parameters
    ----------
    name : str
        Name of the family, a BIDS label (letters and digits); unique among families and
        matrices.
    measures : tuple of str
        Measures (see `dirconn.workflows.measures.parse_measure`); at least one, no repeats.
    band : str
        Frequency band of the participant results.
    sources, targets : tuple of str
        Source and target regions; at least one each, no repeats.
    hemispheres : {"ipsilateral", "contralateral", "none"}
        Node pairs that enter a region pair: same hemisphere, opposite hemispheres, or nodes
        without a hemisphere.
    tests : tuple of str
        Tests (see `parse_test`); at least one, no repeats.
    correction : {"fdr_bh", "holm", "bonferroni", "none"}
        Multiple-comparison correction within each correction family.
    exploratory : bool
        Whether the family is exploratory (reported as such).

    Notes
    -----
    No string may be empty. A repeated source or target would count a hypothesis twice in its
    correction family; a repeated measure or test would make two families with one identifier.
    """

    name: _Text
    measures: tuple[_Text, ...] = Field(min_length=1)
    band: _Text
    sources: tuple[_Text, ...] = Field(min_length=1)
    targets: tuple[_Text, ...] = Field(min_length=1)
    hemispheres: Literal["ipsilateral", "contralateral", "none"]
    tests: tuple[_Text, ...] = Field(min_length=1)
    correction: Correction
    exploratory: bool

    _check_repeats = field_validator("measures", "sources", "targets", "tests")(_no_repeats)


class MatrixConfig(_Section):
    """One ``[[group.matrix]]`` block: a node-by-node panel of one measure.

    Every field is required. Only the pairs ``i < j`` are tested; each (matrix, test) is one
    correction family.

    Parameters
    ----------
    name : str
        Name of the matrix, a BIDS label (letters and digits); unique among families and
        matrices.
    measure : str
        The measure (see `dirconn.workflows.measures.parse_measure`).
    band : str
        Frequency band of the participant results.
    nodes : tuple of str or "all"
        Node labels in panel order, at least two, no repeats; ``"all"`` takes the nodes of the
        results.
    tests : tuple of str
        Tests (see `parse_test`); at least one, no repeats.
    correction : {"fdr_bh", "holm", "bonferroni", "none"}
        Multiple-comparison correction within each correction family.
    exploratory : bool
        Whether the matrix is exploratory (reported as such).

    Notes
    -----
    No string may be empty.
    """

    name: _Text
    measure: _Text
    band: _Text
    nodes: tuple[_Text, ...] | Literal["all"]
    tests: tuple[_Text, ...] = Field(min_length=1)
    correction: Correction
    exploratory: bool

    _check_repeats = field_validator("tests", "nodes")(_no_repeats)

    @field_validator("nodes")
    @classmethod
    def _at_least_two_nodes(
        cls, value: tuple[str, ...] | Literal["all"]
    ) -> tuple[str, ...] | Literal["all"]:
        if value != "all" and len(value) < 2:
            raise ValueError(f"a matrix needs at least two nodes, got {list(value)}.")
        return value


class GroupConfig(_Section):
    """The ``[group]`` section.

    Parameters
    ----------
    conditions : tuple of (str, str)
        The two conditions of the paired design, distinct BIDS labels (letters and digits).
    exclude_nodes : Path or None
        Table of nodes to leave out, or ``None``. The path is kept as written in the file: a
        relative path is relative to the directory of the configuration file, and
        `exclude_nodes_path` resolves it. It enters `group_config_hash` as written (with ``/``
        separators), so the hash does not depend on where the file is.
    condition_order_randomised : bool
        Whether the order of the two conditions was randomised across subjects (reported).
    alpha : float
        Threshold of the adjusted p-values for the stars and counts of the report; it changes no
        value of the output tables. ``0 < alpha < 1``.
    family : tuple of FamilyConfig
        The ``[[group.family]]`` blocks.
    matrix : tuple of MatrixConfig
        The ``[[group.matrix]]`` blocks.

    Notes
    -----
    The configuration needs at least one family or matrix. Every test must parse with
    `parse_test` and the conditions, every measure with
    `dirconn.workflows.measures.parse_measure`, and two different measure texts must not have the
    same file label (``"ssgcNet"`` and ``"net(ssgc)"`` do).
    """

    conditions: tuple[str, str]
    exclude_nodes: Path | None = None
    condition_order_randomised: bool = False
    alpha: float = Field(default=0.05, gt=0, lt=1, allow_inf_nan=False)
    family: tuple[FamilyConfig, ...] = ()
    matrix: tuple[MatrixConfig, ...] = ()

    @field_validator("conditions")
    @classmethod
    def _conditions_are_labels(cls, value: tuple[str, str]) -> tuple[str, str]:
        bad = [c for c in value if not _BIDS_LABEL.fullmatch(c)]
        if bad:
            raise ValueError(f"conditions must be BIDS labels (letters and digits), got {bad}.")
        if value[0] == value[1]:
            raise ValueError(f"the two conditions must differ, got {list(value)}.")
        return value

    @field_validator("exclude_nodes", mode="before")
    @classmethod
    def _null_path(cls, value: Any) -> Any:
        return _null_sentinel(value)

    @field_serializer("exclude_nodes", when_used="json")
    def _posix_path(self, value: Path | None) -> str | None:
        return None if value is None else value.as_posix()

    @model_validator(mode="after")
    def _check(self) -> GroupConfig:
        if not self.family and not self.matrix:
            raise ValueError("[group] needs at least one [[group.family]] or [[group.matrix]].")
        blocks: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
            (f.name, f.measures, f.tests) for f in self.family
        ] + [(m.name, (m.measure,), m.tests) for m in self.matrix]
        names = [name for name, _, _ in blocks]
        bad = [name for name in names if not _BIDS_LABEL.fullmatch(name)]
        if bad:
            raise ValueError(
                f"family and matrix names must be BIDS labels (letters and digits), got {bad}."
            )
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"family and matrix names must be unique; repeated: {repeated}.")
        texts_by_label: dict[str, set[str]] = {}
        for name, measures, tests in blocks:
            for test in tests:
                try:
                    parse_test(test, self.conditions)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from None
            for text in measures:
                try:
                    measure = parse_measure(text)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from None
                texts_by_label.setdefault(measure.label, set()).add(text)
        clashes = {label: sorted(t) for label, t in texts_by_label.items() if len(t) > 1}
        if clashes:
            raise ValueError(
                "different measures with the same file label (rename one): "
                + "; ".join(f"{label}: {texts}" for label, texts in sorted(clashes.items()))
                + "."
            )
        return self


def load_group_config(path: Path) -> tuple[GroupConfig, list[str]]:
    """Load the ``[group]`` section of a configuration file.

    Parameters
    ----------
    path : Path
        TOML configuration file. It may hold the participant sections as well.

    Returns
    -------
    GroupConfig
        The validated section. ``exclude_nodes`` stays as written; see `exclude_nodes_path`.
    list of str
        The other top-level sections and keys of the file, sorted; the group level ignores them.

    Raises
    ------
    GroupConfigError
        If the file has no ``[group]`` table, or a top-level ``group`` key that is not a table.
    ValueError
        For a TOML syntax error, or pydantic's ``ValidationError`` (a ``ValueError`` subclass)
        for an invalid section.
    OSError
        If the file cannot be read.
    """
    path = Path(path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if "group" not in data:
        raise GroupConfigError(
            f"{path} has no [group] table; the group level reads its tests from [group]."
        )
    section = data["group"]
    if not isinstance(section, dict):
        raise GroupConfigError(
            f"{path}: 'group' must be a table ([group]), got {type(section).__name__}."
        )
    cfg = GroupConfig.model_validate(section)
    return cfg, sorted(key for key in data if key != "group")


def exclude_nodes_path(cfg: GroupConfig, config_path: Path) -> Path | None:
    """Return the path of the ``exclude_nodes`` table, resolved for reading.

    Parameters
    ----------
    cfg : GroupConfig
        The group configuration.
    config_path : Path
        The configuration file ``cfg`` was loaded from.

    Returns
    -------
    Path or None
        ``None`` when ``exclude_nodes`` is not set; an absolute path as written; a relative
        path resolved against the directory of ``config_path``.
    """
    if cfg.exclude_nodes is None:
        return None
    if cfg.exclude_nodes.is_absolute():
        return cfg.exclude_nodes
    return (Path(config_path).parent / cfg.exclude_nodes).resolve()


def group_config_hash(cfg: GroupConfig) -> str:
    """Return a 16-hex-digit digest of a group configuration.

    Parameters
    ----------
    cfg : GroupConfig
        Configuration to hash.

    Returns
    -------
    str
        First 16 hex characters of the SHA-256 of the canonical JSON dump, computed as
        `dirconn.workflows.config.config_hash` does.
    """
    return _digest(cfg.model_dump(mode="json"))
