"""Tests of the ``[group]`` configuration (dirconn.workflows.group_config)."""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest

from dirconn.workflows.group_config import (
    GroupConfig,
    GroupConfigError,
    group_config_hash,
    load_group_config,
    parse_test,
)

CONDITIONS = ("MedOff", "MedOn")

_IPSI_BLOCKS = [
    ("directionTrgc", '["ssgctr"]', '["zero:MedOff", "zero:MedOn"]'),
    ("directionNet", '["net(ssgc)"]', '["zero:MedOff", "zero:MedOn"]'),
    ("medication", '["ssgctr", "ssgc", "ssgc:reverse"]', '["MedOn-MedOff"]'),
]


def _family_block(name: str, measures: str, tests: str, hemispheres: str, exploratory: str) -> str:
    return f"""
[[group.family]]
name = "{name}"
measures = {measures}
band = "beta"
sources = ["M1", "SMA", "PFC"]
targets = ["STN"]
hemispheres = "{hemispheres}"
tests = {tests}
correction = "fdr_bh"
exploratory = {exploratory}
"""


# The reproduction configuration of plan part two, A2, with the three contralateral blocks
# written out.
REPRODUCTION_TOML = (
    """\
[group]
conditions = ["MedOff", "MedOn"]
exclude_nodes = "exclusions.tsv"
condition_order_randomised = false
"""
    + "".join(_family_block(n, m, t, "ipsilateral", "false") for n, m, t in _IPSI_BLOCKS)
    + "".join(
        _family_block(n + "Contra", m, t, "contralateral", "true") for n, m, t in _IPSI_BLOCKS
    )
    + """
[[group.matrix]]
name = "trgcMatrix"
measure = "ssgctr"
band = "beta"
nodes = ["M1-L", "SMA-L", "PFC-L", "M1-R", "SMA-R", "PFC-R", "STN-L", "STN-R"]
tests = ["zero:MedOff", "zero:MedOn", "MedOn-MedOff"]
correction = "fdr_bh"
exploratory = true
"""
)

FAMILY = {
    "name": "directionTrgc",
    "measures": ["ssgctr"],
    "band": "beta",
    "sources": ["M1"],
    "targets": ["STN"],
    "hemispheres": "ipsilateral",
    "tests": ["zero:MedOff"],
    "correction": "fdr_bh",
    "exploratory": False,
}

MATRIX = {
    "name": "trgcMatrix",
    "measure": "ssgctr",
    "band": "beta",
    "nodes": "all",
    "tests": ["MedOn-MedOff"],
    "correction": "holm",
    "exploratory": True,
}


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_reproduction_config_loads(tmp_path: Path):
    cfg, ignored = load_group_config(_write(tmp_path, REPRODUCTION_TOML))
    assert ignored == []
    assert len(cfg.family) == 6
    assert len(cfg.matrix) == 1
    assert cfg.conditions == CONDITIONS
    assert cfg.family[2].measures == ("ssgctr", "ssgc", "ssgc:reverse")
    assert [f.name for f in cfg.family[3:]] == [
        "directionTrgcContra",
        "directionNetContra",
        "medicationContra",
    ]
    assert all(f.hemispheres == "contralateral" and f.exploratory for f in cfg.family[3:])
    assert cfg.matrix[0].nodes[-1] == "STN-R"
    assert cfg.alpha == 0.05
    assert len(group_config_hash(cfg)) == 16


@pytest.mark.parametrize("field", ["band", "hemispheres", "exploratory", "correction"])
def test_every_family_field_is_required(field: str):
    family = {k: v for k, v in FAMILY.items() if k != field}
    with pytest.raises(pydantic.ValidationError, match=field):
        GroupConfig.model_validate({"conditions": CONDITIONS, "family": [family]})


def _bad_configs() -> list[tuple[str, dict[str, object]]]:
    def group(**update: object) -> dict[str, object]:
        return {"conditions": list(CONDITIONS), "family": [FAMILY], **update}

    return [
        ("BIDS label", group(family=[{**FAMILY, "name": "direction_trgc"}])),
        ("unique", group(matrix=[{**MATRIX, "name": FAMILY["name"]}])),
        ("MedX", group(family=[{**FAMILY, "tests": ["zero:MedX"]}])),
        ("differ", group(family=[{**FAMILY, "tests": ["MedOn-MedOn"]}])),
        ("alpha", group(alpha=1.0)),
        ("at least one", {"conditions": list(CONDITIONS)}),
        ("ssgcNet", group(family=[{**FAMILY, "measures": ["ssgcNet", "net(ssgc)"]}])),
    ]


@pytest.mark.parametrize(("message", "data"), _bad_configs(), ids=lambda v: str(v)[:20])
def test_names_and_tests_are_checked(message: str, data: dict[str, object]):
    with pytest.raises(pydantic.ValidationError, match=message):
        GroupConfig.model_validate(data)


def test_a_measure_and_a_name_may_repeat_where_it_is_not_ambiguous():
    # the same measure text in two blocks has one label; that is not a conflict
    GroupConfig.model_validate(
        {
            "conditions": CONDITIONS,
            "family": [FAMILY, {**FAMILY, "name": "other", "measures": ["ssgctr", "ssgc"]}],
            "matrix": [MATRIX],
        }
    )


def test_test_labels():
    zero = parse_test("zero:MedOff", CONDITIONS)
    assert zero.label == "zeroMedOff"
    assert (zero.kind, zero.a, zero.b, zero.text) == ("zero", "MedOff", None, "zero:MedOff")
    diff = parse_test("MedOn-MedOff", CONDITIONS)
    assert diff.label == "MedOnMinusMedOff"
    assert (diff.kind, diff.a, diff.b) == ("diff", "MedOn", "MedOff")
    for bad in ("zero:MedX", "MedOn-MedOn", "MedOn", "zero:", "MedOn-MedOff-MedOn", "one:MedOn"):
        with pytest.raises(ValueError):
            parse_test(bad, CONDITIONS)


def test_load_group_config_ignores_other_sections(tmp_path: Path):
    text = """\
[estimation]
methods = ["ssgc"]

[design]
conditions = ["MedOff", "MedOn"]

[group]
conditions = ["MedOff", "MedOn"]
exclude_nodes = "ex.tsv"

[[group.matrix]]
name = "trgcMatrix"
measure = "ssgctr"
band = "beta"
nodes = "all"
tests = ["MedOn-MedOff"]
correction = "fdr_bh"
exploratory = true
"""
    cfg, ignored = load_group_config(_write(tmp_path, text))
    assert ignored == ["design", "estimation"]
    assert cfg.exclude_nodes is not None
    assert cfg.exclude_nodes.is_absolute()
    assert cfg.exclude_nodes == (tmp_path / "ex.tsv").resolve()
    assert cfg.matrix[0].nodes == "all"


def test_missing_group_section(tmp_path: Path):
    with pytest.raises(GroupConfigError, match=r"\[group\]"):
        load_group_config(_write(tmp_path, '[estimation]\nmethods = ["gc"]\n'))
