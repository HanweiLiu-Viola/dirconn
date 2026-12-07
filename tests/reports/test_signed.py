"""Reports of signed results (0.2.1): diverging maps, no doubled net direction, |value| ranking."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dirconn.reports import figures
from dirconn.reports.assemble import build_participant_report
from dirconn.reports.build import _choose_pairs, _matrix_body, _net_body, _significant_body
from dirconn.reports.collect import MethodOutput, collect_subject

SIGNED_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["gc", "psi"]
order = 3

[controls]
time_reversal = true

[statistics]
test = "none"
"""

COLUMNS = ["source", "target", "band", "value", "p", "p_adj", "significant"]


@pytest.fixture(scope="module")
def signed_run(make_pipeline_run: Any) -> Any:
    return make_pipeline_run("signed", SIGNED_CONFIG, only_rest=True, max_units=1)


@pytest.fixture
def drawn_maps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Colour-map names of every ``imshow`` call, in order."""
    from matplotlib.axes import Axes

    names: list[str] = []
    original = Axes.imshow

    def spy(self: Axes, *args: Any, **kwargs: Any) -> Any:
        image = original(self, *args, **kwargs)
        names.append(image.get_cmap().name)
        return image

    monkeypatch.setattr(Axes, "imshow", spy)
    return names


@pytest.fixture
def drawn_bars(monkeypatch: pytest.MonkeyPatch) -> list[list[float]]:
    """Bar widths of every ``barh`` call, in order."""
    from matplotlib.axes import Axes

    widths: list[list[float]] = []
    original = Axes.barh

    def spy(self: Axes, y: Any, width: Any, *args: Any, **kwargs: Any) -> Any:
        widths.append([float(w) for w in width])
        return original(self, y, width, *args, **kwargs)

    monkeypatch.setattr(Axes, "barh", spy)
    return widths


def _unit(root: Path) -> Any:
    return collect_subject(root, "01").units[0]


def _band(edges: pd.DataFrame) -> str:
    return str(edges["band"].iloc[0])


def test_method_output_flags_default_to_false() -> None:
    out = MethodOutput(desc="gc", sidecar={}, nc=Path("x.nc"), edges=None)
    assert out.signed is False
    assert out.antisymmetric is False


def test_method_output_flags_read_the_sidecar(signed_run: Any) -> None:
    unit = _unit(signed_run.root)
    assert (unit.methods["psi"].signed, unit.methods["psi"].antisymmetric) == (True, True)
    assert (unit.methods["gc"].signed, unit.methods["gc"].antisymmetric) == (False, False)


def test_signed_result_matrix_uses_diverging_map(signed_run: Any, drawn_maps: list[str]) -> None:
    unit = _unit(signed_run.root)
    nodes = list(unit.methods["psi"].sidecar["NodeLabels"])
    for desc, expected in (("psi", "RdBu_r"), ("gc", "viridis")):
        out = unit.methods[desc]
        edges = out.edge_table()
        body = _matrix_body(out, edges, _band(edges), nodes, known=True)
        assert body.svg
        assert drawn_maps[-1] == expected


def test_net_direction_of_antisymmetric_values_is_not_doubled(
    drawn_bars: list[list[float]],
) -> None:
    edges = pd.DataFrame(
        [("A", "S", "beta", 0.4, None, None, None), ("S", "A", "beta", -0.4, None, None, None)],
        columns=COLUMNS,
    )
    kinds = {"A": "cortical", "S": "direct"}
    assert figures.net_direction_svg(edges, kinds, "beta", antisymmetric=True)
    assert drawn_bars[-1] == [0.4]
    assert figures.net_direction_svg(edges, kinds, "beta")
    assert drawn_bars[-1] == [0.8]


def test_net_body_of_psi_draws_the_value_itself(
    signed_run: Any, drawn_bars: list[list[float]]
) -> None:
    unit = _unit(signed_run.root)
    out = unit.methods["psi"]
    edges = out.edge_table()
    band = _band(edges)
    kinds = dict(zip(out.sidecar["NodeLabels"], out.sidecar["NodeKinds"], strict=True))
    assert len(set(kinds.values())) == 2
    body = _net_body(out, edges, band, kinds)
    assert body is not None and body.svg
    sub = edges[edges["band"] == band]
    table = {(s, t): v for s, t, v in zip(sub.source, sub.target, sub.value, strict=True)}
    expected = sorted(abs(v) for (s, t), v in table.items() if kinds[s] != kinds[t])
    assert sorted(abs(w) for w in drawn_bars[-1]) == pytest.approx(sorted(set(expected)))


def test_choose_pairs_ranks_by_magnitude() -> None:
    edges = pd.DataFrame(
        [
            ("a", "b", "x", -0.9, None, None, False),
            ("a", "c", "x", 0.5, None, None, False),
            ("b", "c", "x", 0.1, None, None, False),
        ],
        columns=COLUMNS,
    )
    assert _choose_pairs(edges, ["a", "b", "c"])[0] == ("a", "b")


def test_significant_rows_rank_by_magnitude() -> None:
    edges = pd.DataFrame(
        [
            ("a", "b", "x", -0.9, 0.01, 0.02, True),
            ("a", "c", "x", 0.5, 0.01, 0.02, True),
        ],
        columns=COLUMNS,
    )
    out = MethodOutput(desc="pcmci", sidecar={}, nc=Path("x.nc"), edges=None)
    body = _significant_body(out, edges)
    assert body is not None and body.table is not None
    assert [row["value"] for row in body.table] == [-0.9, 0.5]


def test_reports_only_on_020_derivatives_still_builds(
    signed_run: Any, tmp_path: Path, drawn_maps: list[str]
) -> None:
    out_dir = tmp_path / "out"
    shutil.copytree(signed_run.root.parent, out_dir)
    root = out_dir / "dirconn"
    for sidecar in root.rglob("*_conn.json"):
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        meta.pop("Signed", None)
        meta.pop("Antisymmetric", None)
        sidecar.write_text(json.dumps(meta), encoding="utf-8")
    html = build_participant_report(root, "01")
    assert html.is_file()
    out = _unit(root).methods["psi"]
    edges = out.edge_table()
    _matrix_body(out, edges, _band(edges), list(out.sidecar["NodeLabels"]), known=True)
    assert drawn_maps[-1] == "viridis"
    assert np.isfinite(edges["value"]).any()


def test_net_body_of_an_antisymmetric_measure_does_not_call_it_a_net_flow(signed_run: Any) -> None:
    # imcoh and psi are antisymmetric, but imcoh is not a flow; the caption names the property
    unit = _unit(signed_run.root)
    out = unit.methods["psi"]
    edges = out.edge_table()
    kinds = dict(zip(out.sidecar["NodeLabels"], out.sidecar["NodeKinds"], strict=True))
    body = _net_body(out, edges, _band(edges), kinds)
    assert body is not None
    assert "net flow" not in body.caption
    assert "antisymmetric" in body.caption
