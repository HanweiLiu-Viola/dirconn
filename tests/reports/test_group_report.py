"""The offline group report ``group.html`` (`dirconn.reports.group.build_group_report`).

The page is built from the files `dirconn.workflows.group.run_group` writes, so every test runs
the group level once on the small paired fixture of ``tests/workflows/_group_fixture``. The
report reads those files; it never computes a statistic (plan task 8, ADR 0004).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dirconn.reports import figures
from dirconn.reports.group import build_group_report
from dirconn.workflows.group import run_group
from dirconn.workflows.group_config import load_group_config
from dirconn.workflows.log import close_logging
from tests.reports._offline import assert_offline
from tests.workflows._group_fixture import CONDITIONS, NODES, SubjectSpec, make_group_output
from tests.workflows._group_fixture import result_files as fixture_result_files

N_SUBJECTS = 6

#: Two families (one exploratory) and one matrix on the four nodes of the fixture.
BLOCKS = """
[[group.family]]
name = "direction"
measures = ["ssgctr"]
band = "beta"
sources = ["M1"]
targets = ["STN"]
hemispheres = "ipsilateral"
tests = ["zero:MedOff", "MedOn-MedOff"]
correction = "fdr_bh"
exploratory = false

[[group.family]]
name = "reverse"
measures = ["ssgctr"]
band = "beta"
sources = ["STN"]
targets = ["M1"]
hemispheres = "ipsilateral"
tests = ["zero:MedOn"]
correction = "holm"
exploratory = true

[[group.matrix]]
name = "trgcMatrix"
measure = "ssgctr"
band = "beta"
nodes = "all"
tests = ["zero:MedOff", "MedOn-MedOff"]
correction = "fdr_bh"
exploratory = true
"""

SKIPPED = "design_skipped: too little valid data"

SECTION_TITLES = (
    "Summary",
    "Completeness",
    "Family results",
    "Paired values",
    "Matrices",
    "Methods",
    "Limitations",
)

ORDER_SENTENCE = "The order of the two conditions was not randomised."


@pytest.fixture(autouse=True)
def _close_logging():
    yield
    close_logging()


def _values(seed: int) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Random band values of one subject: ``ssgc`` positive, ``ssgctr`` antisymmetric.

    Every subject gets the same antisymmetric offset, so every node pair ``i < j`` has the same
    sign in every subject: the signed-rank test of ``zero:MedOff`` then gives its smallest
    two-sided p value (0.0625 with five subjects), which is below 0.5 but not below 0.05.
    """
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    n = len(NODES)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    offset = 3.0 * np.sign(j - i)
    for condition in CONDITIONS:
        plain = rng.uniform(0.1, 1.0, (n, n))
        np.fill_diagonal(plain, 0.0)
        contrast = rng.normal(0.0, 1.0, (n, n))
        contrast = contrast - contrast.T + offset
        out[(condition, "ssgc")] = {"beta": plain}
        out[(condition, "ssgctr")] = {"beta": contrast}
    return out


def _config(path: Path, *, alpha: float = 0.05, randomised: bool = False) -> Path:
    """Write a configuration file with a participant section and a ``[group]`` section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        '[estimation]\nmethods = ["gc"]\n\n[group]\n'
        'conditions = ["MedOff", "MedOn"]\n'
        f"alpha = {alpha}\n"
        f"condition_order_randomised = {str(randomised).lower()}\n" + BLOCKS
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _make_stale(root: Path, participant: str, condition: str, desc: str) -> None:
    """Make one result stale: its ``Design.Sha256`` no longer matches the design record."""
    sidecar = fixture_result_files(root, participant, condition, desc).json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")


def _run(
    tmp_path: Path, *, alpha: float = 0.05, randomised: bool = False, n: int = N_SUBJECTS
) -> Path:
    """Write the fixture, run the group level and return the derivatives root.

    sub-07 is skipped, sub-02 has no ``MedOn`` result and sub-03's ``MedOff`` result is stale.
    """
    out = tmp_path / "out"
    subjects: dict[str, SubjectSpec] = {
        f"{k:02d}": SubjectSpec(values=_values(k)) for k in range(1, n + 1)
    }
    subjects["07"] = SubjectSpec(skipped="too little valid data")
    root = make_group_output(out, subjects=subjects)
    files = fixture_result_files(root, "02", "MedOn", "ssgctr")
    for path in (files.nc, files.json, files.edges):
        assert path is not None
        path.unlink()
    _make_stale(root, "03", "MedOff", "ssgctr")
    config = _config(tmp_path / "group.toml", alpha=alpha, randomised=randomised)
    gcfg, ignored = load_group_config(config)
    run_group(
        gcfg,
        out_dir=out,
        config_path=config,
        ignored_sections=ignored,
        argv=["dirconn-bids", "bids", str(out), "group", "--config", str(config)],
    )
    return root


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """The default report: ``(path, text)``; built once for the read-only tests."""
    root = _run(tmp_path_factory.mktemp("group_report"))
    path = build_group_report(root)
    return path, path.read_text(encoding="utf-8")


def _count_svg(text: str) -> int:
    return len(re.findall(r"<svg\b", text))


def _stars(text: str) -> int:
    return sum(1 for match in re.finditer(r">\*<", text))


def test_report_is_offline(report: tuple[Path, str]) -> None:
    _, text = report
    assert_offline(text)


def test_report_is_written_next_to_the_group_directory(report: tuple[Path, str]) -> None:
    path, text = report
    assert path.name == "group.html"
    assert (path.parent / "group").is_dir()
    assert text.startswith("<!DOCTYPE html>")
    assert not list(path.parent.glob(".group.html.*"))


def test_report_sections(report: tuple[Path, str]) -> None:
    _, text = report
    for title in SECTION_TITLES:
        assert f">{title}</h2>" in text, title
    # The cells of the completeness matrix, not only its legend, carry the reasons.
    cells = text.split(">Completeness</h2>", 1)[1].split("</section>", 1)[0]
    assert "<td>stale_result</td>" in cells
    assert "<td>missing_result</td>" in cells
    assert "<td>design_skipped</td>" in cells
    # 14 cells: seven subjects, two conditions; four of them are not ok.
    assert cells.count("<td>ok</td>") == 10


def test_summary_counts_the_subjects_of_each_condition(report: tuple[Path, str]) -> None:
    _, text = report
    summary = text.split(">Summary</h2>", 1)[1].split("</section>", 1)[0]
    # MedOff: six results (sub-03 is stale); MedOn: five (sub-02 has none).
    assert "<td>MedOff</td><td>5</td>" in summary.replace("\n", "")
    assert "<td>MedOn</td><td>5</td>" in summary.replace("\n", "")
    assert "sub-07" in summary
    assert SKIPPED in summary


def test_family_tables_mark_the_exploratory_family(report: tuple[Path, str]) -> None:
    _, text = report
    section = text.split(">Family results</h2>", 1)[1].split("</section>", 1)[0]
    assert "direction" in section
    assert "reverse" in section
    assert "exploratory" in section.lower()
    # The hypothesis and the correction of both families are shown.
    assert "M1-&gt;STN" in section
    assert "holm" in section


def test_one_figure_per_hypothesis_and_per_panel(report: tuple[Path, str]) -> None:
    _, text = report
    # Two families with one hypothesis each, one matrix with two tests.
    assert _count_svg(text) == 4


def test_methods_cite_the_test_and_the_correction(report: tuple[Path, str]) -> None:
    _, text = report
    section = text.split(">Methods</h2>", 1)[1].split("</section>", 1)[0]
    assert "Wilcoxon" in section
    assert "rank-biserial" in section
    assert "https://doi.org/10.2307/3001968" in section
    assert "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x" in section
    assert "https://doi.org/10.2466/11.it.3.1" in section
    assert "[1]" in section


def test_limitations_list_the_four_known_limits(report: tuple[Path, str]) -> None:
    _, text = report
    section = text.split(">Limitations</h2>", 1)[1].split("</section>", 1)[0]
    assert section.count("<li>") == 5  # four known limits plus the order sentence
    assert "five subjects" in section
    assert "time-reversed" in section


@pytest.mark.parametrize("randomised", [False, True])
def test_order_sentence(tmp_path: Path, randomised: bool) -> None:
    root = _run(tmp_path, randomised=randomised)
    text = build_group_report(root).read_text(encoding="utf-8")
    assert (ORDER_SENTENCE in text) is not randomised


def test_summary_says_when_no_test_has_a_p_value(tmp_path: Path) -> None:
    """Ruling 19 M5: with fewer than five subjects the page says that no test has a p value."""
    root = _run(tmp_path, n=3)
    text = build_group_report(root).read_text(encoding="utf-8")
    assert "No hypothesis has a p value" in text
    assert _stars(text) == 0


def test_report_does_not_compute_statistics(tmp_path: Path, monkeypatch: Any) -> None:
    root = _run(tmp_path)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the report must not compute a statistic")

    from dirconn.stats import signed_rank
    from dirconn.workflows import group_stats

    for module in (signed_rank, group_stats):
        monkeypatch.setattr(module, "signed_rank_test", boom)
        monkeypatch.setattr(module, "adjust", boom)
    assert build_group_report(root).is_file()


def test_stars_follow_alpha(tmp_path: Path) -> None:
    small = build_group_report(_run(tmp_path / "a", alpha=0.05)).read_text(encoding="utf-8")
    large = build_group_report(_run(tmp_path / "b", alpha=0.5)).read_text(encoding="utf-8")
    assert _stars(large) >= _stars(small)
    assert _stars(large) > 0


def _without_the_footer(text: str) -> str:
    """The page without its generation time, which changes between two builds."""
    return text.split("<footer>", 1)[0]


def test_the_report_is_replaced_in_place(tmp_path: Path) -> None:
    root = _run(tmp_path)
    first = build_group_report(root)
    before = first.read_text(encoding="utf-8")
    second = build_group_report(root)
    assert second == first
    assert _without_the_footer(second.read_text(encoding="utf-8")) == _without_the_footer(before)
    assert not list(root.glob(".group.html.*"))
    assert [p.name for p in root.glob("group.*")] == ["group.html"]


def test_the_file_names_match_the_workflow() -> None:
    """The report repeats the names of ``workflows.group`` instead of importing them."""
    from dirconn.reports import group as report
    from dirconn.workflows import group as workflow

    assert (report.GROUP_DIR, report.PROVENANCE_FILE, report.CONFIG_COPY) == (
        workflow.GROUP_DIR,
        workflow.PROVENANCE_FILE,
        workflow.CONFIG_COPY,
    )


# --------------------------------------------------------------------------------------------
# the two new figures


def _paired_values() -> Any:
    import pandas as pd

    rows = [
        ("sub-01", "MedOff", "M1>STN", 1.0, None),
        ("sub-01", "MedOn", "M1>STN", 2.0, None),
        ("sub-02", "MedOff", "M1>STN", 3.0, None),
        ("sub-02", "MedOn", "M1>STN", 1.5, None),
        # A subject without a value in one condition is not drawn.
        ("sub-03", "MedOff", "M1>STN", float("nan"), "no_edge"),
        ("sub-03", "MedOn", "M1>STN", 2.5, None),
        ("sub-04", "MedOff", "STN>M1", 1.0, None),
        ("sub-04", "MedOn", "STN>M1", 1.0, None),
    ]
    return pd.DataFrame(rows, columns=["participant_id", "condition", "hypothesis", "value", "r"])


def test_paired_svg_draws_one_line_per_subject() -> None:
    svg = figures.paired_svg(_paired_values(), "M1>STN", CONDITIONS)
    assert svg.startswith("<svg")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    # Two complete subjects: two two-point lines.
    paths = [
        e for e in root.iter() if e.tag.endswith("path") and len(e.get("d", "").split("L")) == 2
    ]
    assert len(paths) >= 2
    # The title names the hypothesis and the number of subjects drawn (sub-03 is left out).
    assert "M1&gt;STN (2 subjects)" in svg


def test_paired_svg_without_a_complete_subject_is_empty() -> None:
    assert figures.paired_svg(_paired_values(), "nothing", CONDITIONS) == ""


def _panel() -> Any:
    import pandas as pd

    rows = [
        (0, 0, "A", "A", float("nan"), float("nan")),
        (0, 1, "A", "B", 0.5, 0.01),
        (1, 0, "B", "A", -0.5, 0.01),
        (1, 1, "B", "B", float("nan"), float("nan")),
    ]
    return pd.DataFrame(rows, columns=["i", "j", "source", "target", "median", "p_adj"])


def test_median_matrix_svg_stars_the_significant_cells() -> None:
    svg = figures.median_matrix_svg(_panel(), ["A", "B"], 0.05, "trgcMatrix, MedOff")
    assert svg.startswith("<svg")
    stars = [e for e in ET.fromstring(svg).iter() if e.tag.endswith("text") and e.text == "*"]
    # Ruling 16: the mirrored cell carries the star as well.
    assert len(stars) == 2
    assert figures.median_matrix_svg(_panel(), ["A", "B"], 0.001, "t").count(">*<") == 0
