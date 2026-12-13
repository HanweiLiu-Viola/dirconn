"""The offline group report ``group.html`` (`dirconn.reports.group.build_group_report`).

The page is built from the files `dirconn.workflows.group.run_group` writes, so every test runs
the group level once on the small paired fixture of ``tests/workflows/_group_fixture``. The
report reads those files; it never computes a statistic (plan task 8, ADR 0004).
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dirconn.reports import figures
from dirconn.reports.group import (
    _REASON_CODES,
    GroupReportError,
    build_group_report,
)
from dirconn.workflows.group import run_group
from dirconn.workflows.group_config import group_config_hash, load_group_config
from dirconn.workflows.group_stats import REASON_WORDS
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


def _config(
    path: Path, *, alpha: float = 0.05, randomised: bool = False, exclusions: str | None = None
) -> Path:
    """Write a configuration file with a participant section and a ``[group]`` section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        '[estimation]\nmethods = ["gc"]\n\n[group]\n'
        'conditions = ["MedOff", "MedOn"]\n'
        f"alpha = {alpha}\n"
        f"condition_order_randomised = {str(randomised).lower()}\n"
    )
    if exclusions is not None:
        (path.parent / "exclusions.tsv").write_text(exclusions, encoding="utf-8", newline="\n")
        text += 'exclude_nodes = "exclusions.tsv"\n'
    path.write_text(text + BLOCKS, encoding="utf-8", newline="\n")
    return path


def _make_stale(root: Path, participant: str, condition: str, desc: str) -> None:
    """Make one result stale: its ``Design.Sha256`` no longer matches the design record."""
    sidecar = fixture_result_files(root, participant, condition, desc).json
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["Design"]["Sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta), encoding="utf-8")


def _run_group(out: Path, config: Path) -> None:
    """Run the group level once on the output directory ``out``."""
    gcfg, ignored = load_group_config(config)
    run_group(
        gcfg,
        out_dir=out,
        config_path=config,
        ignored_sections=ignored,
        argv=["dirconn-bids", "bids", str(out), "group", "--config", str(config)],
    )


def _matching_runs(root: Path) -> list[Path]:
    """Run directories whose ``provenance.json`` copy is the one of ``group/``."""
    record = (root / "group" / "provenance.json").read_bytes()
    return [
        run
        for run in sorted((root / "logs").glob("group-run-*"))
        if (run / "provenance.json").is_file() and (run / "provenance.json").read_bytes() == record
    ]


def _run(
    tmp_path: Path,
    *,
    alpha: float = 0.05,
    randomised: bool = False,
    n: int = N_SUBJECTS,
    exclusions: str | None = None,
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
    config = _config(
        tmp_path / "group.toml", alpha=alpha, randomised=randomised, exclusions=exclusions
    )
    _run_group(out, config)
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


def test_the_caption_says_where_the_zero_line_is(report: tuple[Path, str]) -> None:
    """M13: the reference of a ``zero:<c>`` test is zero, so the caption locates that line."""
    _, text = report
    section = text.split(">Paired values</h2>", 1)[1].split("</section>", 1)[0]
    captions = re.findall(r'<p class="caption">(.*?)</p>', section, flags=re.S)
    assert len(captions) == 2
    # Every subject of this fixture is on one side of zero (the offset of `_values`).
    for caption in captions:
        assert "the line at zero is outside the figure" in caption
        assert "read the tick labels" in caption


def test_the_caption_says_when_zero_is_inside_the_range(tmp_path: Path, monkeypatch: Any) -> None:
    """The other branch of M13: a hypothesis whose values straddle zero."""
    from dirconn.reports import figures as figures_module

    root = _run(tmp_path)
    real = figures_module.paired_points

    def straddle(values: Any, hypothesis: str, conditions: Any) -> Any:
        """The same subjects, one value below and one above zero."""
        return [(s, -abs(a), abs(b)) for s, a, b in real(values, hypothesis, conditions)]

    monkeypatch.setattr(figures_module, "paired_points", straddle)
    text = build_group_report(root).read_text(encoding="utf-8")
    assert "The line at zero is inside the drawn range." in text
    assert "outside the figure" not in text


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


def test_the_configuration_comes_from_the_run_that_wrote_group(tmp_path: Path) -> None:
    """Two runs, both log directories kept: the page uses the configuration of the second."""
    root = _run(tmp_path)  # run 1: alpha 0.05, order not randomised
    _run_group(root.parent, _config(tmp_path / "second.toml", alpha=0.5, randomised=True))
    (matching,) = _matching_runs(root)
    text = build_group_report(root).read_text(encoding="utf-8")
    assert "alpha = 0.5" in text
    assert ORDER_SENTENCE not in text
    assert _stars(text) > 0
    # The page names the run directory the configuration came from.
    assert f"logs/{matching.name}/group_config.toml" in text
    assert "its <code>provenance.json</code> copy is identical" in text


def test_a_configuration_of_another_run_is_refused(tmp_path: Path) -> None:
    """Ruling 21: with the run directory of ``group/`` gone, another run must not stand in."""
    root = _run(tmp_path)  # run 1: alpha 0.05
    _run_group(root.parent, _config(tmp_path / "second.toml", alpha=0.5, randomised=True))
    for run in _matching_runs(root):  # the run that wrote group/
        shutil.rmtree(run)

    with pytest.raises(GroupReportError) as error:
        build_group_report(root)
    message = str(error.value).replace("\\", "/")
    assert "group/provenance.json" in message
    written = json.loads((root / "group" / "provenance.json").read_text(encoding="utf-8"))
    assert written["GroupConfigHash"] in message
    left, _ = load_group_config(tmp_path / "group.toml")
    assert group_config_hash(left) in message
    assert group_config_hash(left) != written["GroupConfigHash"]
    assert "run the group level again" in message
    # Nothing was written: a page that cannot be trusted is not written at all.
    assert not (root / "group.html").exists()


def test_an_older_run_with_the_matching_configuration_is_used(tmp_path: Path) -> None:
    """Ruling 26: the hash is looked for in every run, not only in the newest one."""
    root = _run(tmp_path)  # run 1 writes group/, alpha 0.05
    (first,) = _matching_runs(root)
    (first / "provenance.json").unlink()  # its copy of the record is gone, its config stays
    # A newer run with another configuration, which must not be used. It writes group/ again, so
    # put the old record back afterwards: group/ and run 1 belong together.
    record = (root / "group" / "provenance.json").read_bytes()
    _run_group(root.parent, _config(tmp_path / "second.toml", alpha=0.5, randomised=True))
    (root / "group" / "provenance.json").write_bytes(record)
    for run in _matching_runs(root):  # the newer run's copy of its own record
        (run / "provenance.json").unlink()

    text = build_group_report(root).read_text(encoding="utf-8")
    assert f"logs/{first.name}/group_config.toml" in text
    assert "alpha = 0.05" in text
    assert ORDER_SENTENCE in text


def test_without_a_configuration_copy_the_report_is_refused(tmp_path: Path) -> None:
    """Ruling 26: a missing configuration raises ``GroupReportError``, not ``FileNotFoundError``."""
    root = _run(tmp_path)
    for run in (root / "logs").glob("group-run-*"):
        (run / "group_config.toml").unlink()
    with pytest.raises(GroupReportError) as error:
        build_group_report(root)
    message = str(error.value).replace("\\", "/")
    assert "group_config.toml" in message
    assert "run the group level again" in message
    assert not (root / "group.html").exists()


def test_a_changed_provenance_copy_still_names_its_run(tmp_path: Path) -> None:
    """No byte-identical copy, but the configuration has the recorded hash: it may be used."""
    root = _run(tmp_path)
    (run,) = _matching_runs(root)
    copy = run / "provenance.json"
    copy.write_bytes(copy.read_bytes() + b"\n")
    text = build_group_report(root).read_text(encoding="utf-8")
    assert f"logs/{run.name}/group_config.toml" in text
    assert "no run keeps a copy" in text
    assert "alpha = 0.05" in text


def test_a_missing_table_is_named_on_the_page(tmp_path: Path) -> None:
    """M7: an expected table that is not there is reported, not skipped in silence."""
    root = _run(tmp_path)
    (root / "group" / "desc-trgcMatrix_zeroMedOff_matrix.tsv").unlink()
    text = build_group_report(root).read_text(encoding="utf-8")
    assert "Missing output files" in text
    assert "desc-trgcMatrix_zeroMedOff_matrix.tsv" in text
    assert _count_svg(text) == 3


def test_node_exclusions_are_shown(tmp_path: Path) -> None:
    """M6: the rows of the exclude_nodes table the run used are on the page."""
    rows = "participant_id\tnode\treason\nsub-01\tSTN-L\tnoisy\nsub-01\tSTN-R\tnoisy\n"
    root = _run(tmp_path, exclusions=rows)
    text = build_group_report(root).read_text(encoding="utf-8")
    section = text.split(">Summary</h2>", 1)[1].split("</section>", 1)[0]
    assert "exclude_nodes" in section
    assert "<td>STN-L</td><td>noisy</td>" in section.replace("\n", "")
    assert "<td>STN-R</td><td>noisy</td>" in section.replace("\n", "")
    # The reason of the test is in the table of the subjects left out.
    assert "excluded_node" in section


def test_the_reason_codes_are_explained(report: tuple[Path, str]) -> None:
    """M12: the explanation list itself, not text that the other tables also hold."""
    _, text = report
    section = text.split(">Summary</h2>", 1)[1].split("</section>", 1)[0]
    assert "What the reason codes mean" in section
    rows = re.findall(r"<li><code>([a-z_]+)</code> — ([^<]+)</li>", section)
    assert [code for code, _ in rows] == [
        "ok",
        "missing_result",
        "stale_result",
        "design_skipped",
        "no_edge",
        "excluded_node",
        "hemisphere_mismatch",
    ]
    for code, sentence in rows:
        assert len(sentence.split()) >= 5, code
    explained = dict(rows)
    assert "design record" in explained["stale_result"]
    assert "exclude_nodes" in explained["excluded_node"]
    assert "same available node pairs" in explained["hemisphere_mismatch"]


def test_the_reason_codes_match_the_workflow() -> None:
    """Ruling 29: the page explains exactly the reasons the workflow can produce.

    `dirconn.reports.group` may not import `dirconn.workflows.group_stats`: that module reaches
    `dirconn.simulation` through `dirconn.workflows.participant`, which the import contracts
    forbid for `dirconn.reports`. So the two spellings of the vocabulary are pinned here.
    """
    codes = [code for code, _ in _REASON_CODES]
    assert codes[0] == "ok", "the page also explains a subject that is in the test"
    assert codes[1:] == list(REASON_WORDS)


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


def test_the_report_module_does_not_import_a_statistic() -> None:
    """I4: a module-level import would escape the monkeypatch above, so refuse it outright."""
    from dirconn.reports import group as module

    names = {"signed_rank_test", "adjust"}
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported = {alias.name for alias in node.names}
            assert not names & imported, f"line {node.lineno}: {sorted(names & imported)}"
            assert "signed_rank" not in (node.module or ""), f"line {node.lineno}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "signed_rank" not in alias.name, f"line {node.lineno}: {alias.name}"
    assert not names & set(vars(module))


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


def test_an_unknown_correction_is_named_as_written(tmp_path: Path) -> None:
    """M8: a correction this module does not know must not raise inside the report."""
    from dirconn.reports import group as module

    cfg, _ = load_group_config(_config(tmp_path / "group.toml"))
    family = cfg.family[0].model_copy(update={"correction": "sidak"})
    cfg = cfg.model_copy(update={"family": (family,), "matrix": ()})
    text = " ".join(module._methods(cfg, 0.05)["paragraphs"])
    assert "sidak" in text
    assert "Benjamini" not in text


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
    # M2: up to ten subjects get a legend, so the reader can tell the lines apart.
    assert "sub-01" in svg
    assert "sub-02" in svg


def test_paired_svg_without_a_complete_subject_is_empty() -> None:
    assert figures.paired_svg(_paired_values(), "nothing", CONDITIONS) == ""


def _numbers(svg: str) -> list[float]:
    """The numeric tick labels of an SVG (a minus sign is U+2212)."""
    out: list[float] = []
    for element in ET.fromstring(svg).iter():
        text = (element.text or "").replace("−", "-")
        try:
            out.append(float(text))
        except ValueError:
            continue
    return out


def test_paired_svg_scales_to_the_drawn_values() -> None:
    """M1: the line at zero must not take part in the y autoscale."""
    import pandas as pd

    rows = [
        ("sub-01", "MedOff", "H", 100.0),
        ("sub-01", "MedOn", "H", 101.0),
        ("sub-02", "MedOff", "H", 102.0),
        ("sub-02", "MedOn", "H", 103.0),
    ]
    frame = pd.DataFrame(rows, columns=["participant_id", "condition", "hypothesis", "value"])
    numbers = _numbers(figures.paired_svg(frame, "H", CONDITIONS))
    assert numbers
    # With zero inside the range the ticks would start at 0 and the four points would collapse.
    assert min(numbers) >= 90.0


def _panel(p: float = 0.4, p_adj: float = 0.01) -> Any:
    """A two-node panel: one tested pair ``A -> B`` with ``p`` and ``p_adj``, and its mirror."""
    import pandas as pd

    rows = [
        (0, 0, "A", "A", float("nan"), float("nan"), float("nan")),
        (0, 1, "A", "B", 0.5, p, p_adj),
        (1, 0, "B", "A", -0.5, p, p_adj),
        (1, 1, "B", "B", float("nan"), float("nan"), float("nan")),
    ]
    return pd.DataFrame(rows, columns=["i", "j", "source", "target", "median", "p", "p_adj"])


def _count_stars(svg: str) -> int:
    return sum(1 for e in ET.fromstring(svg).iter() if e.tag.endswith("text") and e.text == "*")


def test_median_matrix_svg_stars_the_significant_cells() -> None:
    svg = figures.median_matrix_svg(_panel(), ["A", "B"], 0.05, "trgcMatrix, MedOff")
    assert svg.startswith("<svg")
    # Ruling 16: the mirrored cell carries the star as well.
    assert _count_stars(svg) == 2
    assert _count_stars(figures.median_matrix_svg(_panel(), ["A", "B"], 0.001, "t")) == 0
    # White, like the stars of band_matrix_svg: readable on a saturated cell (M4).
    for element in ET.fromstring(svg).iter():
        if element.tag.endswith("text") and element.text == "*":
            assert "fill: #ffffff" in element.get("style", "")


def test_median_matrix_svg_stars_follow_the_adjusted_p_value() -> None:
    """I2: a raw p below alpha is not a star; only ``p_adj`` counts (R11)."""
    uncorrected = figures.median_matrix_svg(_panel(p=0.001, p_adj=0.4), ["A", "B"], 0.05, "t")
    assert _count_stars(uncorrected) == 0
    corrected = figures.median_matrix_svg(_panel(p=0.4, p_adj=0.001), ["A", "B"], 0.05, "t")
    assert _count_stars(corrected) == 2


def test_median_matrix_svg_is_symmetric_around_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """I3 (ADR 0005): a one-sided panel still gets limits symmetric around zero."""
    import pandas as pd
    from matplotlib.axes import Axes

    drawn: list[Any] = []
    original = Axes.imshow

    def spy(self: Axes, *args: Any, **kwargs: Any) -> Any:
        image = original(self, *args, **kwargs)
        drawn.append(image)
        return image

    monkeypatch.setattr(Axes, "imshow", spy)
    rows = [
        (0, 0, "A", "A", float("nan"), float("nan")),
        (0, 1, "A", "B", 0.5, 0.01),
        (1, 0, "B", "A", 0.1, 0.01),  # not the mirror of 0.5: the data range is one-sided
        (1, 1, "B", "B", float("nan"), float("nan")),
    ]
    panel = pd.DataFrame(rows, columns=["i", "j", "source", "target", "median", "p_adj"])
    figures.median_matrix_svg(panel, ["A", "B"], 0.05, "t")
    image = drawn[-1]
    assert image.get_cmap().name == "RdBu_r"
    assert image.get_clim() == (-0.5, 0.5)
