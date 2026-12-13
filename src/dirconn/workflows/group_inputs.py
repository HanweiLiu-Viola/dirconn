"""Find the participant results that enter the group level.

The group level reads only ``OUTPUT_DIR/dirconn``. It starts from the design records that a
participant run with a ``[design]`` section writes (`dirconn.workflows.participant.
write_design_record`), takes one plan per subject and finds that plan's results through the
``Design`` block of the result sidecars (`dirconn.io.derivatives.write_result`). A result is used
only when its ``Design.Sha256`` is the digest of the record's current bytes and its
``Design.File`` names that record (the rerun rule of ADR 0007): a result left over from an
earlier run is *stale* and is reported, not used.

The reasons a subject's value is left out start here, with the fixed words of the group level:
`DESIGN_SKIPPED` (with the plan's ``Skipped`` text), `MISSING_RESULT` and `STALE_RESULT`. The
whole vocabulary is `dirconn.workflows.group_stats.REASON_WORDS`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dirconn.workflows.config import load_config
from dirconn.workflows.group_config import GroupConfig
from dirconn.workflows.participant import CONFIG_FILE, design_record_path

__all__ = [
    "DESIGN_SKIPPED",
    "MISSING_RESULT",
    "STALE_RESULT",
    "GroupInputError",
    "GroupInputs",
    "ResultRef",
    "SubjectInputs",
    "collect_group_inputs",
]

_SIDECAR_SUFFIX = "_conn.json"
_EDGES_SUFFIX = "_edges.tsv"

#: Reason of a subject whose plans the design skipped; the plan's text follows a colon.
DESIGN_SKIPPED = "design_skipped"
#: Reason of a ``(condition, desc)`` without a result.
MISSING_RESULT = "missing_result"
#: Reason of a result that does not match its design record any more.
STALE_RESULT = "stale_result"


class GroupInputError(ValueError):
    """The participant output cannot be used by the group level (the CLI exits with code 2)."""


@dataclass(frozen=True)
class ResultRef:
    """One participant result that the group level may use.

    Parameters
    ----------
    desc : str
        The result's desc (its sidecar's ``Estimator``).
    sidecar : Path
        The ``_conn.json`` sidecar.
    edges : Path
        The ``_edges.tsv`` table next to it.
    sidecar_sha256, edges_sha256 : str
        Digests of the two files' bytes.
    task_key : str or None
        The sidecar's ``TaskKey``; ``None`` when it is absent or not a string.
    meta : dict
        The parsed sidecar.
    """

    desc: str
    sidecar: Path
    edges: Path
    sidecar_sha256: str
    edges_sha256: str
    task_key: str | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class SubjectInputs:
    """The plan of one subject and the results found for it.

    Parameters
    ----------
    participant : str
        Participant label, without ``sub-``.
    session : str or None
        Session of the plan's design record, without ``ses-``.
    plan : str or None
        The plan's ``Label`` (the sidecars' ``Design.Plan``).
    record : Path
        The design record that holds the plan.
    record_sha256 : str
        Digest of the record's bytes.
    analysis_hash : str
        The record's ``AnalysisHash``.
    skipped : str or None
        `DESIGN_SKIPPED`, a colon and the plan's ``Skipped`` text when the subject has only skipped
        plans; ``results`` and ``problems`` are empty then. ``None`` otherwise.
    results : dict of (str, str) to ResultRef
        The valid results, keyed ``(condition, desc)``.
    problems : dict of (str, str) to str
        Why a ``(condition, desc)`` has no result: `MISSING_RESULT` or `STALE_RESULT`.
    """

    participant: str
    session: str | None
    plan: str | None
    record: Path
    record_sha256: str
    analysis_hash: str
    skipped: str | None
    results: dict[tuple[str, str], ResultRef]
    problems: dict[tuple[str, str], str]


@dataclass(frozen=True)
class GroupInputs:
    """The inputs of a group-level run.

    Parameters
    ----------
    root : Path
        Derivatives root, ``OUTPUT_DIR/dirconn``.
    analysis_hash : str
        The ``AnalysisHash`` shared by every design record used.
    subjects : tuple of SubjectInputs
        One entry per subject, sorted by participant label.
    """

    root: Path
    analysis_hash: str
    subjects: tuple[SubjectInputs, ...]


@dataclass(frozen=True)
class _Record:
    participant: str
    session: str | None
    path: Path
    sha256: str
    data: dict[str, Any]


def _strip(label: str, prefix: str) -> str:
    return label[len(prefix) :] if label.startswith(prefix) else label


def _find_records(root: Path) -> list[tuple[str, str | None, Path]]:
    """Return ``(participant, session, path)`` of every design record below ``root``."""
    found: list[tuple[str, str | None, Path]] = []
    for sub_dir in sorted(root.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        participant = _strip(sub_dir.name, "sub-")
        candidates: list[tuple[str | None, Path]] = [
            (None, design_record_path(root, participant, None))
        ]
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            if ses_dir.is_dir():
                session = _strip(ses_dir.name, "ses-")
                candidates.append((session, design_record_path(root, participant, session)))
        found.extend((participant, s, path) for s, path in candidates if path.is_file())
    return found


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise GroupInputError(f"cannot read the {what} {path}: {exc}") from None
    if not isinstance(data, dict):
        raise GroupInputError(f"the {what} {path} is not a JSON object.")
    return data


def _read_record(root: Path, participant: str, session: str | None, path: Path) -> _Record:
    raw = path.read_bytes()
    data = _read_json(path, "design record")
    if not isinstance(data.get("AnalysisHash"), str) or not isinstance(data.get("Plans"), list):
        raise GroupInputError(
            f"the design record {path} has no AnalysisHash or no Plans; it was not written by "
            "a dirconn participant run."
        )
    for plan in data["Plans"]:
        if not isinstance(plan, dict) or not isinstance(plan.get("Label"), str):
            raise GroupInputError(f"the design record {path} has a plan without a Label.")
    return _Record(participant, session, path, hashlib.sha256(raw).hexdigest(), data)


def _plan_conditions(plan: dict[str, Any]) -> list[Any]:
    conditions = plan.get("Conditions")
    if not isinstance(conditions, list):
        return []
    return [c.get("Condition") if isinstance(c, dict) else None for c in conditions]


def _sidecars(root: Path, participant: str) -> list[tuple[Path, dict[str, Any]]]:
    """Return every ``*_conn.json`` below ``root/sub-<participant>`` with its parsed content."""
    sub_dir = root / f"sub-{participant}"
    return [
        (path, _read_json(path, "result sidecar"))
        for path in sorted(sub_dir.rglob(f"*{_SIDECAR_SUFFIX}"))
        if path.is_file()
    ]


def _matches(meta: dict[str, Any], plan: str, condition: str, desc: str) -> bool:
    design = meta.get("Design")
    return (
        isinstance(design, dict)
        and design.get("Plan") == plan
        and design.get("Condition") == condition
        and meta.get("Estimator") == desc
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _subject_results(
    root: Path,
    record: _Record,
    plan: str,
    conditions: Sequence[str],
    descs: Sequence[str],
) -> tuple[dict[tuple[str, str], ResultRef], dict[tuple[str, str], str], set[str]]:
    """Return the results, the problems, and the descs with an edge table (stale or not).

    A desc counts as present when a sidecar of the plan and condition has an ``_edges.tsv``
    next to it, stale or not: the group level reads that table, so an output written with
    ``output.long_table = false`` leaves every desc absent (Ruling 31).
    """
    record_file = record.path.relative_to(root).as_posix()
    sidecars = _sidecars(root, record.participant)
    results: dict[tuple[str, str], ResultRef] = {}
    problems: dict[tuple[str, str], str] = {}
    seen: set[str] = set()
    for condition in conditions:
        for desc in descs:
            key = (condition, desc)
            hits = [(p, m) for p, m in sidecars if _matches(m, plan, condition, desc)]
            if len(hits) > 1:
                names = ", ".join(p.relative_to(root).as_posix() for p, _ in hits)
                raise GroupInputError(
                    f"{len(hits)} result sidecars of plan {plan}, condition {condition}, desc "
                    f"{desc}: {names}. Keep one and move the others out of the output directory."
                )
            if not hits:
                problems[key] = MISSING_RESULT
                continue
            ((sidecar, meta),) = hits
            edges = sidecar.with_name(sidecar.name[: -len(_SIDECAR_SUFFIX)] + _EDGES_SUFFIX)
            has_edges = edges.is_file()
            if has_edges:
                seen.add(desc)
            design = meta["Design"]
            if design.get("Sha256") != record.sha256 or design.get("File") != record_file:
                problems[key] = STALE_RESULT
                continue
            if not has_edges:
                problems[key] = MISSING_RESULT
                continue
            task_key = meta.get("TaskKey")
            results[key] = ResultRef(
                desc=desc,
                sidecar=sidecar,
                edges=edges,
                sidecar_sha256=_sha256(sidecar),
                edges_sha256=_sha256(edges),
                task_key=task_key if isinstance(task_key, str) else None,
                meta=meta,
            )
    return results, problems, seen


def collect_group_inputs(
    root: Path,
    gcfg: GroupConfig,
    descs: Sequence[str],
    *,
    participant_labels: Sequence[str] | None = None,
    session_ids: Sequence[str] | None = None,
) -> GroupInputs:
    """Find each subject's plan and the results of the needed descs.

    Parameters
    ----------
    root : Path
        Derivatives root, ``OUTPUT_DIR/dirconn``.
    gcfg : GroupConfig
        The ``[group]`` section; its ``conditions`` must be the conditions of every plan.
    descs : sequence of str
        The descs whose results are needed (repeats are ignored).
    participant_labels : sequence of str, optional
        Keep only these participants; ``"01"`` and ``"sub-01"`` are the same.
    session_ids : sequence of str, optional
        Keep only the design records of these sessions (``"1"`` or ``"ses-1"``); a record
        without a session is left out when this is given.

    Returns
    -------
    GroupInputs
        One `SubjectInputs` per subject left by the filters.

    Raises
    ------
    GroupInputError
        If ``root/dirconn.toml`` does not exist; if there is no design record (the output of a
        participant run without ``[design]``), a record cannot be read, or no record is left by
        the filters; if a participant label has no design record; if the records have different
        ``AnalysisHash``; if a subject has more than one plan that is not skipped (several
        sessions or data types); if the conditions of a plan differ from ``gcfg.conditions``;
        if a plan, condition and desc have more than one result sidecar, or a sidecar cannot be
        read; if ``dirconn.toml`` cannot be read; if a desc has no result with an
        ``_edges.tsv``, current or stale, in any subject whose plan is not skipped (a misspelt
        measure, a control that ``controls.time_reversal_methods`` does not compute, or a
        participant run with ``output.long_table = false``, which the message names when the
        stored ``dirconn.toml`` has that setting).

    Notes
    -----
    A subject whose plans are all skipped gives a `SubjectInputs` with ``skipped`` set (the first
    skipped plan by label). For the plan used, each ``(condition, desc)`` is looked up among the
    ``*_conn.json`` below ``root/sub-<label>``: the sidecar whose ``Design.Plan`` is the plan's
    ``Label``, whose ``Design.Condition`` is the condition and whose ``Estimator`` is the desc.
    The result is ``"stale_result"`` unless ``Design.Sha256`` is the digest of the record's bytes
    and ``Design.File`` is the record's path relative to ``root``; it is ``"missing_result"``
    when there is no such sidecar or no ``_edges.tsv`` next to it (a stale result stays
    ``"stale_result"`` even without that table). A desc that only some subjects
    lack stays ``"missing_result"`` for them; the check that some subject has it is skipped when
    every subject's plans are skipped. The stored ``dirconn.toml`` is read for its
    ``output.long_table`` only to explain that refusal: the participant level writes that file on
    the first run alone, so a later run with another setting leaves it unchanged. NetCDF files are
    never read.
    """
    root = Path(root)
    if not (root / CONFIG_FILE).is_file():
        raise GroupInputError(
            f"{root / CONFIG_FILE} does not exist; the group level needs the output of a "
            "dirconn participant run in OUTPUT_DIR/dirconn."
        )
    try:
        long_table = load_config(root / CONFIG_FILE).output.long_table
    except (OSError, ValueError) as exc:
        raise GroupInputError(f"cannot read {root / CONFIG_FILE}: {exc}") from None
    located = _find_records(root)
    if not located:
        raise GroupInputError(
            f"no design record (sub-XX[/ses-YY]/sub-XX[_ses-YY]_design.json) in {root}; the "
            "group level needs the output of a participant run with a [design] section."
        )

    if participant_labels is not None:
        wanted = {_strip(label, "sub-") for label in participant_labels}
        unknown = sorted(wanted - {participant for participant, _, _ in located})
        if unknown:
            raise GroupInputError(f"no design record for participant(s) {unknown} in {root}.")
        located = [item for item in located if item[0] in wanted]
    if session_ids is not None:
        sessions = {_strip(label, "ses-") for label in session_ids}
        located = [item for item in located if item[1] in sessions]
    if not located:
        raise GroupInputError(
            f"no design record in {root} is left by --participant-label and --session-id."
        )

    records = [_read_record(root, *item) for item in located]
    hashes = sorted({r.data["AnalysisHash"] for r in records})
    if len(hashes) > 1:
        by_hash = {
            h: [r.path.relative_to(root).as_posix() for r in records if r.data["AnalysisHash"] == h]
            for h in hashes
        }
        detail = "; ".join(f"{h}: {', '.join(paths)}" for h, paths in by_hash.items())
        raise GroupInputError(
            f"the design records have different AnalysisHash values ({detail}); they come from "
            "participant runs with different configurations. Rerun the participant level with "
            "one configuration, or select the records with --participant-label and --session-id."
        )

    wanted_conditions = set(gcfg.conditions)
    for record in records:
        for plan in record.data["Plans"]:
            found = _plan_conditions(plan)
            if set(found) != wanted_conditions or len(found) != len(wanted_conditions):
                raise GroupInputError(
                    f"plan {plan['Label']} of {record.path.relative_to(root).as_posix()} has the "
                    f"conditions {found}, but [group].conditions is {list(gcfg.conditions)}."
                )

    unique_descs = list(dict.fromkeys(descs))
    conditions = list(gcfg.conditions)
    subjects = []
    seen: set[str] = set()
    for participant in sorted({r.participant for r in records}):
        plans = sorted(
            (
                (record, plan)
                for record in records
                if record.participant == participant
                for plan in record.data["Plans"]
            ),
            key=lambda item: str(item[1]["Label"]),
        )
        usable = [(record, plan) for record, plan in plans if plan.get("Skipped") is None]
        if len(usable) > 1:
            labels = ", ".join(plan["Label"] for _, plan in usable)
            raise GroupInputError(
                f"sub-{participant} has {len(usable)} plans that are not skipped ({labels}); the "
                "group level uses one plan per subject. Select one session with --session-id "
                "(plans of several data types in one session are not supported)."
            )
        if not plans:
            raise GroupInputError(f"the design records of sub-{participant} hold no plan.")
        record, plan = usable[0] if usable else plans[0]
        if usable:
            skipped = None
            results, problems, present = _subject_results(
                root, record, plan["Label"], conditions, unique_descs
            )
            seen |= present
        else:
            skipped, results, problems = f"{DESIGN_SKIPPED}: {plan['Skipped']}", {}, {}
        subjects.append(
            SubjectInputs(
                participant=participant,
                session=record.session,
                plan=plan["Label"],
                record=record.path,
                record_sha256=record.sha256,
                analysis_hash=record.data["AnalysisHash"],
                skipped=skipped,
                results=results,
                problems=problems,
            )
        )
    absent = [desc for desc in unique_descs if desc not in seen]
    if absent and any(s.skipped is None for s in subjects):
        # The stored dirconn.toml is the first run's configuration (the participant level writes
        # it once), so output.long_table explains this refusal but never causes it (Ruling 31).
        hint = (
            ""
            if long_table
            else f" {root / CONFIG_FILE} sets output.long_table = false: a participant run with "
            "that setting writes no _edges.tsv. Rerun the participant level with "
            "output.long_table = true."
        )
        raise GroupInputError(
            f"no subject has a result of desc(s) {absent} with an edge table (no *_conn.json "
            "with that Estimator, and an _edges.tsv next to it, for the subjects' plans). Check "
            "the spelling of the [group] measures; a control result (for example ssgctr, trgc) "
            "exists only for the methods in controls.time_reversal_methods of the participant "
            f"configuration.{hint}"
        )
    return GroupInputs(root=root, analysis_hash=hashes[0], subjects=tuple(subjects))
