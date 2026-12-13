"""Generate (or check) the synthetic BIDS fixtures of the test suite.

Without ``--design`` the script writes ``tests/fixtures/bids_tiny``: five region-level (ROI)
units in ``derivatives/dirconn-roi`` and one raw BrainVision EEG recording.

With ``--design`` it writes ``tests/fixtures/bids_design``, the paired-design dataset of the
group-level end-to-end test: seven subjects, two conditions (``acq-A``, ``acq-B``), two
recordings per condition (``task-rest``, ``task-hold``) and six nodes with region and
hemisphere. See `generate_design` for what each subject is for.

Everything is seeded, but ``--check`` compares only the file list and the total size, not
hashes, so library versions may differ in incidental bytes.

Usage::

    python tools/make_bids_fixture.py --out tests/fixtures/bids_tiny [--force]
    python tools/make_bids_fixture.py --check tests/fixtures/bids_tiny
    python tools/make_bids_fixture.py --design --out tests/fixtures/bids_design [--force]
    python tools/make_bids_fixture.py --design --check tests/fixtures/bids_design
"""

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

BASE_SEED = 20261116
MAX_BYTES = 5_000_000
#: Size budget of ``bids_design``. ``bids_tiny`` stays below 2 MB, so both together stay below
#: `MAX_BYTES` (assumption C-P5-4 of the group-level plan).
DESIGN_MAX_BYTES = 2_000_000

#: Every file of the dataset, relative to its root.
EXPECTED_FILES: list[str] = [
    "README",
    "dataset_description.json",
    "participants.json",
    "participants.tsv",
    "sub-01/sub-01_scans.tsv",
    "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json",
    "sub-01/eeg/sub-01_space-CapTrak_electrodes.json",
    "sub-01/eeg/sub-01_space-CapTrak_electrodes.tsv",
    "sub-01/eeg/sub-01_task-rest_channels.tsv",
    "sub-01/eeg/sub-01_task-rest_eeg.eeg",
    "sub-01/eeg/sub-01_task-rest_eeg.json",
    "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
    "sub-01/eeg/sub-01_task-rest_eeg.vmrk",
    "sub-01/eeg/sub-01_task-rest_events.json",
    "sub-01/eeg/sub-01_task-rest_events.tsv",
    "derivatives/dirconn-roi/dataset_description.json",
    *(
        f"derivatives/dirconn-roi/{directory}/eeg/{stem}_desc-DK_{suffix}"
        for directory, stem in [
            ("sub-01", "sub-01_task-rest_run-1"),
            ("sub-01", "sub-01_task-rest_run-2"),
            ("sub-01", "sub-01_task-move"),
            ("sub-02/ses-01", "sub-02_ses-01_task-rest"),
            ("sub-02/ses-02", "sub-02_ses-02_task-move"),
        ]
        for suffix in ("channels.json", "channels.tsv", "eeg.fif", "eeg.json")
    ),
]

#: (subject, session, task, run) of the five ROI units, in seed order.
ROI_UNITS = [
    ("01", None, "rest", 1),
    ("01", None, "rest", 2),
    ("01", None, "move", None),
    ("02", "01", "rest", None),
    ("02", "02", "move", None),
]
SENSOR_NAMES = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
CUE_ONSETS = [2, 6, 10, 14, 18]
BAD_SEGMENTS = [(5.0, 0.8), (12.0, 0.7)]

# --- the paired-design dataset ``bids_design`` -------------------------------------------------

DESIGN_SEED = 20261212
#: Sampling rate in Hz. The Nyquist frequency (50 Hz) leaves room for the beta band and for the
#: frequency grid of the end-to-end configuration (4 to 40 Hz).
DESIGN_SFREQ = 100.0
#: Seconds per recording, and for the subject with too little valid data (``sub-07``).
DESIGN_SECONDS = 10.0
DESIGN_SHORT_SECONDS = 3.0
#: ``(label, region, hemisphere, node kind)`` of the six nodes, in recording order.
DESIGN_NODES: tuple[tuple[str, str, str, str], ...] = (
    ("M1-L", "M1", "lh", "cortical"),
    ("SMA-L", "SMA", "lh", "cortical"),
    ("STN-L", "STN", "lh", "direct"),
    ("M1-R", "M1", "rh", "cortical"),
    ("SMA-R", "SMA", "rh", "cortical"),
    ("STN-R", "STN", "rh", "direct"),
)
#: The true edges: both cortical regions drive the STN of their own hemisphere.
DESIGN_DRIVES = (("M1-L", "STN-L"), ("SMA-L", "STN-L"), ("M1-R", "STN-R"), ("SMA-R", "STN-R"))
#: Coupling strength per condition; ``acq-A`` is the stronger one, so ``B-A`` is negative.
DESIGN_STRENGTH = {"A": 0.5, "B": 0.25}
#: Transmission delay in ms; two samples at `DESIGN_SFREQ`.
DESIGN_DELAY_MS = 20.0
#: Centre frequency of every node's own oscillation, inside the beta band.
DESIGN_FREQ_HZ = 20.0
DESIGN_SUBJECTS = tuple(f"{index:02d}" for index in range(1, 8))
DESIGN_CONDITIONS = ("A", "B")
DESIGN_TASKS = ("rest", "hold")
#: The subject without a right STN node, and the one with too little valid data.
DESIGN_WITHOUT_NODE = ("06", "STN-R")
DESIGN_SHORT_SUBJECT = "07"
#: Factor applied to the robust standard deviation of the first channel at one sample, so that
#: ``prepare.reject_robust_z`` has something to reject.
DESIGN_SPIKE_Z = 40.0

#: Every file of the paired-design dataset, relative to its root.
DESIGN_EXPECTED_FILES: list[str] = [
    "README",
    "dataset_description.json",
    "derivatives/dirconn-roi/dataset_description.json",
    "participants.tsv",
    *(
        f"derivatives/dirconn-roi/sub-{subject}/eeg/"
        f"sub-{subject}_task-{task}_acq-{condition}_desc-DK_{suffix}"
        for subject in DESIGN_SUBJECTS
        for task in DESIGN_TASKS
        for condition in DESIGN_CONDITIONS
        for suffix in ("channels.json", "channels.tsv", "eeg.fif", "eeg.json")
    ),
]


def _write_roi_units(root: Path) -> None:
    from dirconn import Edge, Network, direct_node, dk_node, write_roi_bids
    from dirconn.simulation import NodeDynamics, simulate

    cortical = ["precuneus-lh", "postcentral-lh", "superiorfrontal-lh"]
    nodes = [
        dk_node(name, region=name.removesuffix("-lh"), hemisphere="lh", atlas="DK")
        for name in cortical
    ]
    nodes.append(direct_node("STN-L", region="STN", hemisphere="lh"))
    dynamics = {
        name: NodeDynamics(kind="oscillator", freq_hz=freq)
        for name, freq in zip([*cortical, "STN-L"], (10.0, 20.0, 15.0, 8.0), strict=True)
    }
    for index, (subject, session, task, run) in enumerate(ROI_UNITS):
        seed = BASE_SEED + index
        if task == "move":
            link = Edge("STN-L", "postcentral-lh", strength=0.4, delay_ms=12.0)
        else:
            link = Edge("postcentral-lh", "STN-L", strength=0.4, delay_ms=12.0)
        network = Network(
            nodes=nodes,
            edges=[Edge("precuneus-lh", "postcentral-lh", strength=0.4, delay_ms=12.0), link],
            name=f"tiny-{task}",
        )
        sim = simulate(
            network,
            sfreq=250.0,
            n_times=10000,
            seed=seed,
            dynamics=dynamics,
            snr_db=10.0,
            n_background=0,
            node_scale="unit",
        )
        series = sim.roi_observations(snr_db=10.0, seed=seed)
        write_roi_bids(
            series,
            root / "derivatives" / "dirconn-roi",
            subject=subject,
            session=session,
            task=task,
            run=run,
            description="DK",
            datatype="eeg",
        )


def _write_sensor_recording(root: Path) -> None:
    import mne
    from mne_bids import BIDSPath, write_raw_bids

    sfreq, seconds = 500.0, 20
    n_times = int(sfreq * seconds)
    rng = np.random.default_rng(BASE_SEED)
    t = np.arange(n_times) / sfreq
    data = 1e-5 * (rng.standard_normal((len(SENSOR_NAMES), n_times)) + np.sin(2 * np.pi * 10 * t))
    info = mne.create_info(SENSOR_NAMES, sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose="error")
    # "standard_1020" is deprecated in MNE 1.13 (removed in 1.14); colin27_1020 has the same names.
    raw.set_montage(mne.channels.make_standard_montage("colin27_1020"), verbose="error")
    raw.info["line_freq"] = 50.0
    # mne-bids derives events.tsv from the annotations, so the cues and the BAD segments become
    # rows of events.tsv (the BIDS-native place, which read_raw_bids restores as annotations).
    rows = sorted(
        [(float(onset), 0.0, "cue") for onset in CUE_ONSETS]
        + [(onset, duration, "BAD_segment") for onset, duration in BAD_SEGMENTS]
    )
    onsets, durations, descriptions = zip(*rows, strict=True)
    raw.set_annotations(mne.Annotations(list(onsets), list(durations), list(descriptions)))
    path = BIDSPath(root=root, subject="01", task="rest", datatype="eeg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_raw_bids(
            raw, path, format="BrainVision", allow_preload=True, overwrite=True, verbose="error"
        )


def _design_units() -> list[tuple[str, str, str]]:
    """Return ``(subject, condition, task)`` of every design recording, in seed order."""
    return [
        (subject, condition, task)
        for subject in DESIGN_SUBJECTS
        for condition in DESIGN_CONDITIONS
        for task in DESIGN_TASKS
    ]


def _design_labels(subject: str) -> list[str]:
    """Return the node labels of ``subject`` (one subject is missing a node)."""
    missing = DESIGN_WITHOUT_NODE[1] if subject == DESIGN_WITHOUT_NODE[0] else None
    return [label for label, *_ in DESIGN_NODES if label != missing]


def _design_network(subject: str, condition: str) -> Any:
    """Return the simulated network of one subject and condition."""
    from dirconn import ChannelMeta, Edge, Network, direct_node

    labels = _design_labels(subject)
    nodes = []
    for label, region, hemisphere, kind in DESIGN_NODES:
        if label not in labels:
            continue
        if kind == "direct":
            nodes.append(direct_node(label, region=region, hemisphere=hemisphere))
        else:
            nodes.append(
                ChannelMeta(label, node_kind=kind, region=region, hemisphere=hemisphere, atlas="DK")
            )
    edges = [
        Edge(source, target, strength=DESIGN_STRENGTH[condition], delay_ms=DESIGN_DELAY_MS)
        for source, target in DESIGN_DRIVES
        if source in labels and target in labels
    ]
    return Network(nodes=nodes, edges=edges, name=f"design-{condition}")


def _design_annotations(seconds: float) -> Any:
    """Return the ``rest`` interval and the ``BAD`` segment of a recording of ``seconds``."""
    import mne

    return mne.Annotations(
        onset=[0.05 * seconds, 0.3 * seconds],
        duration=[0.9 * seconds, 0.05 * seconds],
        description=["rest", "BAD_segment"],
    )


def _write_design_units(root: Path) -> None:
    """Write every recording of the paired-design dataset below ``root``."""
    import dataclasses

    from dirconn import write_roi_bids
    from dirconn.simulation import NodeDynamics, simulate

    for index, (subject, condition, task) in enumerate(_design_units()):
        seed = DESIGN_SEED + index
        labels = _design_labels(subject)
        seconds = DESIGN_SHORT_SECONDS if subject == DESIGN_SHORT_SUBJECT else DESIGN_SECONDS
        n_times = int(DESIGN_SFREQ * seconds)
        sim = simulate(
            _design_network(subject, condition),
            sfreq=DESIGN_SFREQ,
            n_times=n_times,
            seed=seed,
            dynamics={
                label: NodeDynamics(kind="oscillator", freq_hz=DESIGN_FREQ_HZ) for label in labels
            },
            snr_db=10.0,
            n_background=0,
            node_scale="unit",
        )
        series = sim.roi_observations(snr_db=10.0, seed=seed)
        data = np.array(series.data, dtype=float)
        data[0, 0, int(0.6 * n_times)] += DESIGN_SPIKE_Z * float(np.std(data[0, 0]))
        write_roi_bids(
            dataclasses.replace(series, data=data),
            root / "derivatives" / "dirconn-roi",
            subject=subject,
            task=task,
            acquisition=condition,
            description="DK",
            datatype="eeg",
            annotations=_design_annotations(seconds),
        )


def generate_design(out: Path, *, force: bool = False) -> None:
    """Write the paired-design dataset into ``out``.

    Seven subjects, two conditions (``acq-A`` is coupled twice as strongly as ``acq-B``) and two
    recordings per condition (``task-rest``, ``task-hold``). Every recording carries a ``rest``
    interval, a ``BAD`` segment and one spike for ``prepare.reject_robust_z``. ``sub-01`` to
    ``sub-05`` are complete, ``sub-06`` has no ``STN-R`` node, and ``sub-07`` is too short, so
    the design planning skips it.

    Parameters
    ----------
    out : pathlib.Path
        Target directory; must not exist unless ``force`` is set.
    force : bool
        Delete an existing ``out`` first.
    """
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} exists; pass --force to replace it.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    _write_design_units(out)
    # mne_bids writes this one with the platform newline; the fixture is committed with -text,
    # so every text file of it must hold LF on every platform
    desc = out / "derivatives" / "dirconn-roi" / "dataset_description.json"
    desc.write_text(desc.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    description = {"Name": "dirconn paired-design fixture", "BIDSVersion": "1.9.0"}
    (out / "dataset_description.json").write_text(
        json.dumps(description, indent=4) + "\n", newline="\n"
    )
    rows = "".join(f"sub-{subject}\t{60 + int(subject)}\tpd\n" for subject in DESIGN_SUBJECTS)
    (out / "participants.tsv").write_text(
        "participant_id\tage\tgroup\n" + rows, newline="\n", encoding="utf-8"
    )
    (out / "README").write_text(
        "Synthetic paired-design dataset written by tools/make_bids_fixture.py --design.\n",
        newline="\n",
        encoding="utf-8",
    )


def generate(out: Path, *, force: bool = False) -> None:
    """Write the dataset into ``out``.

    Parameters
    ----------
    out : pathlib.Path
        Target directory; must not exist unless ``force`` is set.
    force : bool
        Delete an existing ``out`` first.
    """
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} exists; pass --force to replace it.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    _write_sensor_recording(out)
    _write_roi_units(out)
    # mne-bids writes both files for the recording; replace them with the fixture's own content.
    description = {"Name": "dirconn tiny fixture", "BIDSVersion": "1.9.0"}
    (out / "dataset_description.json").write_text(
        json.dumps(description, indent=4) + "\n", newline="\n"
    )
    participants = "participant_id\tage\tgroup\nsub-01\t61\tpd\nsub-02\t58\tpd\n"
    (out / "participants.tsv").write_text(participants, newline="\n")


def check(root: Path, *, design: bool = False) -> list[str]:
    """Return the problems found in the dataset at ``root`` (empty when it is as expected).

    Parameters
    ----------
    root : pathlib.Path
        Dataset root.
    design : bool
        Check the paired-design dataset instead of the tiny one.

    Returns
    -------
    list of str
        One message per missing file, unexpected file, or size violation.
    """
    expected = DESIGN_EXPECTED_FILES if design else EXPECTED_FILES
    max_bytes = DESIGN_MAX_BYTES if design else MAX_BYTES
    found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    problems = [f"missing: {name}" for name in expected if name not in found]
    problems += [f"unexpected: {name}" for name in found if name not in expected]
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total >= max_bytes:
        problems.append(f"total size {total} bytes is not below {max_bytes}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="generate the dataset here")
    group.add_argument("--check", type=Path, help="verify the dataset here")
    parser.add_argument("--force", action="store_true", help="replace an existing --out")
    parser.add_argument(
        "--design", action="store_true", help="the paired-design dataset instead of the tiny one"
    )
    args = parser.parse_args(argv)
    if args.check is not None:
        problems = check(args.check, design=args.design)
        for line in problems:
            print(line)
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if args.design:
        generate_design(args.out, force=args.force)
    else:
        generate(args.out, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
