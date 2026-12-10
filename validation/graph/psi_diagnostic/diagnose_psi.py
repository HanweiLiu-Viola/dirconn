"""Post-hoc diagnostic of the psi hub direction recovery of stage G3 (44/50, failed).

This script does not change the benchmark of ``tests/graph/test_fc_end_to_end.py``: same truth,
same seeds 0-49, same band (1-49 Hz), same segment length (2 s), same recovery definition. It
checks the implementation, decomposes psi over frequency, and summarises psi by target and seed.
The analysis with a narrower band (section E) is exploratory only; it does not replace the test.

Usage::

    python validation/graph/psi_diagnostic/diagnose_psi.py

Output: ``report_data.json`` and ``fig*.png`` next to this script.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mne.time_frequency import csd_array_multitaper  # noqa: E402

import dirconn  # noqa: E402
from dirconn import DirconnWarning, TimeSeries  # noqa: E402
from dirconn.graph import Graph  # noqa: E402
from dirconn.methods._csd import DEFAULT_TIME_HALFBANDWIDTH, cross_spectra  # noqa: E402
from dirconn.methods.coherency import coherency  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tests" / "graph"))
import test_fc_end_to_end as bench  # noqa: E402

warnings.simplefilter("ignore", DirconnWarning)
warnings.filterwarnings("ignore", message="The graph has .* nodes")

BAND = bench.PSI_BAND
SEG = bench.PSI_SEGMENT_S
COUPLING = (8.0, 12.0)  # around the hub rhythm of 10 Hz; used to split contributions only


def spectra(data: TimeSeries):
    """Frequencies, coherency (n, n, f) and per-pair contributions (n, n, f-1) in the band."""
    s = cross_spectra(
        data, segment_length=SEG, time_halfbandwidth=DEFAULT_TIME_HALFBANDWIDTH,
        fmin=BAND[0], fmax=BAND[1],
    )  # fmt: skip
    keep = (s.freqs >= BAND[0]) & (s.freqs <= BAND[1])
    coh = coherency(s)[:, :, keep]
    contrib = (np.conj(coh[:, :, :-1]) * coh[:, :, 1:]).imag
    return s.freqs[keep], coh, contrib


def psi_from_mne(data: TimeSeries) -> np.ndarray:
    """Psi from MNE's multitaper CSD on the same 2 s segments: an independent code path."""
    seg = int(round(SEG * data.sfreq))
    x = data.data[0] if data.data.ndim == 3 else data.data
    n_seg = x.shape[-1] // seg
    epochs = x[:, : n_seg * seg].reshape(x.shape[0], n_seg, seg).transpose(1, 0, 2)
    bandwidth = 2 * DEFAULT_TIME_HALFBANDWIDTH / SEG
    csd = csd_array_multitaper(
        epochs, data.sfreq, fmin=BAND[0], fmax=BAND[1], bandwidth=bandwidth, verbose=False
    )
    freqs = np.asarray(csd.frequencies)
    full = np.stack([csd.get_data(f) for f in freqs], axis=-1)
    power = np.einsum("iif->if", full).real
    coh = full / np.sqrt(power[:, None, :] * power[None, :, :])
    return (np.conj(coh[:, :, :-1]) * coh[:, :, 1:]).imag.sum(axis=-1), freqs


def implementation_checks(report: dict) -> None:
    """Check psi against its decomposition, an MNE path, the bins, R2 and a delayed copy."""
    checks: dict = {}
    # I1, I2, I3: own decomposition and MNE path against dirconn.psi; frequency bins
    diffs_own, diffs_mne = [], []
    for seed in (0, 23, 39):
        data = bench._data(seed)
        conn = dirconn.psi(data, bands=[BAND], segment_length=SEG)
        ref = conn.values[:, :, 0, 0]
        freqs, _, contrib = spectra(data)
        own = contrib.sum(axis=-1)
        mne_psi, mne_freqs = psi_from_mne(data)
        off = ~np.eye(len(ref), dtype=bool)
        diffs_own.append(float(np.abs(own - ref)[off].max()))
        diffs_mne.append(float(np.abs(mne_psi - ref)[off].max()))
        if seed == 0:
            checks["bins"] = {
                "first_hz": float(freqs[0]),
                "last_hz": float(freqs[-1]),
                "n_bins": int(freqs.size),
                "resolution_hz": float(np.diff(freqs).min()),
                "ascending": bool((np.diff(freqs) > 0).all()),
                "provenance_bins_per_band": conn.provenance.details["bins_per_band"],
                "mne_bins": int(mne_freqs.size),
                "mne_same_freqs": bool(np.allclose(mne_freqs, freqs)),
            }
    checks["own_decomposition_max_abs_diff"] = max(diffs_own)
    checks["mne_path_max_abs_diff"] = max(diffs_mne)
    # I4: R2 mapping
    worst = 0.0
    one_direction = True
    for seed in range(5):
        conn = dirconn.psi(bench._data(seed), bands=[BAND], segment_length=SEG)
        g = Graph.from_connectivity(conn)
        v = conn.values[:, :, 0, 0].copy()
        np.fill_diagonal(v, 0.0)
        worst = max(worst, float(np.abs(g.weights - np.clip(v, 0, None)).max()))
        one_direction &= bool(((g.weights > 0) & (g.weights.T > 0)).sum() == 0)
    checks["r2_max_abs_diff"] = worst
    checks["r2_one_edge_per_pair"] = one_direction
    # I5: a delayed copy (x leads y by 10 ms) gives psi(x, y) > 0 with the expected slope
    rng = np.random.default_rng(7)
    sfreq, n = 100.0, 12_000
    x = rng.standard_normal(n + 1)
    y = x[:-1] + 0.5 * rng.standard_normal(n)
    pair = TimeSeries.from_array(np.stack([x[1:], y]), sfreq=sfreq, names=["x", "y"])
    conn = dirconn.psi(pair, bands=[BAND], segment_length=SEG)
    freqs, coh, contrib = spectra(pair)
    expected = np.abs(coh[0, 1, :-1]) * np.abs(coh[0, 1, 1:]) * np.sin(2 * np.pi * 0.01 * 0.5)
    checks["delayed_copy"] = {
        "psi_x_to_y": float(conn.values[0, 1, 0, 0]),
        "psi_y_to_x": float(conn.values[1, 0, 0, 0]),
        "per_bin_max_abs_diff_from_|C||C|sin(2*pi*tau*df)": float(
            np.abs(contrib[0, 1] - expected).max()
        ),
    }
    report["implementation"] = checks


def theory(report: dict) -> None:
    """Compute the expected psi of each true pair from the model of ``simulate``.

    The model has no sampling error.

    Hub ``x``: AR(2) at 10 Hz. Target ``y = (0.4 z^-1 X + E_y) / A_y`` with its own AR(2) at
    ``f_y``. White observation noise at 10 dB per node. Then
    ``arg S_xy(f) = 2 pi f tau + arg A_y(f)``: the phase slope is the delay plus the slope of the
    target's own AR(2) polynomial. ``smoothed`` averages the spectra over +-2 Hz, the full
    bandwidth of the multitaper estimate.
    """
    from dirconn.simulation import NodeDynamics

    fs = bench.SFREQ
    grid = np.linspace(-fs / 2, fs / 2, 20001)[1:]

    def poly(f, f0):
        a1, a2 = NodeDynamics(kind="oscillator", freq_hz=f0).ar_coefficients(fs)
        w = 2 * np.pi * np.asarray(f) / fs
        return 1 - a1 * np.exp(-1j * w) - a2 * np.exp(-2j * w)

    def spectra_at(f, f_y):
        ax, ay = poly(f, bench.FREQS[bench.HUB]), poly(f, f_y)
        h = 0.4 * np.exp(-2j * np.pi * np.asarray(f) / fs) / ay
        pxx = 1 / np.abs(ax) ** 2
        pyy = np.abs(h) ** 2 * pxx + 1 / np.abs(ay) ** 2
        return pxx, pyy, pxx * np.conj(h)

    freqs = np.arange(BAND[0], BAND[1] + 0.25, 0.5)
    out = {}
    for t in bench.TARGETS:
        pxx_g, pyy_g, _ = spectra_at(grid, bench.FREQS[t])
        nx_, ny_ = (
            pxx_g.mean() / 10 ** (bench.SNR_DB / 10),
            pyy_g.mean() / 10 ** (bench.SNR_DB / 10),
        )
        result = {}
        for name, half in (("raw", 0.0), ("smoothed", 2.0)):
            offsets = np.linspace(-half, half, 41) if half else np.array([0.0])
            pxx, pyy, sxy = (
                np.mean([spectra_at(freqs + o, bench.FREQS[t])[k] for o in offsets], axis=0)
                for k in range(3)
            )
            coh = sxy / np.sqrt((pxx + nx_) * (pyy + ny_))
            contrib = (np.conj(coh[:-1]) * coh[1:]).imag
            inside = (freqs[:-1] >= COUPLING[0]) & (freqs[1:] <= COUPLING[1])
            result[name] = {
                "psi_1_49": float(contrib.sum()),
                "psi_8_12": float(contrib[inside].sum()),
                "coh_10hz": float(np.abs(coh[np.argmin(np.abs(freqs - 10))])),
            }
        at10 = np.array([9.75, 10.25])
        delay = 2 * np.pi * 0.01 * 0.5
        ar = float(np.diff(np.angle(poly(at10, bench.FREQS[t])))[0])
        result["phase_step_at_10hz_rad"] = {"delay": delay, "target_ar2": ar, "sum": delay + ar}
        out[t] = result
    report["theory"] = out


def by_seed(report: dict) -> dict:
    """Compute psi, its 8-12 Hz split and the coherence at 10 Hz for every seed and target."""
    names = None
    rows = []
    curves = {t: [] for t in bench.TARGETS}
    cohs = {t: [] for t in bench.TARGETS}
    narrow = {t: [] for t in bench.TARGETS}
    freqs = None
    for seed in bench.SEEDS:
        data = bench._data(seed)
        conn = dirconn.psi(data, bands=[BAND], segment_length=SEG)
        exploratory = dirconn.psi(data, bands=[COUPLING], segment_length=SEG)
        names = list(conn.source)
        hub = names.index(bench.HUB)
        freqs, coh, contrib = spectra(data)
        inside = (freqs[:-1] >= COUPLING[0]) & (freqs[1:] <= COUPLING[1])
        for t in bench.TARGETS:
            j = names.index(t)
            total = float(conn.values[hub, j, 0, 0])
            c = contrib[hub, j]
            curves[t].append(c)
            cohs[t].append(np.abs(coh[hub, j]))
            narrow[t].append(float(exploratory.values[hub, j, 0, 0]))
            rows.append(
                {
                    "seed": seed,
                    "target": t,
                    "psi": total,
                    "in_8_12": float(c[inside].sum()),
                    "out_8_12": float(c[~inside].sum()),
                    "coh_10hz": float(np.abs(coh[hub, j, np.argmin(np.abs(freqs - 10.0))])),
                    "recovered": total > 0,
                }
            )
    report["rows"] = rows
    return {"freqs": freqs, "curves": curves, "cohs": cohs, "narrow": narrow}


def summaries(report: dict, series: dict) -> None:
    """Summarise psi by target and seed, with a normal approximation of the success rate."""
    rows = report["rows"]
    per_target = {}
    for t in bench.TARGETS:
        r = [x for x in rows if x["target"] == t]
        psi = np.array([x["psi"] for x in r])
        out = np.array([x["out_8_12"] for x in r])
        inside = np.array([x["in_8_12"] for x in r])
        per_target[t] = {
            "own_rhythm_hz": bench.FREQS[t],
            "recovered": int((psi > 0).sum()),
            "psi_median": float(np.median(psi)),
            "psi_min": float(psi.min()),
            "in_8_12_median": float(np.median(inside)),
            "in_8_12_positive": int((inside > 0).sum()),
            "out_8_12_median": float(np.median(out)),
            "out_8_12_sd": float(out.std(ddof=1)),
            "out_8_12_negative": int((out < 0).sum()),
            "coh_10hz_median": float(np.median([x["coh_10hz"] for x in r])),
            "exploratory_8_12_recovered": int((np.array(series["narrow"][t]) > 0).sum()),
        }
    report["per_target"] = per_target
    from scipy.stats import norm

    p_target = {}
    for t in bench.TARGETS:
        psi = np.array([x["psi"] for x in rows if x["target"] == t])
        p_target[t] = float(norm.cdf(psi.mean() / psi.std(ddof=1)))
    report["normal_approximation"] = {
        "p_positive_per_target": p_target,
        "p_seed_success_if_independent": float(np.prod(list(p_target.values()))),
    }
    seeds_ok = [all(x["recovered"] for x in rows if x["seed"] == s) for s in bench.SEEDS]
    report["seed_successes"] = int(sum(seeds_ok))
    report["failed_seeds"] = [s for s, ok in zip(bench.SEEDS, seeds_ok, strict=True) if not ok]
    report["exploratory_8_12_seed_successes"] = int(
        sum(all(series["narrow"][t][s] > 0 for t in bench.TARGETS) for s in bench.SEEDS)
    )


def figures(report: dict, series: dict) -> None:
    """Draw figures 1 to 4."""
    rows = report["rows"]
    failed = set(report["failed_seeds"])
    freqs = series["freqs"]
    mid = (freqs[:-1] + freqs[1:]) / 2

    # fig1: psi by target
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for k, t in enumerate(bench.TARGETS):
        r = [x for x in rows if x["target"] == t]
        y = np.array([x["psi"] for x in r])
        jitter = np.random.default_rng(k).uniform(-0.15, 0.15, size=y.size)
        colours = ["C3" if x["psi"] <= 0 else ("C1" if x["seed"] in failed else "0.4") for x in r]
        ax.scatter(k + jitter, y, c=colours, s=14)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4), [f"{t}\n({bench.FREQS[t]:g} Hz)" for t in bench.TARGETS])
    ax.set_ylabel("psi(hub -> target), 1-49 Hz")
    ax.set_title("psi of each true pair, 50 seeds (red: psi <= 0)")
    fig.savefig(HERE / "fig1_psi_by_target.png", dpi=110)

    # fig2: frequency-resolved examples
    examples = [
        (0, "pericalcarine-rh", "success"),
        (23, "pericalcarine-rh", "failure"),
        (39, "lingual-rh", "failure"),
        (23, "precuneus-rh", "success"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(14, 8), sharex=True, layout="constrained")
    for col, (seed, t, label) in enumerate(examples):
        c = series["curves"][t][seed]
        axes[0, col].plot(freqs, series["cohs"][t][seed], color="0.3")
        axes[0, col].set_title(f"seed {seed}, {t} ({label})")
        axes[1, col].bar(mid, c, width=0.45, color=np.where(c > 0, "C0", "C3"))
        axes[2, col].plot(mid, np.cumsum(c), color="0.2")
        axes[2, col].axhline(0, color="k", lw=0.6)
        for row in range(3):
            axes[row, col].axvspan(*COUPLING, color="C2", alpha=0.12)
    axes[0, 0].set_ylabel("|coherency|")
    axes[1, 0].set_ylabel("contribution per bin pair")
    axes[2, 0].set_ylabel("cumulative psi")
    for col in range(4):
        axes[2, col].set_xlabel("frequency (Hz)")
    fig.savefig(HERE / "fig2_frequency_resolved.png", dpi=100)

    # fig3: mean contribution per frequency and target
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    for k, t in enumerate(bench.TARGETS):
        curves = np.array(series["curves"][t])
        axes[0].plot(mid, curves.mean(axis=0), color=f"C{k}", label=t)
        axes[1].plot(mid, np.cumsum(curves, axis=1).mean(axis=0), color=f"C{k}")
    for ax in axes:
        ax.axvspan(*COUPLING, color="C2", alpha=0.12)
        ax.axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("mean contribution")
    axes[1].set_ylabel("mean cumulative psi")
    axes[1].set_xlabel("frequency (Hz)")
    axes[0].legend(fontsize="small")
    axes[0].set_title("Mean over 50 seeds; green: 8-12 Hz")
    fig.savefig(HERE / "fig3_mean_contribution.png", dpi=110)

    # fig4: inside vs outside 8-12 Hz
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for k, t in enumerate(bench.TARGETS):
        r = [x for x in rows if x["target"] == t]
        ax.scatter(
            [x["in_8_12"] for x in r], [x["out_8_12"] for x in r], s=14, color=f"C{k}", label=t
        )
    lim = np.array(ax.get_xlim())
    ax.plot(lim, -lim, color="k", lw=0.8, ls="--", label="psi = 0")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("contribution of 8-12 Hz")
    ax.set_ylabel("contribution of the rest of 1-49 Hz")
    ax.legend(fontsize="small")
    ax.set_title("Below the dashed line: psi <= 0")
    fig.savefig(HERE / "fig4_inside_vs_outside.png", dpi=110)
    plt.close("all")


def main() -> None:
    """Run the diagnostic and write report_data.json and the figures."""
    report: dict = {"benchmark": {"band": BAND, "segment_s": SEG, "seeds": "0-49"}}
    implementation_checks(report)
    theory(report)
    series = by_seed(report)
    summaries(report, series)
    figures(report, series)
    (HERE / "report_data.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
