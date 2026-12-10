# Post-hoc diagnostic: psi hub direction recovery (stage G3)

Date: 2026-12-10. Status: diagnostic only. The benchmark did not change.

## Result of the benchmark (unchanged)

| Check | Successes | Lower Clopper–Pearson 95 % limit | Criterion | Result |
|---|---|---|---|---|
| gc hub out-degree recovery | 50 / 50 | 0.929 | ≥ 0.8 | pass |
| psi hub direction recovery | 44 / 50 | 0.757 | ≥ 0.8 | **fail** |

The benchmark settings are those of ADR 0008, rule G3-12: band 1–49 Hz, 2 s segments, seeds 0–49,
success when all four true pairs have the edge from the hub to the target. This diagnostic does
not change them.

## Summary

1. **No implementation error was found.** psi agrees with an independent computation to
   5e-16. The frequency bins, the direction convention and the conversion rule R2 are correct
   (section A).
2. **The failures are a property of the simulated signals.** Each target has its own AR(2)
   oscillator. Below its resonance, the AR(2) polynomial adds a phase step of the opposite sign to
   the 10 ms delay. For the 30 Hz target, it cancels 94 % of the delay slope at 10 Hz. The
   expected psi of that pair is only 0.041; the seed-to-seed spread is about 0.03 (section B).
3. **The model predicts the measured values.** The expected psi of each pair (from the model,
   without sampling error) is within 10 % of the measured median (section B).
4. **The criterion was unlikely to pass with this design.** From the measured distributions,
   the chance that one seed succeeds is about 0.85, so about 43 of 50 seeds succeed on average.
   The chance of 46 or more successes is about 0.13 (section C).
5. **Broadband psi helps here; it does not dilute the estimate.** Most of psi comes from
   frequencies outside 8–12 Hz, near the resonance of each target. An exploratory 8–12 Hz band
   recovers fewer seeds (20 of 50; section E).

My first explanation, given before this analysis, was that noise outside the hub rhythm dilutes
psi. The data do not support it: see finding 5.

## A. Implementation checks (confirmed, no error)

| Check | Result |
|---|---|
| I1. psi = sum of the per-bin contributions `Im(conj(C(f)) C(f + df))` from dirconn's cross-spectra (seeds 0, 23, 39) | max \|difference\| = 0 |
| I2. psi from MNE `csd_array_multitaper` on the same 2 s segments (an independent code path) | max \|difference\| = 5.0e-16 |
| I3. Frequency bins | 1.0 to 49.0 Hz, 97 bins, resolution 0.5 Hz, ascending; equal to the MNE bins and to `bins_per_band` of the provenance |
| I4. R2 conversion (seeds 0–4) | graph weight = max(psi, 0) exactly; one edge at most for each pair |
| I5. Delayed copy (x leads y by 10 ms) | psi(x, y) = +2.40, psi(y, x) = −2.40; per-bin contribution = \|C\|\|C\| sin(2π · 10 ms · 0.5 Hz) within 0.021 |

## B. Why the far targets give small psi (signal-processing explanation)

In the simulation, a target is `y(t) = a1 y(t−1) + a2 y(t−2) + 0.4 x(t−1) + e(t)`. So the
cross-spectrum phase is `arg S_xy(f) = 2π f τ + arg A_y(f)`, with `A_y` the AR(2) polynomial of
the target. psi measures the slope of this phase. The delay adds a positive slope. Below the
resonance of the target, `arg A_y` decreases with frequency and subtracts from it.

Phase step per 0.5 Hz bin at 10 Hz (from the model):

| Target (own rhythm) | Delay | AR(2) of the target | Sum | Part of the delay that remains |
|---|---|---|---|---|
| precuneus-rh (15 Hz) | +0.0314 | −0.0110 | +0.0204 | 65 % |
| insula-rh (20 Hz) | +0.0314 | −0.0255 | +0.0059 | 19 % |
| lingual-rh (25 Hz) | +0.0314 | −0.0284 | +0.0030 | 10 % |
| pericalcarine-rh (30 Hz) | +0.0314 | −0.0294 | +0.0020 | 6 % |

The coherence at 10 Hz is high for every target (0.91 to 0.95). The coupling is visible. But the
phase hardly changes with frequency near 10 Hz, so psi is small.

Expected psi (model: AR(2) spectra, white noise at 10 dB, spectra averaged over ±2 Hz as the
multitaper bandwidth) against the measured values of 50 seeds:

| Target | Expected psi | Measured median | Measured minimum | Recovered |
|---|---|---|---|---|
| precuneus-rh | 0.836 | 0.862 | 0.737 | 50 / 50 |
| insula-rh | 0.257 | 0.269 | 0.169 | 50 / 50 |
| lingual-rh | 0.091 | 0.088 | −0.007 | 49 / 50 |
| pericalcarine-rh | 0.041 | 0.037 | −0.043 | 45 / 50 |

Figure 1 shows psi of each pair. Figure 3 shows the mean contribution of each frequency.

![psi by target](fig1_psi_by_target.png)

![mean contribution](fig3_mean_contribution.png)

## C. What the criterion could expect from this design

With a normal approximation of the measured psi of each target (mean / standard deviation), the
probability that psi > 0 is 1.00, 1.00, 0.986 and 0.866 for the four targets. If the targets are
independent, one seed succeeds with probability 0.854. Then the expected count is 42.7 of 50, and
the probability of 46 or more is 0.129. The measured 44 of 50 is a typical outcome.

The criterion needs a true success rate of about 0.92 or more to pass reliably. The design gives
about 0.85, because the 30 Hz target has an expected psi only about one standard deviation
above 0.

## D. Failed seeds

`in` is the contribution of 8–12 Hz; `out` is the contribution of the rest of 1–49 Hz;
`psi = in + out`. Bold: the pair with psi ≤ 0.

| Seed | precuneus-rh | insula-rh | lingual-rh | pericalcarine-rh | Failed pair: in / out | Coherence at 10 Hz (failed pair) |
|---|---|---|---|---|---|---|
| 23 | 0.737 | 0.180 | 0.098 | **−0.0045** | −0.0050 / +0.0005 | 0.921 |
| 26 | 0.818 | 0.234 | 0.168 | **−0.0243** | −0.0065 / −0.0178 | 0.918 |
| 30 | 0.784 | 0.347 | 0.097 | **−0.0043** | +0.0193 / −0.0236 | 0.903 |
| 35 | 0.932 | 0.327 | 0.059 | **−0.0428** | −0.0119 / −0.0309 | 0.914 |
| 39 | 0.821 | 0.188 | **−0.0070** | 0.092 | +0.0329 / −0.0399 | 0.938 |
| 42 | 0.857 | 0.284 | 0.088 | **−0.0163** | −0.0078 / −0.0085 | 0.919 |

Five of the six failures are the 30 Hz target, one is the 25 Hz target. In each failed pair, psi
is within about one seed-to-seed standard deviation of 0. Figure 2 shows two failures next to two
successes, by frequency.

![frequency-resolved examples](fig2_frequency_resolved.png)

![inside and outside 8-12 Hz](fig4_inside_vs_outside.png)

## E. Exploratory: psi in 8–12 Hz only

This section is exploratory. It does not replace the benchmark, and its result is not a criterion.

| Target | Recovered with 1–49 Hz (benchmark) | Recovered with 8–12 Hz (exploratory) |
|---|---|---|
| precuneus-rh | 50 / 50 | 50 / 50 |
| insula-rh | 50 / 50 | 45 / 50 |
| lingual-rh | 49 / 50 | 37 / 50 |
| pericalcarine-rh | 45 / 50 | 32 / 50 |
| all four pairs (seed success) | 44 / 50 | 20 / 50 |

A narrow band around the hub rhythm is worse here. It keeps the part of the spectrum where the
target's AR(2) cancels most of the delay slope, and it drops the frequencies near the target
resonance, where the phase slope is large.

## Separation of causes

| Possible cause | Status | Evidence |
|---|---|---|
| Error in the psi formula, the bin order or the band limits | Not found | A: I1–I3 |
| Wrong sign convention or wrong R2 mapping | Not found | A: I4, I5 |
| Noise outside the hub rhythm dilutes or cancels psi | Not supported | Section E, figure 3: the contributions outside 8–12 Hz are mostly positive and carry most of psi |
| The target's own AR(2) dynamics cancel the delay slope near the hub rhythm | Supported | Section B: model phase steps; expected psi matches the measured medians |
| Sampling variability around a small expected psi | Supported | Section C: expected 42.7 / 50 successes, P(≥ 46) = 0.13 |

## Reproduce

```
python validation/graph/psi_diagnostic/diagnose_psi.py
```

The script imports the benchmark settings from `tests/graph/test_fc_end_to_end.py` and writes
`report_data.json` and the figures next to itself. Run time on the development laptop: 17 s.
