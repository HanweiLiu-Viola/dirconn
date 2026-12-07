# 0006 — Segments instead of padding

Date: 2026-12-07. Status: accepted. Revisit when a method needs the gap between two records (a
filter that runs across records, for example) or when records of different channels must be joined.

## Question

The ds004998 analysis of dirconn 0.3.0 pools several recordings of one condition (runs and tasks of
a medication state) into one VAR fit. The hand-written analysis concatenated the recordings with 31
invalid zero samples after each one, so that no lag window of order up to 30 could span two
recordings. How should dirconn join records so that a model never connects the end of one record to
the start of the next?

## Decision

`TimeSeries` gets an optional `segments` array: a segment id for every valid sample, `-1` for every
invalid one, each id one contiguous run. `TimeSeries.concatenate` renumbers the segments of each
part after those of the parts before it and inserts nothing between the parts. The rules that
select data follow the segments:

- **VAR rows.** `mvar.row_mask(..., segments=...)` uses the row at time `t` only when
  `segments[t - p .. t]` are all equal, in addition to `predict[t]` and `valid[t - p .. t]`. Every
  path that builds VAR rows (`lagged_design`, `select_order`, cross-validation, the order stability
  check and the `n_obs` they report) goes through it; there is no second mask.
- **Whiteness check.** Two residuals are paired only when no seam, a change of segment between two
  touching valid samples, lies between them. Residuals of one record separated by invalid samples
  are still paired.
- **Block shuffling, event locks, the spectral range check.** Blocks, epochs and Welch runs stay
  inside one segment.
- **Time reversal** reverses the whole time axis, segments included.
- Methods without mask support refuse data with two segments in one trial.

## Why not padding

Padding works only for orders below its length, so the pad length becomes a hidden limit on the
model order, and the padded samples are data that are not data: they enter means, file sizes and
every array a user inspects. Segments say what is meant (these samples belong together, those do
not) and hold for any order.

## How the two compare

With a gap of 31 invalid samples and orders up to 30, the padded layout uses exactly the same
regression rows, in the same order, as the segment layout; a test pins this for orders 1, 3 and 30.
The fitted values then differ only by summation order: on 3000 + 2500 samples the largest relative
difference was 8.1e-15 for the BIC curve, 5.6e-13 for GC and 1.9e-12 for spectral GC (one value of
1e-4 off by 2e-16).

The whiteness check is where the two would part. The padded gap of 31 + p rows is longer than the
largest lag of the test (p + 10), so the hand-written analysis never paired residuals of two
recordings, but it did pair residuals across a gap inside one recording. Pairing within a record
and never across a seam reproduces that, and the p-values agree to 1e-9.

## Consequences

`segments` is the last field of `TimeSeries`, so positional construction is unchanged. Data without
segments behave as before: their segments are the runs of valid samples, their input hash and cache
files do not change. Joining records with different channels, or a filter applied across the join,
is not supported.
