# 0007 — Paired designs and the two-layer time reversal

Date: 2026-12-08. Status: accepted. Revisit when a design needs more than two conditions, another
rule for equal sample numbers or pairing across sessions, or when a third method supports time
reversal. The group level reads the design record and the sidecars' `Design` block since
dirconn 0.3.0; its own decisions are in [ADR 0009](0009-group-level.md).

## Question

The ds004998 analysis (MEG regions and STN LFP, off and on medication, several tasks and runs per
state) moves into `dirconn-bids`. Two parts of the hand-written analysis had no place in the
pipeline of dirconn 0.2:

1. **Pairing.** Per subject, the recordings of each medication state are concatenated, both states
   are cut to the same number of valid samples and fitted at one model order. How does the
   pipeline make two comparable analysis units out of a subject's recordings, and keep every
   decision findable in the derivatives?
2. **Time reversal of spectral GC.** The analysis contrasts spectral Granger causality with its
   value on the time-reversed data at every frequency. dirconn had time reversal only for gc, as
   the `TRGC` estimator, which fits and contrasts in one step.

The configuration side (`[design]`, `estimation.freqs`, `controls.time_reversal_methods`) is in
`docs/configuration.rst`; this record gives the reasons for the choices that shape the behaviour.

## Decision

### The design stage runs serially in the main process

*Context.* `n_keep` and the shared order of a subject depend on the recordings of both conditions,
and every task of either pooled unit needs them before it starts. The task executor runs each task
in a worker that sees one unit.

*Decision.* `dirconn.workflows.design.plan_design` runs after discovery and before the tasks are
planned, in the main process, group by group. A group is a subject's recordings that agree in every
entity except the condition entity and `combine_over`, and in data type. It prepares every member
into the existing prepared-series cache, checks that the members can be pooled, concatenates each
condition, computes `n_keep`, cuts both conditions and selects the orders. The result is one
`DesignPlan` per group, written to the design record, and one `PooledUnit` per condition, which
goes through the same task machinery as a recording. Only three places dispatch on the unit type:
the prepared series (members concatenated and cut again from the cache), the order selection
(the plan's) and the sidecar (its `Design` block).

*Consequences.* On a large dataset the design stage is serial; the tasks after it run in parallel
as before and read the cached members. A planning error happens outside the executor, so it is
counted as a failed task by the participant run (it leaves `crash-design-<plan label>.txt` and
gives exit code 1; with `execution.fail_fast` the run stops before any task). Without `[design]` nothing of
this runs and 0.2 units, file names and task keys are unchanged.

### Time reversal in two layers, in the controls task, with the forward fit redone

*Context.* For gc, `TRGC` fits gc on the data and on the reversed data and returns the net-flow
difference. For ssgc the same contrast is needed at every frequency, and the reversed fit is a
result worth keeping. The methods whose time reversal is wanted need not be estimated: a
configuration with `methods = ["dtf"]` still has its gc time reversal.

*Decision.* Time reversal is split into an estimation layer, `desc-<m>rev`, the method fitted on
`reverse_time(ts)`, and a contrast layer, `desc-<m>tr` (`desc-trgc` for gc), the array operation
`time_reversed_contrast(F, R) = (F - Fᵀ) - (R - Rᵀ)` per frequency. Both run in the controls task
of a unit, which fits the forward result `F` again instead of reading the method task's output.
`MethodInfo.supports_time_reversal` marks the methods for which the contrast is defined (directed,
real, not antisymmetric): gc and ssgc. The `TRGC` class stays as it was.

*Why redo F.* Tasks are independent: the method task may have failed, may run in another process
at the same time, or may not exist when `m` is not in `estimation.methods`. The same estimator on
the same data at the same order is deterministic, so the refitted `F` equals `desc-<m>` bit for bit
(tested on a fixed order and on a BIC-selected one).

*Consequences.*

- Each time-reversed method costs one fit more than before.
- The default output gains `desc-gcrev`. `desc-trgc` keeps its values bit for bit (the gc contrast
  equals `TRGC` on the same parameters), but its NetCDF provenance is now the contrast's: the gc
  fit's provenance with method `"trgc"` and a `time_reversed_contrast` step, without the
  `gc_forward` details of the `TRGC` class.
- The time reversal of every method `m` uses the options of `[estimation.<m>]`, so that `F` is the
  `desc-<m>` result; for gc, `TRGC` used its own defaults, and with the default configuration both
  are the same. A gc option that makes gc fail now makes the controls task fail too, since the
  controls task fits gc with it.
- `[estimation.<m>]` options may be given for a method that is only time-reversed (listed in
  `controls.time_reversal_methods` but not in `estimation.methods`).
- With a frequency-resolved contrast, `estimation.reduce` is limited to `mean` and `median`:
  `max` and `peak_freq` pick different frequencies for `i -> j` and `j -> i`, so the band values
  would not be antisymmetric while the sidecar says they are; other reductions are a
  configuration error.

### The reversed fit uses the order of the forward fit

*Context.* With an order criterion in `[estimation.<m>]`, the reversed fit would select its own
order. A contrast of fits at two orders compares two different models, and
`time_reversed_contrast` refuses two results with different model orders, so the controls task
would fail depending on the data.

*Decision.* `R` is always fitted at the model order of `F`, as `TRGC` does; `F` is unchanged.

*Consequences.* None for the default configuration, where both fits already use the order selected
once per unit. A data set was found (AIC selecting 3 on the record and 2 on its reversal) on which
the earlier behaviour failed; it is a test.

### Both conditions carry the selection of the condition with the larger order

*Context.* With `shared_order = "max"` both pooled units are fitted at the larger of the two orders
selected on each condition's cut data. Every result's provenance, and the diagnostics file, carries
one `OrderSelection` with its criterion curves.

*Decision.* The selection shown for both conditions is the one whose order equals the shared order;
when both conditions selected it, the first in `design.conditions`. The design record keeps each
condition's own `Order`, the `SharedOrder` and `SharedOrderSelectionFrom`, the condition whose
selection it is.

*Consequences.* In the other condition's provenance the criterion curves come from the other
condition's data, and the record says so. The alternative, each condition with its own selection,
would show a selected order that differs from the order the model was fitted with.

### The design record

*Context.* The decisions behind a pooled result (which recordings, how many samples before and
after the cut, which orders, why a subject was skipped) must be findable from the derivatives, not
only from the logs, and the group level needs to know that two results belong to one plan.

*Decision.* One record per subject and session, `sub-XX[/ses-YY]/sub-XX[_ses-YY]_design.json`,
`{"AnalysisHash", "DirconnVersion", "Excluded", "Plans"}`: `Excluded` the recordings of the
subject and session left out by `input.exclude` (`Label` and `Reason`, `[]` when none), and the
plans sorted by their `Label` (the group's entities and `datatype-<dt>`, for example
`sub-01_datatype-eeg`). It is a list because one subject
and session can hold several groups: several data types, or tasks that are not pooled. Skipped
plans are included with their reason. It is written with sorted keys, an indent of 2 and LF line
endings and has no time stamp, so the same plans give the same bytes on every platform. Every
result of a pooled unit has a sidecar `Design` block with `Conditions`, `Condition`, `Plan` (the
label), `File`, `Sha256` (of the record's bytes), `SharedOrder` and `NKeep`. The run directory's
`design.json` is a copy.

*Consequences.* A rerun with the same inputs leaves the same record. The group level must check a
result's `Design.Sha256` against the record before it uses the result (see the rerun rule below).

### Each condition has its own digest

*Context.* A task key is built from the unit's input digest, the analysis hash, the method and the
dirconn version. Both pooled units of a group depend on every recording of the group, since
`n_keep` and the shared order do. The first implementation gave both units the digest over all
recordings, so the off and on units had the same task keys, which collide in the executor, in the
crash file names and in the sidecars' `TaskKey`.

*Decision.* `PooledUnit.sha256 = sha256(condition + "\x1f" + the sha256 of every recording of the
group)`, conditions in design order, members in discovery order, dropped members included. The
task key formula is unchanged.

*Consequences.* A changed file in either condition redoes both units; the units of a group never
share a key; the keys of recordings (no design) are those of 0.2.

### A changed record reruns every pooled unit of the record

*Context.* A record holds every plan of a subject and session. When one plan changes (a file of a
task that is not pooled changed, for example), the record's bytes and so the `Design.Sha256` of
every result pointing at it change, while the task keys of the other plan stay the same. Skipping
those tasks as done would leave sidecars whose `Sha256` matches no record.

*Decision.* A task of a pooled unit counts as done only when its marker file carries the task key
and the unit's current `Design` block (the sidecar's `Design`, or `design` in the diagnostics file
when that is the marker). A plan that is now skipped while results of its pooled units exist logs a
warning naming them; outputs are never deleted.

*Consequences.* One record change reruns the whole subject and session. Results of a plan that is
skipped later stay in place with a stale `Design.Sha256`, which is how the group level can tell.

### Only subject and session filters with a design

*Context.* A task, acquisition or run filter changes which recordings are pooled, but the pooled
files have the same names (`task-pooled`) and the same record path. A partial run would silently
replace a pooled result by one on fewer recordings.

*Decision.* With `[design]`, `--task-id`, `--run-id` and the `task`, `acquisition` and `run` keys of
`--bids-filter-file` stop the command with exit code 2 before anything is written.

*Consequences.* Partial reruns of a design are possible by subject and session only. A recording is
left out with `input.exclude`, which is part of the analysis hash. For the same reason a per-method
`order` is refused with a design: both conditions are fitted at the shared order, and a sidecar must
not claim a `SharedOrder` the fit did not use. Methods without mask support are refused too: a
pooled series always carries a mask (the boundaries between its recordings and the samples after
the first `n_keep` valid ones), so they would fail on every pooled unit.

## Checks

- The gc contrast equals `TRGC` bit for bit; the refitted `F` equals the stored `desc-gc`, and the
  contrast of the stored `desc-gc` and `desc-gcrev` equals the stored `desc-trgc`.
- On a simulated pooled dataset, `desc-ssgc`, `desc-ssgcrev` and `desc-ssgctr` of both conditions
  equal a hand-written pipeline (concatenate, keep the first `n_keep` valid samples, BIC per
  condition, fit at the larger order) bit for bit, and the frequency axis equals
  `np.arange(1.0, 60.5, 0.5)`.
- ssgc contrast, 120 s at 256 Hz, order 3, fixed seed: with a known coupling the beta-band mean of
  `F[0, 1] / F[1, 0]` was 12238 and the contrast was at least 0.485 at all 119 frequencies; for a
  pure zero-lag mixture the beta-band mean contrast was 0.0056 of the beta-band mean of `F`, and the
  largest contrast 0.0378 of the largest `F`.

## Not done

- More than two conditions, other rules for equal sample numbers, pairing across sessions.
- Figures of the time-reversal results other than `desc-trgc` in the participant report.
- Not here: the group statistics and the group report read the design record and the `Design`
  block; they have their own record, [ADR 0009](0009-group-level.md).
