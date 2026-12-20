# Changelog

All notable changes to dirconn are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0 a minor version can change the API.

## [Unreleased]

### Added

- Graph metrics for undirected graphs: `local_efficiency` (graph and node level, the weighted
  definition of Wang et al. 2017, as BCT `efficiency_wei(local=True)`) and
  `participation_coefficient` (node level, for a partition given with `communities=`).
  `node_metrics_by_density` passes `communities=` to every density. `dirconn-graph` refuses
  `--node-metrics participation_coefficient` with exit code 2, because it cannot take a partition.
- `dirconn.stats.reliability`: test-retest agreement for independent subjects with repeated
  sessions. `icc_absolute` (single-measurement absolute agreement, ICC(A,1)), `bland_altman`,
  `paired_comparison`, `group_summary`, `connectivity_similarity` and `subject_session_values`.
  Bootstrap intervals resample subjects and keep each subject's sessions together.
- Structural connectivity figures in `dirconn.viz`: `structural_matrix` (a symmetric, non-negative
  weight array), `structural_connectome` (nodes at their coordinates with the strongest edges) and
  `structural_node_map` (one value per node; NaN is a cross). Scales follow decision record 0005.

## [0.3.0] - 2026-12-20

### Added

- The group level: `dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE` tests the participant
  results of a paired design across subjects. It reads `OUTPUT_DIR/dirconn` only (`BIDS_DIR` is
  neither read nor validated), takes one plan per subject from the design records, uses a result
  only when its `Design.Sha256` still matches the record, pools the node pairs of a region pair
  over hemispheres, tests each hypothesis with the Wilcoxon signed-rank test and corrects within
  each family. It writes the tables of `OUTPUT_DIR/dirconn/group`
  (`desc-<measure>_subjects.tsv`, `desc-<family>_values.tsv`, `desc-<family>_stats.tsv`,
  `desc-<matrix>_<test>_matrix.tsv`, `provenance.json`), the page `group.html` and the run
  directory `logs/group-run-<UTC time>-<pid>/`. `group/` is replaced whole on every run, so it
  always holds the output of one configuration; two group runs on one output directory at the same
  time are not supported. Besides `--config` only `--participant-label`, `--session-id` and `-v`
  are used; every other option warns that it is ignored, and `--reports-only` or
  `--boilerplate-only` with it exits 2. Exit code 2 covers every configuration or data problem and
  a file system error of the run's own files, 1 a report that could not be written. Documentation:
  section "The group level" of "Command line", section "Group results" of "Outputs", and decision
  record 0009.
- The `[group]` section of the configuration, with the `[[group.family]]` (region-to-region
  hypotheses, one hemisphere side each) and `[[group.matrix]]` (node-by-node panels) blocks:
  `conditions`, `exclude_nodes`, `condition_order_randomised` and `alpha`. The participant level
  drops the section before it validates the file, so one file serves both levels and neither the
  configuration hash nor the analysis hash changes. The measure grammar is `<desc>`,
  `<desc>:reverse` and `net(<desc>)`, a test is `zero:<c>` or `<a>-<b>`, and every name and label
  is a BIDS label, so the output file names are valid derivative names. A node of `exclude_nodes`
  or of a matrix that no result has, a measure that no subject has, and a participant output
  written with `output.long_table = false` stop the run with exit code 2.
- The group report `group.html`: one self-contained page (inline CSS and SVG, no script, no
  external resource except DOI links) with seven sections (summary, completeness, family results,
  paired values, matrices, methods, limitations), written by
  `dirconn.reports.group.build_group_report`. It is built from the files of `group/` and computes
  no statistic; `alpha` drives the stars and the counts only. It needs the `logs/group-run-*`
  directory of the run that wrote `group/` and refuses a configuration that belongs to another run
  (`dirconn.reports.group.GroupReportError`). Its figures are the new
  `dirconn.reports.figures.paired_svg` (the two conditions of one hypothesis, one line per
  subject, with `paired_points`) and `median_matrix_svg` (the median of a matrix panel as a
  source-by-target heat map, with a star on every cell below `alpha`).
- `dirconn.stats.signed_rank`: `signed_rank_test` (the Wilcoxon signed-rank test with pinned
  parameters, the rank-biserial correlation and the descriptive statistics; `exact` without zeros,
  ties and more than 50 values, else `asymptotic`; fewer than five values gives a count only)
  returning a `SignedRankResult`, and `adjust` (Benjamini-Hochberg, Holm, Bonferroni or none over
  one family).
- `dirconn.workflows.measures`, `group_config`, `group_inputs`, `group_stats` and `group`: the
  measure grammar, the `[group]` model (`load_group_config`, `group_config_hash`,
  `exclude_nodes_path`), the input collection (`collect_group_inputs`), the statistics
  (`subject_table`, `region_values`, `test_vector`, `family_stats`, `matrix_panels`,
  `read_exclusions`) and `run_group`.
- A synthetic paired-design BIDS dataset, `tests/fixtures/bids_design`, written by
  `tools/make_bids_fixture.py --design`, and an end-to-end test of the group level against a
  golden file; `tools/make_golden.py --level group` writes that golden file.
- Graph analysis, `dirconn.graph` (`pip install dirconn[graph]`): a `Graph` from a `Connectivity`
  result (`Graph.from_connectivity`, explicit conversion rules) or from a matrix file
  (`dirconn.io.connectome.read_connectome`, for example the CSV of MRtrix3 `tck2connectome`);
  `threshold`, graph-level and node-level metrics (`graph_metrics`, `node_metrics`,
  `node_metrics_by_density`) with one formula key per output (`metric_definition`); a
  degree-preserving null model (`null_replicate`) and `graph_test`, one test per metric and density
  with an FDR correction over all of them and the AUC as a descriptive value. The Type I calibration
  is in `docs/graph_validation.md`; the decisions are in ADR 0008.
- The `dirconn-graph` command: reads one matrix, tests it and writes four files
  (`_metrics.tsv`, `_nodes.tsv`, `_null.nc`, `_metrics.json`) to the derivatives dataset; the
  sidecar is written last, with the SHA-256 of the inputs and outputs and the software versions.
  `--seed`, `--metrics`, `--participant-label`, `--datatype` and `-o` are required.
- `dirconn.viz.plot_null`, tutorial 19 (graph metrics of a structural network), the page
  "Structural connectomes from Neurodesk", and the `graph` extra in the Docker image (networkx
  3.6.1).
- The `acq` entity: recordings that differ only in `acq-` (for example `acq-MedOff` and
  `acq-MedOn`) are separate units, derivative file names carry `acq-` between `task-` and `run-`,
  and the filter file accepts an `acquisition` key. Units without `acq` keep their file names.
- `input.exclude`: `[[input.exclude]]` tables list recordings to leave out, each with every entity
  of the recording and a `reason`. An entry must match exactly one recording of the dataset, before
  `--participant-label` and the other filters; the excluded recordings and their reasons are written
  to the run provenance, and a non-empty list is part of the analysis hash.
- Sample selection by annotations, at the sensor and the region level: `prepare.keep_annotations`
  (for example `["rest"]`) and `prepare.bad_annotations` (default `["BAD"]`), with case-sensitive
  prefixes. An annotation covers the samples from `floor((onset - first_time) * sfreq)` to
  `ceil((onset - first_time + duration) * sfreq)`. `write_roi_bids(..., annotations=...)` stores
  annotations in region-level files and `read_bids(..., annotations=AnnotationSelection(...))` applies
  them (`dirconn.io.annotations`).
- Cleaning steps in `prepare`: robust z-score spike rejection (`reject_robust_z`,
  `reject_pad_seconds`), removal of short valid runs (`min_valid_run_seconds`), then a crop to the
  span from the first to the last valid sample. They run when one of them or `keep_annotations` is
  set, and need `bad_segments = "mask"` and continuous data. A recording with no valid sample left
  fails its task with `NoValidSamplesError`; the other recordings run on.
- `TimeSeries.segments`, `TimeSeries.effective_segments()` and `TimeSeries.concatenate`: records
  joined end to end keep their segments, and no VAR lag window, whiteness-check pair, shuffled
  block, epoch or Welch run spans two segments (decision record 0006). `mvar.row_mask` and
  `lagged_design` take `segments=`, `residual_whiteness_check` takes `seams=`, and the
  `block_shuffle_blocks` history entry counts `n_segments` and `n_segments_without_block`.
  `bootstrap` carries the segments with its blocks and trials. `contrast_test` refuses data with
  segments, and so does `TrialShuffle` when the data has a mask or a trial of two segments
  (`ValueError`).
- `[design]`: paired conditions within a subject (decision record 0007). The recordings of a
  subject are split into two conditions by `condition_entity` (for example `acq` with
  `conditions = ["MedOff", "MedOn"]`); the recordings of a condition are concatenated over
  `combine_over` into one pooled unit (`sub-01_task-pooled_acq-MedOff_desc-...`), both conditions
  are cut to their first `n_keep` valid samples (`match_samples = "first"`, `n_keep` the smaller
  count), and both are fitted at the larger of the orders selected on each (`shared_order = "max"`).
  Groups with a missing condition, incompatible recordings (sampling rate, nodes, `channels.tsv`
  units and types, epoched data) or less than `min_valid_seconds` are skipped with the reason;
  recordings outside the design are not analysed and are listed in `provenance.json` under
  `design`. The whole section is part of the analysis hash. Without it nothing changes.
- The design record `sub-XX[/ses-YY]/sub-XX[_ses-YY]_design.json`: `AnalysisHash`,
  `DirconnVersion`, `Excluded` (the `input.exclude` entries of the subject and session, with `Label`
  and `Reason`) and the `Plans` of the subject and session sorted by `Label`, each with its
  members, dropped recordings, valid samples (and seconds) before and after the cut, the orders,
  `n_keep`, the shared order and the reason a plan was skipped; byte for byte the same for the same
  plans. A copy goes to `logs/run-*/design.json`.
- `provenance.json` gains `design.units`: each pooled unit's `Label`, `Plan`, `Sha256` and
  `Members` (the recordings it concatenates). The participant report uses it for the overview
  rows of pooled units; a failed design plan appears in the Errors table as `design failed`
  (status `FAIL`, also after a `fail_fast` stop before any task) and a skipped one as
  `design skipped` with its reason (`WARN`); the methods text of a `[design]` run describes the
  pooling, the cut to `n_keep` and the shared order instead of per-recording orders, states
  `estimation.freqs` when set, and has a sentence on the time-reversed contrast of every method in
  `controls.time_reversal_methods`.
- Sidecar keys: `NodeRegions` and `NodeHemispheres` on every result; `Design` (`Conditions`,
  `Condition`, `Plan`, `File`, `Sha256` of the design record, `SharedOrder`, `NKeep`) on the results
  of a pooled unit, whose diagnostics file records the same block as `design`.
- `estimation.freqs`: an explicit frequency grid `{start, stop, step}`,
  `np.arange(start, stop + step / 2, step)` clamped to `stop`, passed to the estimators with a
  `freqs` option (`dtf`, `pdc`, `gpdc`, `rpdc`, `ssgc`, `adtf`, `tpdc`, `wdtf`). `stop` must be a
  whole number of steps from `start` and at most the Nyquist frequency, and the bands must lie
  within the grid.
- `controls.time_reversal_methods` (default `["gc"]`, also `"ssgc"`): for each method `m` the
  controls task writes `desc-<m>rev`, `m` fitted on the time-reversed record at the order of the
  forward fit, and `desc-<m>tr` (`desc-trgc` for gc), the contrast `(F - Fᵀ) - (R - Rᵀ)` per
  frequency, signed and antisymmetric. A method may be listed without being in
  `estimation.methods`.
- `dirconn.methods.time_reversal.time_reversed_contrast(forward, backward)`, `contrast_desc` and
  `reversed_desc` (not in the top-level namespace), and `MethodInfo.supports_time_reversal`, true
  for `GC` and `SSGC`; `method_info("ssgctr")` describes the contrast.
- `TimeSeries.with_valid(valid)`: marks more samples invalid and renumbers the segments.

### Changed

- The default output gains `desc-gcrev` (gc on the time-reversed record) next to `desc-trgc`.
  `desc-trgc` is now computed through the two layers above; its values are bit for bit those of
  0.2, but its NetCDF provenance is that of the gc fit with method `"trgc"` and a
  `time_reversed_contrast` step, without the `gc_forward` details of the `TRGC` class.
- The sidecar `Description` of a directed antisymmetric result (`trgc`, the other `<m>tr`
  contrasts, `psi`) says that `values[i, j]` is the net flow from `NodeLabels[i]` to
  `NodeLabels[j]` (`values[j, i] = -values[i, j]`), instead of the influence of one on the other.
  For `imcoh`, which is antisymmetric but undirected, it says that the values are signed and that
  the sign does not give a direction.
- The time reversal of gc uses the options of `[estimation.gc]` (it used the `TRGC` defaults;
  with the default configuration both are the same). A gc option that makes gc fail now makes the
  controls task fail too.
- `[estimation.<m>]` options are accepted for a method in `controls.time_reversal_methods` (with
  `controls.time_reversal` on) that is not in `estimation.methods`, and options for a name that is
  not a method are refused.
- With `ssgc` in `controls.time_reversal_methods`, `estimation.reduce` must be `"mean"` or
  `"median"`: `"max"` and `"peak_freq"` would not keep the contrast's band values antisymmetric.
- The default analysis hash changes (`estimation.freqs` and `controls.time_reversal_methods` are
  new keys), and so does the configuration hash of every configuration (`design` too). Task keys
  therefore change and every task of an existing output directory runs again; its stored
  `dirconn.toml` still passes the configuration check.
- With `[design]`: an `order` in `[estimation.<m>]` is refused (both conditions use the shared
  order), and so is a method without mask support (`imcoh`, `mtgc`, `psi`, `te`, `pcmci`, `adtf`,
  `tpdc`, `wdtf`) in `estimation.methods` or `controls.time_reversal_methods`, since a pooled series
  always carries a mask; `--task-id`, `--run-id` and the `task`, `acquisition` and `run` keys of the filter file
  stop the command with exit code 2; a group that cannot be read or planned counts as a failed
  task (exit code 1, `crash-design-<plan label>.txt`), and with `execution.fail_fast` the run stops
  before any task; a change of a design record runs every pooled unit of that subject and session
  again.
- Sensor-level recordings read by `dirconn-bids` mark bad annotations with the interval rule above
  instead of MNE's `reject_by_annotation`, which rounds both ends and matches `bad` in any case. A
  bad interval whose ends are not on the sample grid can mask one more sample at each end, and
  lowercase `bad...` annotations are no longer matched by default: set
  `bad_annotations = ["BAD", "bad"]` to keep them. `TimeSeries.from_mne(..., bad_annotations=...)` and
  `read_bids(..., bad_annotations=...)` keep the MNE behaviour.
- Region-level files are now read with their annotations too: `dirconn-bids` masks the samples under
  `BAD` annotations stored in a region-level FIF file (0.2.0 ignored them; files written by
  `write_roi_bids` before this release carry none). Set `bad_annotations = []` to keep them.
- The z-score of `prepare` sets invalid samples to 0 (they were rescaled with the valid ones), and a
  single-trial record uses the mean and standard deviation of all its valid samples per channel in
  the form `x[:, valid].mean(axis=1)`; the history entry says `"scope": "recording"`. Estimates do not
  change: no method reads invalid samples.
- The participant level ignores a top-level `[group]` table instead of refusing it as an unknown
  section; `dirconn-bids validate-config FILE` checks such a table for the group level and prints a
  second line `OK group <group configuration hash>`.
- The lower bound of SciPy is now `scipy>=1.15` (it was `scipy>=1.10`): the group level calls
  `scipy.stats.wilcoxon(method="asymptotic")`, which exists only from SciPy 1.15. The supported
  Python versions do not change.

### Fixed

- `dirconn.io.derivatives.read_edges` reads the `source`, `target` and `band` columns as text, so a
  node named `NA`, `None` or `1` keeps its name. Before, pandas inferred the column type: such a
  label came back as a missing value or as a number. Only `n/a` is read as a missing value now, in
  every column, which is what dirconn writes: a foreign table with an empty or `NaN` cell in
  `value`, `p`, `p_adj` or `time` gives a column of text there instead of floats.

## [0.2.1] - 2026-12-07

### Fixed

- The `_edges.tsv` tables of 0.2.0 held the absolute value of every result, so signed measures lost
  their sign: `trgc`, `psi` and `imcoh` (antisymmetric, `value(j, i) = -value(i, j)`), `pcmci`
  (partial correlations), and the pairwise and conditional modes of `te`, whose estimates can be
  slightly negative. The documentation said only complex values become magnitudes; real values
  now keep their sign, and the sidecar records `Signed` and `Antisymmetric`. Tables written by 0.2.0
  need a new participant run (`--reports-only` rebuilds the reports, not the tables).
- `dirconn.io.derivatives.read_edges` reads values back exactly as written. With pandas before 3.1
  the default parser could miss a value by about 1e-16.
- The participant report draws signed results with a diverging colour map centred at zero; the net
  direction of an antisymmetric measure is its value (0.2.0 drew `value(i to j) - value(j to i)`,
  which is zero for the absolute values it read, and would be twice the value for signed
  values); pairs and significant rows are ranked by `|value|`.

## [0.2.0] - 2026-11-30

### Added

- `dirconn-bids`, a command line following the BIDS App convention, at the participant level:
  `dirconn-bids BIDS_DIR OUTPUT_DIR participant [options]` reads the region-level (or sensor-level)
  recordings of a BIDS dataset, prepares them, estimates directed connectivity with the configured
  methods, tests it, runs the controls and writes a derivatives dataset. Entity filters
  (`--participant-label`, `--session-id`, `--task-id`, `--run-id`) and `--bids-filter-file`, which
  is intersected with them; `--config` and `--set KEY=VALUE` overrides; `--work-dir`, `--nprocs`,
  `--omp-nthreads`, `--mem-mb`; optional `bids-validator`; the subcommands `validate-config` and
  `list-methods`. Exit codes 0 (done), 1 (a task failed, the other outputs kept), 2 (the run did
  not start: invalid arguments, configuration, inputs or output location, missing extra; or it
  stopped on a file system error in its own files) and 3 (BIDS validation failed). The group level arrives in 0.3.0.
  Documentation pages "Command line", "Pipeline configuration" and "Outputs".
- The participant report. After every participant run `dirconn-bids` writes `sub-XX.html` for each
  subject of the run: one self-contained page (inline CSS and SVG, no script, no external resource
  except DOI links) with eight sections (summary, input, diagnostics, connectivity, controls,
  statistics, methods, errors). It is built from the derivatives on disk (`dirconn.reports`), computes
  nothing, and every figure and table is also a reportlet file (`figures/<label>_desc-<desc>_<name>.json`
  and `.svg`). Each reportlet has a status (`pass`, `warn`, `fail`, `info`) from rules of thumb that are
  not calibrated; time-resolved results on continuous recordings are shown as not tested. A report that
  cannot be written leaves `crash-report-<subject>.txt` and gives exit code 1; the results are never
  touched. Documentation page "The participant report" and decision record 0004.
- The methods boilerplate and the references: `logs/CITATION.{html,md,tex,bib}`, written after every
  participant run from the configuration, the selected model orders, the parameters of the results and
  the tests and controls that ran. Every method now lists its references in `MethodInfo.citations`
  (keys of `dirconn/reports/_data/references.json`, taken from Crossref).
- `dirconn-bids --reports-only` rebuilds the reports and the boilerplate, and `--boilerplate-only` the
  boilerplate, from an existing output dataset without the BIDS input or the configuration and
  without computing anything.
- The Docker image has `dirconn-bids` as its entrypoint; inside it `provenance.json` and the dataset
  description record the image tag and revision (`DIRCONN_IMAGE_TAG`, `DIRCONN_BUILD_REVISION`).
- Tutorial 18: the participant report read through the files it is made from, the statuses, a failed
  method, and `--reports-only` and `--boilerplate-only`.
- Tutorial 17: a simulated network with a known truth written as a BIDS dataset, eight directed
  methods run on it with one `dirconn-bids` command and a TOML configuration, and the outputs read
  back (edge tables against the truth, diagnostics, run provenance).
- `dirconn.workflows`: the pipeline behind the command. A typed TOML configuration (pydantic,
  frozen and strict about unknown keys; `load_config`, `apply_overrides`, `dump_config`,
  `config_hash`, `analysis_hash`, a commented built-in default; `"null"` turns nullable options
  off; control methods such as `trgc` are refused in `estimation.methods`, and so is the analytic
  test with a frequency-resolved method), discovery of the BIDS inputs with content hashes, and pure steps for preparation (mask
  padding, resampling that guards the filter support around invalid samples and cuts the filter
  transients at the record edges, moving `tmin`, so clean records stay unmasked; z-score, event lock),
  diagnostics, estimation with band reduction and excluded frequencies, significance tests with
  multiple-comparison correction, and the time-reversal control.
- An idempotent task executor: one task per recording and method plus one controls task per
  recording; a task whose result carries its key (input content, analysis hash, method, dirconn
  version) is skipped, so runs can be repeated and resumed; a failing task leaves a crash file and
  does not stop the others. Every run gets its own directory `logs/run-<UTC time>-<pid>/` with the
  log, `progress.jsonl`, crash files, `provenance.json` (command, times, machine, versions, image,
  git revision, input hashes, configuration hashes, resources, task counts),
  `environment-lock.txt` and its effective configuration. A run whose analysis or input
  configuration differs from the one an output dataset was created with is refused. Prepared
  records are cached in the work directory.
- The dirconn derivatives layout, version 1 (`dirconn.io.derivatives`, decision record 0003): per
  result a NetCDF file, a long `_edges.tsv` table with p-values and decisions (header only for
  time-resolved results) and a JSON sidecar (measure, direction, parameters, nodes and their kinds,
  sampling rate, bands, sources, statistics, task key, versions), written last and atomically as
  the mark of a complete result.
- `dirconn.methods.registry`: `REGISTRY`, `get_estimator` and `list_methods`, the fifteen shipped
  estimators by name.
- `dirconn.diagnostics.spectral_range`: `spectral_dynamic_range` and `spectral_range_check`, the
  power ratio between the analysed bands per channel, which flags records on which a VAR fit is
  ill-conditioned. The default Welch segment is capped at the longest run of valid samples, so
  short epochs are used whole.
- `BlockShuffle` supports masked data: blocks are cut inside every run of valid samples, `predict`
  travels with them, and the numbers of blocks kept are recorded in the history. `TRGC` supports
  masks (`reverse_time` reverses them with the samples). In the pipeline, `statistics.surrogate =
  "auto"` picks block shuffling for continuous records and trial shuffling for epoched ones.
- `TimeSeries.from_mne(..., bad_annotations="mask")` and `read_bids(..., bad_annotations="mask")`
  make the samples under `BAD_` annotations invalid (with `nan="mask"`, `Raw` only); the default
  `"ignore"` keeps the earlier behaviour. The pipeline's sensor-level reader uses `"mask"`, and
  `"ignore"` with `prepare.bad_segments = "ignore"`, so the recorded samples enter the estimate.
- `tests/fixtures/bids_tiny`, a tiny synthetic BIDS dataset (five region-level units and one raw
  BrainVision recording, generated by `tools/make_bids_fixture.py`), and a numerical golden
  regression of the pipeline on it (`tools/make_golden.py`).
- `GC(method="state_space")`: Granger causality from the state-space (innovations) form of the VAR
  model (Barnett and Seth 2015). Only the model of all channels is fitted; every reduced model,
  conditional or pairwise, follows from it exactly through one discrete algebraic Riccati equation.
  The refit of a reduced VAR at the same order is biased at short orders because the reduced
  process is VARMA (in a three-oscillator chain about +60 % for one link at the true order 3); the
  state-space value at order 3 agrees with the refit at order 60. The method is recorded in the
  provenance (`details["method"]`); it needs a stable fit and raises when the stationarity check
  fails. The default stays `method="refit"`; `analytic_gc_test` accepts only the refit.
- `SSGC` and `ssgc()`: conditional (or pairwise) spectral Granger causality from the same
  state-space form, `(source, target, freq)`. A parametric alternative to `MTGC` that conditions
  on the other channels and works on short data; its mean over frequency is the time-domain value.
- `dirconn.methods.statespace`: `var_to_state_space`, `reduced_model`, `state_space_gc` and
  `spectral_state_space_gc` for VAR coefficients known in advance.
- Per-sample masks on `TimeSeries`: `valid` (gaps and bad segments) and `predict` (the samples that
  contribute a regression row, for example bursts). A VAR row at time `t` is used only when
  `predict[t]` and `valid[t - p .. t]` are all true; order selection, cross-validation, the
  residual whiteness check, the sampling check and the provenance (`n_obs`, `details["masks"]`,
  an input hash that covers the masks) follow the selected rows. `GC`, `DTF`, `PDC`, `GPDC` and
  `RPDC` support masks (`MethodInfo.supports_mask`); every other estimator raises on masked data.
- `TimeSeries.from_array(..., nan="mask")`, `TimeSeries.from_mne(..., nan="mask")` and
  `read_bids(..., nan="mask")` read NaN gaps as invalid samples; `write_roi_bids` writes invalid
  samples as NaN.
- `TrialShuffle`, `bootstrap` and `contrast_test` carry the masks with the trials or blocks; the
  surrogates that move samples within a trial raise on masked data.
- `TimeSeries.lock(events, tmin, tmax)` cuts epochs around events and drops locks that cross the
  record's edges or contain invalid samples; `TimeSeries.control_locks(eligible, n, tmin, tmax,
  seed=...)` draws matched control locks. Both are recorded in `TimeSeries.history`, which every
  estimator copies into the provenance (`preprocessing["data_history"]`).
- Documentation page "Gaps, selected samples and event locks".
- `dirconn.io.netcdf.write_connectivity` and `read_connectivity` (behind `Connectivity.to_netcdf` and
  `Connectivity.from_netcdf`), and `dirconn.io.mne.timeseries_from_mne` (behind
  `TimeSeries.from_mne`).
- `dirconn.io.simulation_bids`: `write_simulation_bids`, `read_simulation_bids` and
  `SimulationRecord` in a module of their own; `dirconn.io.bids` still provides them.
- `dirconn.viz.plot(conn, kind=...)`, the dispatcher behind `Connectivity.plot`, and
  `dirconn.viz.PLOT_KINDS`.
- `dirconn.viz.connectivity_grids`: several results side by side on one shared colour bar, one
  short title per panel (`names`, by default the name of each measure; panels that would get the
  same name also name the slice that sets them apart, `"DTF, 21.5 Hz"` and `"DTF, beta band"`), up
  to three panels per row (`ncols`), the slice and grid options of `connectivity_grid` for all
  panels and one `significance` entry per result. Results share a bar only when their theoretical
  ranges are the same and finite (DTF and PDC: 0 to 1), or when they are the same measure with the
  same derivation; any other combination (GC and rPDC, both 0 to inf; GC and TE) raises a
  `ValueError`.
- New `connectivity_grid` parameters, also taken by `Connectivity.plot`: `annotate` (the value in
  each cell; `"auto"` up to 6 nodes), `significance` (a boolean mask, or a test result whose FDR-BH
  mask at its own `alpha` is used and named in the legend; the slice drawn is taken from the mask
  of the whole tested result and not corrected again, and with `band=` a mask over the whole
  spectrum is refused), `significance_style` (`"auto"`, `"star"`, `"dot"`, `"fade"` or `"none"`),
  `groups` (the group of every node, given by the user: rows and columns are reordered so each
  group is contiguous, with boundary lines, colour strips and a legend), `groups_title`,
  `group_colours` (by default the Yeo-7 colours when every group is a Yeo-7 network, else the
  Okabe-Ito palette), `title`, `label` (replaces the colour-bar label) and `vmax="p95"` (the 95th
  percentile of the drawn values, with an arrow on the colour bar).
- `connectivity_grids(..., figsize=)`: the figure size in inches; by default 3.4 in per column
  plus 1.6 in by 3.2 in per row plus 0.8 in, and 0.8 in per column plus 1.0 in wider with
  `groups=` (for the strips and the group legend).
- `truth_comparison` passes its other keyword arguments to `connectivity_grid` for the estimate
  panel (`significance`, `annotate`, `vmax`, `groups`, ...); with `groups` both panels are reordered
  and marked in the same colours.
- Decision record 0005 on the heatmap rules.
- `import-linter` in CI (`lint-imports`) checks the dependency direction between the subpackages.
- Decision record 0002 on the package layout.
- The leakage controls, a benchmark add-on (issue #9): how often time-reversed GC, imaginary
  coherence and the phase slope index remove the leakage false positives of conditional GC, and
  how often they add their own. Four more neighbour scenarios (`leakage_adjacent_temporal_lh`,
  `leakage_adjacent_cingulate_lh`, `leakage_adjacent_orbitofrontal_rh`,
  `leakage_adjacent_cingulate_rh`); the protocols `leakage_adjacent_controls` (five geometries, 50
  seeds) and `leakage_pairs_controls` (150 region pairs) with their results; in
  `dirconn.diagnostics.leakage`, `pairs_controls_report` and `adjacent_controls_report` (each
  estimator against the reference on the same simulations) with `adjacent_roles` and
  `is_pair_measure`; `dirconn.stats.counts.wilson_interval`, `dirconn.stats.counts.mcnemar_exact`
  and `dirconn.stats.correction.holm`. The benchmark report has a section for each add-on, and the
  conclusions items 25 to 31. `tools/pick_regions.py leakage` prints the far, quiet region of every
  pair, and `tools/make_leakage_pairs_protocol.py` takes `--name` (a preset) and `--n`,
  `--estimators` and `--budget-hours`; its default output is unchanged.

### Changed

- Pipeline speed: a criterion (`estimation.order = "bic"`, ...) selects the VAR order once per
  recording, and every method with an order, TRGC and the surrogate fits use it (before, each
  method and each surrogate selected again); the tests of all bands share their surrogates,
  so each surrogate is fitted once instead of once per band. The null distribution no longer
  includes the variability of the order selection. New `dirconn.stats.surrogate_test.surrogate_tests`
  and `dirconn.stats.significance.significance_tests` (several reductions, one set of fits).
- Pipeline defaults for the options the library leaves open: `segment_length = 2.0` s for
  mtgc, imcoh and psi on continuous records, `window` 2.0 s (continuous) or 0.5 s (epoched)
  for wdtf; psi takes `estimation.bands` (its tasks failed before).
- The edge table of a time-resolved result (adtf, tpdc, wdtf) has one row per pair, band and
  time point with a `time` column, and keeps the test (before: header only, the test was
  lost). On a continuous record the default block shuffling fits the observed value on blocks,
  which have no time points of the result, so a time-resolved result is not tested there
  (`StatisticsNote` in the sidecar; this also saves its surrogate fits); epoched records are
  tested per time point with trial shuffling.
- `pcmci` and multivariate `te` are tested with their own p-values (PCMCI's MCI test, TE's
  permutation tests; test `"builtin"` in the sidecar) instead of surrogates around the whole
  method. Pairwise and conditional `te` have no test of their own and keep the surrogate test.
- The version is `0.2.0.devN` until the 0.2.0 release; it is part of the pipeline's task keys, of
  the prepared-data cache key and of the `DirconnVersion` of every result. A change to what a
  pipeline step computes bumps `N` (`0.2.0.dev1` for the edge cropping in resampling,
  `0.2.0.dev2` for the shared order selection and surrogates), so results
  and caches written before are recomputed instead of reused.
- `MethodInfo` gains `report_kind` (`"matrix"`, `"spectrum"`, `"time_frequency"` or `"control"`, how
  a report draws the result) and `citations` (bibliography keys); both have defaults, so existing
  estimators keep working.
- New extra `app` (pydantic, joblib and, on Python 3.10, tomli) for the command line and
  `dirconn.workflows`; `all` includes it. Without it `dirconn-bids --version`, `--help` and
  `list-methods` still work. `lint-imports` gains two contracts: the library does not import
  `dirconn.workflows` or `dirconn.cli`, and `dirconn.workflows` does not import `simulation`,
  `validation`, `viz` or `cli`.
- The `app` extra also installs `jinja2` and `matplotlib`, which the report needs; the `dev` extra
  gains `jinja2`, `html5lib`, `matplotlib` and `hatchling` (the build backend, so that a test can
  build the wheel offline). `lint-imports` gains a contract: `dirconn.reports` does not import
  `cli`, `simulation` or `validation`. New pytest markers `docker` and `wheel` (both off by
  default) select the tests that need a Docker image or install the wheel into a clean environment.
- The package is organised in eight subpackages: `dirconn.data`, `dirconn.io`, `dirconn.methods`,
  `dirconn.stats`, `dirconn.diagnostics`, `dirconn.simulation`, `dirconn.validation` and
  `dirconn.viz`. `dirconn.__all__` is unchanged; everything importable from `dirconn` stays there.
- The old top-level module paths (`dirconn.granger`, `dirconn.bids`, `dirconn.plotting`, ... 47 in
  all) are deprecated: they still work, emit a `DeprecationWarning` that names the new module, and
  are removed in dirconn 0.4.0. `dirconn.simulation`, `dirconn.validation` and `dirconn.viz` are
  packages now; the names of the former `dirconn.validation` module moved to
  `dirconn.validation.method_validation` and are forwarded with the same warning.
  `dirconn.datasets` stays available without a warning.
- Every public name of an old module stays reachable through its old path, attribute access
  (`import dirconn; dirconn.mvar.fit_var`) included. Private helpers that moved to another module
  (`dirconn.plotting._select`, `dirconn.simulation._pink_noise`, `dirconn.viz._yeo_table`,
  `dirconn.timeseries._channel_index`, ...) are reachable only at their new homes (for example
  `dirconn.viz.matrices._select`).
- Repository directories: `scripts/` is now `tools/`, `protocols/` is now `validation/protocols/`,
  and `benchmark_results/` is now `validation/results/`. `tests/` mirrors the subpackages.
- `connectivity_grid` chooses its colour map by the value type of the measure: `Reds` from 0 for a
  measure that cannot be negative (was `Blues`), and `RdBu_r` centred on 0 for a measure whose
  theoretical range includes negative values (imcoh, PSI, PCMCI, TRGC, TE), also when every drawn
  value is positive. Before, the scale became diverging as soon as one drawn value was negative;
  that rule now applies only to a result without a known range (a truth, a hand-made result, or
  one derived as described next), and values below zero by less than 1e-9 times the largest
  magnitude count as zero.
- The colour range of `connectivity_grid` is the theoretical range of the measure when it is
  finite at both ends (DTF, PDC, gPDC, ADTF, TPDC and WDTF: 0 to 1; imcoh and PCMCI: -1 to 1), so
  figures of the same measure share one scale; an unbounded measure (GC, MTGC, rPDC, ...) keeps the
  range from the data. The theoretical range is used only when every step of the result's history
  after the fit keeps it (a band or time reduction by mean, median, max or min, `abs`, ...); after a
  net direction, a peak frequency, a baseline normalisation or a time-reversal asymmetry the sign
  and the limits come from the data. `abs` of a signed measure has a non-negative range (`|imcoh|`:
  0 to 1, `Reds`). The colour bar has an arrow on each side where drawn values fall outside the
  limits. User limits must be finite numbers, `vmax` must be positive on a diverging scale and above
  `vmin` on a sequential one.
- `connectivity_grid` has no title by default. The colour bar names the measure as the
  documentation writes it (`gPDC`, `rPDC`), the steps of its history that change the value range,
  and the slice: `"PDC, 13-20 Hz"`, `"DTF (net direction), 8-12 Hz"`. A result already reduced over
  a band (one frequency, the band centre) drawn with `freq=` is named by its band instead of the
  centre frequency, and one reduced over a time span (one time point, the span centre) drawn with
  `time=` by its span: `"ADTF, 8-30 Hz, 0-32.5 s"`. An `abs` of values that could be negative is
  named `magnitude`: of a measure with a signed range (`"imcoh (magnitude), alpha band"`), or of a
  range that comes from the data (`"DTF (net direction, magnitude), 8-12 Hz"`, or a measure
  without a known range); an `abs` of a measure with a known non-negative range is not named. The
  title of `network_graph` names the slice the same way.
- The title of `network_graph` names the measure as the documentation writes it (`"ADTF, ..."`,
  was `"adtf, ..."`).
- The diagonal of a `connectivity_grid` whose sources and targets are the same nodes is light grey
  and outside the colour scale; other undefined cells are hatched and the legend says so (before,
  both showed the same grey background).
- Numbers, significance marks and tick labels of `connectivity_grid` follow the number of nodes,
  never the figure size: up to 6 nodes the value in each cell (two significant digits, `<0.001`,
  the minus sign U+2212) with a `*` beside it; 7 to 20 nodes a `*` in the cell centre and x labels
  rotated 90 degrees; 21 to 60 a small dot and smaller tick labels; above 60 no marks and no node
  names (the group names with `groups=`). Up to 6 nodes the x labels are rotated 90 degrees when one
  is longer than 4 characters (before, 45 degrees). Marks are white on dark cells and near-black on
  light ones. The legends of marks and hatched cells go under the matrix, or at the bottom of a
  figure the function makes.
- `truth_comparison` draws the truth in two colours (white: no connection; dark grey: a true
  connection, any non-zero value of the slice) with a two-entry legend, no colour bar and no
  numbers, and the estimate under the `connectivity_grid` rules; neither panel has a title (before,
  "truth" above a 0 to 1 matrix).
- Tutorials 01, 03, 04, 05, 07, 09, 11, 12, 13, 14, 15 and 17 follow the new rules: no titles or
  colour limits set by hand, `connectivity_grids` where results are compared side by side,
  significance passed as the test result, and in several tutorials the agreement with the truth
  stated in the text (which true connections are among the largest values) instead of a truth
  panel next to every estimate.

### Fixed

- Multiple-comparison family of antisymmetric methods (imcoh, psi, trgc). Cell `(j, i)` repeats the
  test of cell `(i, j)`, but both were counted, which doubled the family size `m`. The family is
  now the cells `i < j`, and the corrected values are mirrored to `(j, i)`: in
  `SurrogateTestResult` / `ContrastResult` `.adjusted()` and `.significant()`, in the `BandTest`s of
  the pipeline, and in the `surrogate_power` / `permutation_power` checks. Bonferroni and Holm were
  up to 2x too strict; `fdr_bh` results do not change. New keyword `antisymmetric=` on
  `adjust_pvalues` and `holm`.
- `dirconn.diagnostics.leakage.leakage_correlation` ranks |score|, so the signed net measures (TRGC,
  PSI) are read by strength and not by sign. The published results are unchanged: their estimators
  have no negative scores.
- The description of the `leakage_pairs` protocol names `tools/`, where its generator lives.

## [0.1.0] - 2026-11-07

### Added

- First public version. Data structures: `TimeSeries`, `Network`, `Connectivity` with provenance and
  an assumption checklist, NetCDF input and output, region time series in a BIDS-like layout.
- Estimators: conditional and pairwise Granger causality, DTF, PDC, generalised PDC, renormalised PDC
  (`RPDC`); time-reversed Granger causality (`TRGC`), imaginary coherence (`ImCoh`), phase slope index
  (`PSI`); multitaper Granger causality (`MTGC`); PCMCI with the partial-correlation test (extra
  `pcmci`); transfer entropy with the KSG estimator (`TE`, multivariate by default, optional PyTorch
  backend); time-varying `ADTF`, `TPDC` and windowed `WDTF`.
- Statistics: surrogate and permutation tests, asymptotic per-frequency tests of PDC and rPDC,
  multiple-comparison correction, bootstrap intervals, a residual whiteness check on every VAR fit.
- Simulation of networks with a known truth at region, sensor and source level through the head
  models of the MNE `sample` dataset; the benchmark protocols, their saved results and the generated
  report.
- Sixteen tutorials, the documentation site, and a Docker image of the analysis environment.
- A workflow that builds the documentation with every tutorial executed and publishes it to
  GitHub Pages, and a release workflow that publishes to TestPyPI and PyPI with Trusted
  Publishing.

[Unreleased]: https://github.com/HanweiLiu-Viola/dirconn/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/HanweiLiu-Viola/dirconn/releases/tag/v0.3.0
[0.2.1]: https://github.com/HanweiLiu-Viola/dirconn/releases/tag/v0.2.1
[0.2.0]: https://github.com/HanweiLiu-Viola/dirconn/releases/tag/v0.2.0
[0.1.0]: https://github.com/HanweiLiu-Viola/dirconn/releases/tag/v0.1.0
