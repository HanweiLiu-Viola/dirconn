# 0009 — The group level

Date: 2026-12-13. Status: accepted. Revisit when the group level has to compare groups of subjects,
when a design needs more than two conditions, when a test other than the Wilcoxon signed-rank test
is needed, or when the group output grows beyond one directory per output dataset.

## Question

`dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE` tests the participant results of a paired
design across subjects: one value per subject and hypothesis, a Wilcoxon signed-rank test, a
correction within each family, tables in `OUTPUT_DIR/dirconn/group` and the page `group.html`
([usage](../usage.rst), [configuration](../configuration.rst), [outputs](../outputs.rst)). The
design of the group level (the measure grammar, the hemisphere pooling, the families and the
matrix panels) was written before the participant level of 0.2 existed in its final form. Where
does the group level get its input, what does it refuse, and how does it keep one output directory
per configuration?

## Decision

### One configuration file for both levels

*Context.* The group level needs the conditions and the hypotheses; the participant level needs
everything else. A user who keeps two files has to keep the condition names in step by hand, and
the participant configuration is strict about unknown keys, so a file with a `[group]` table could
not be read at all.

*Decision.* The participant level drops the top-level `group` table before it validates the file
(`dirconn.workflows.config.load_config`). `[group]` therefore changes neither the configuration
hash nor the analysis hash, and one file serves both levels. The group level reads only `[group]`
(`load_group_config`) and records the other top-level sections it ignores. `validate-config` checks
both and prints a second line `OK group <group configuration hash>`.

*Consequences.* The participant level no longer reports an unknown section `group`, so a typo such
as `[groups]` is still an error but `[group]` never is. The configuration that a participant run
stores as `OUTPUT_DIR/dirconn/dirconn.toml` holds no `[group]` table, so it cannot be passed to the
group level; the user keeps their own file.

### The input is the design record, not a directory scan

*Context.* The statistical unit of the group level is the subject, and a paired test needs the two
conditions of one subject. A scan of `sub-*/` would find result files but not which of them belong
to one plan, nor whether a result still matches the analysis it was written for.

*Decision.* The group level starts from the design records that a participant run with a
`[design]` section writes, takes one plan per subject and finds the results through the `Design`
block of the result sidecars (ADR 0007). A result is used only when its `Design.Sha256` is the
digest of the record's current bytes and its `Design.File` names that record. A result that fails
this is *stale*: the subject is left out of the tests that need it, with the reason
`stale_result`, and the completeness matrix of the report shows it. A missing result gives
`missing_result`, a skipped plan `design_skipped: <text>`.

*Consequences.* An output dataset without `[design]` cannot be tested, and a dataset whose
participant level was rerun for some subjects only gives fewer subjects per test instead of mixing
two analyses. The reasons are a fixed vocabulary (`design_skipped`, `missing_result`,
`stale_result`, `no_edge`, `hemisphere_mismatch`, `excluded_node`), so the provenance, the report
and the documentation name the same thing the same way. A subject with more than one plan left
after the filters stops the run: two sessions are not two subjects.

### Every data problem is one error type, and the command maps it to exit code 2

*Context.* A group run can fail because the participant output does not fit the configuration (a
measure nobody has, a node name with a typo, a result table without the band) or because of a
programming error. Both would be a `ValueError` in plain Python code, and the command line has to
tell them apart: a data problem deserves one message, a programming error a traceback.

*Decision.* Every data problem of the group level raises `GroupInputError` (a `ValueError`
subclass), in the input collection as well as in the statistics. The command prints the message
and exits with code 2; nothing else is caught, so a programming error still shows its traceback.
A file system error of the run's own files (`OSError`) also gives 2, as it does at the participant
level: `group/` then holds no new result.

*Consequences.* At the group level the exit code 2 means "nothing new in `group/`"; the parser's
epilog says so for the group level only, because a participant run can hit a file system error
after some tasks have finished, and those keep their results. The one group-level case where 2 is
imprecise, a failed provenance copy after a successful replacement, cannot be told apart from the
others and takes 2 as well. A report that cannot be written is the only group-level
failure with exit code 1: the tables are there, only the page is missing.

### A name that no result has is refused instead of reported per subject

*Context.* A measure is a `desc` entity. A misspelt one, and a measure whose participant result was
never written (a control such as `ssgctr` exists only for the methods in
`controls.time_reversal_methods`), would give `missing_result` for every subject, no test and the
exit code 0. The same holds for an output dataset written with `output.long_table = false`, which
has no `_edges.tsv` at all, and for a misspelt region in a family's `sources` or `targets`, which
would give one hypothesis with `n = 0` and every statistic missing.

*Decision.* Each of them stops the run with exit code 2. A name that *some* subjects have stays a
per-subject `missing_result` or `no_edge`; only a name that *no* subject has is a configuration
error. The names checked this way are the measure's `desc`, a region of `sources` or `targets`, a
band, and a node of `exclude_nodes` or of a matrix. The `desc` check asks for a result *with* an
`_edges.tsv`, which covers the `output.long_table = false` output: the dataset's stored
`dirconn.toml` is the first participant run's configuration and may name another setting than the
run that wrote the results, so it only adds a sentence to the message and never decides.

*Consequences.* A silent empty result is not possible. The cost is that a dataset in which one
measure was never computed cannot be analysed for the other measures until the configuration drops
that measure.

### Names are BIDS labels, and the file names are built from them

*Context.* The output names of the design carry the measure, the family and the test. Written as
they are, they contain `:`, `(`, `)` and `-`, and `_` separates entities in BIDS.

*Decision.* The `name` of a `[[group.family]]` or `[[group.matrix]]` block must be a BIDS label
(letters and digits), and the two kinds of block share one namespace. A measure and a test get a
file label of the same shape: `<desc>`, `<desc>Reverse`, `<desc>Net`, and `zero<c>`,
`<a>Minus<b>`. Two measures with the same label are refused. A repeated entry in `measures`,
`sources`, `targets`, `tests` or `nodes` is refused as well: it would count one hypothesis twice
in its correction family or give two correction families one identifier.

*Consequences.* The names of the reproduction configuration differ from those of the design
(`directionTrgc` instead of `direction_trgc`), with the same meaning. Every label in an output name
is a BIDS label, so no name carries `:`, `(`, `)` or `-`; the names themselves are not full BIDS
derivative names, because `desc-<matrix>_<test>_matrix.tsv` puts the test label between the `desc`
entity and the suffix without an entity key of its own. `family_id` keeps the readable form
(`<family>/<side>/<measure>/<test>`) inside the tables.

### `exclude_nodes` is kept as written

*Context.* The path of the exclusion table enters the group configuration hash. Resolved, the hash
would depend on where the file lies, and the same configuration would have two hashes on two
machines.

*Decision.* `GroupConfig.exclude_nodes` keeps the path as written; `exclude_nodes_path` resolves a
relative path against the directory of the configuration file when the table is read. The hash
covers the path as written, and the provenance records the resolved path, the path as written and
the SHA-256 of the table's bytes.

*Consequences.* Write the path relative to the configuration file and with `/` separators. An
absolute path, or a Windows path with `\`, is accepted but makes the hash machine-specific, and the
report then cannot match the configuration of another machine's run.

### One extra output: the pooled subject values

*Context.* The report draws a paired plot per hypothesis, and the report computes no statistic
(ADR 0004). The values behind the plot are the subject values after the hemisphere pooling, which
no table of the design holds: the subject table is per node pair, the family table is per test.

*Decision.* `group/desc-<family>_values.tsv` is written for every family: the measure, the
participant, the condition, the hypothesis, the side, the pooled value, the node pairs that entered
the mean and the reason when there is none.

*Consequences.* One file per family more than the design asked for. In exchange the report, and
the comparison with the hand-written analysis, read the pooled values instead of recomputing them,
and a reader can check a mean by hand.

### `group/` is replaced whole

*Context.* A rerun with a changed `[group]` section writes other file names. Writing into the
existing directory would leave the files of the old configuration next to the new ones, and the
report would read both.

*Decision.* The run writes every output into `group.tmp-<pid>/`, renames the old `group/` to
`group.old-<pid>/`, renames the new directory to `group/` and deletes the old one. `group.html` is
written to a temporary name and moved into place. If anything fails before the swap, the old
`group/` is untouched and `group.tmp-<pid>/` stays for inspection. If the second rename fails, the
old directory is renamed back.

*Consequences.* `group/` always holds the output of one configuration, and the participant files
are never touched. Two group runs on one output directory at the same time are not supported, and
between the two renames there is a short moment without a `group/`. Leftovers of an interrupted run
are not deleted: the run warns about a `group.tmp-*` or `group.old-*` of another process and, when
`group/` is missing while a `group.old-*` exists, refuses to start, because that directory may be
the only complete copy.

## Rulings that shaped the result

- **The report identifies the run by the provenance copy, and has one error for a configuration it
  cannot trust.** `group.html` takes `alpha`, the block order and one limitation sentence from the
  configuration of the run that wrote `group/`. It finds that run by the `provenance.json` copy
  that is byte-identical to `group/provenance.json`. Without such a copy it searches every run
  directory that kept a `group_config.toml`, newest first, and uses the first one whose
  `GroupConfigHash` is the hash `group/provenance.json` records; the footer of the page names the
  run directory the configuration came from either way. When no run kept a configuration, or none
  of the copies has that hash, the report raises `GroupReportError` instead of drawing another
  run's `alpha` and stars. One error type covers both: the configuration of this `group/` cannot
  be found, or does not match.
- **A matrix needs an antisymmetric measure.** Only the cells `i < j` are tested; `i > j` mirrors
  them. A measure that is not antisymmetric in the result sidecar stops the run instead of
  producing a panel whose lower triangle does not describe the data.
- **Fewer than five subjects gives no p-value.** The rule follows the hand implementation of the
  reproduction. The row keeps its subject count, is left out of its correction family and
  `family_size` counts only the rows that carry a p-value.

## Not done

- **No group comparison.** 0.3.0 tests one group of subjects in a paired design. Groups of
  subjects, covariates and mixed models are out of scope.
- **No surrogate debiasing and no max-statistic correction.** The corrections are
  Benjamini-Hochberg, Holm, Bonferroni or none, within the family the configuration defines.
- **No time-resolved group level.** The group level reads band values of one band per block.
- **No layer-by-layer comparison on real data.** The acceptance run on real data passed on
  2026-12-20, and the group level ships in the 0.3.0 release. A second check, which would compare
  the participant level layer by layer on real data, was dropped, so 0.3.0 has no such comparison.
