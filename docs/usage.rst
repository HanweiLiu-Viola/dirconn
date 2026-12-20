Command line
============

``dirconn-bids`` runs the dirconn pipeline on a BIDS dataset, following the BIDS App convention::

   dirconn-bids BIDS_DIR OUTPUT_DIR participant [options]
   dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE [options]

It reads the region-level (or sensor-level) time series of every selected recording, prepares them,
estimates directed connectivity with the configured methods, tests it, runs the controls and writes a
derivatives dataset to ``OUTPUT_DIR/dirconn`` (see :doc:`outputs`). What is computed is set by a TOML
file (see :doc:`configuration`); the command line selects the inputs and the resources.

After every participant run the command writes a report page ``sub-XX.html`` for each subject of
the run and the methods boilerplate ``logs/CITATION.*`` into the output dataset (see
:doc:`report`). ``--reports-only`` and ``--boilerplate-only`` write them again from existing
outputs without computing anything.

The group level (`The group level`_) tests the participant results of a paired design across
subjects. It reads ``OUTPUT_DIR/dirconn`` only and writes the tables of ``group/`` and the page
``group.html``.

Install
-------

.. code-block:: bash

   pip install "dirconn[app]"

The ``app`` extra adds pydantic, joblib and (on Python 3.10) tomli. Without it, ``dirconn-bids
--version``, ``dirconn-bids --help`` and ``dirconn-bids list-methods`` still work; every other command
stops with exit code 2 and the hint ``pip install "dirconn[app]"``.

A first run
-----------

.. code-block:: bash

   dirconn-bids validate-config my_config.toml        # prints OK <config hash>
   dirconn-bids /data/bids /data/out participant \
       --participant-label 01 02 --config my_config.toml --nprocs 4 -v

When it finishes, the command prints one line to stderr::

   dirconn-bids: done 12, skipped 0, failed 0; run directory /data/out/dirconn/logs/run-20261117T094834-12184

Each recording (a *unit*, one ``sub``/``ses``/``task``/``acq``/``run`` combination) gives one task
per method in ``estimation.methods`` plus one ``controls`` task (diagnostics and, when switched on,
the time-reversal controls), so a run has *units* × (*methods* + 1) tasks. With a ``[design]``
section the units are the pooled recordings of each condition instead (see `A paired design`_). A
failing method never takes the controls or the other methods of its unit down with it; but the
controls task fits the methods of ``controls.time_reversal_methods`` again with the same options,
so options that make ``gc`` fail make the time-reversal control fail too.

Positional arguments
--------------------

``BIDS_DIR``
   Root of the BIDS dataset. At ``input.level = "roi"`` (the default) the inputs are read from the one
   directory below ``BIDS_DIR/derivatives`` whose ``dataset_description.json`` lists ``GeneratedBy``
   ``Name == "dirconn"`` (the region-level series of :doc:`decisions/0001-bids-roi-layout`);
   connectivity outputs of dirconn and the output dataset of the run itself are skipped. At
   ``input.level = "sensor"`` the raw recordings of ``BIDS_DIR`` are read, and anything below
   ``BIDS_DIR/derivatives`` is skipped.

``OUTPUT_DIR``
   The results go to ``OUTPUT_DIR/dirconn``. ``OUTPUT_DIR`` may not be ``BIDS_DIR`` itself nor lie
   inside it, except below ``BIDS_DIR/derivatives``: ``dirconn-bids /data/bids /data/bids/derivatives
   participant`` writes ``/data/bids/derivatives/dirconn`` and can be run again on the same dataset.

``participant`` | ``group``
   The analysis level. ``participant`` analyses each selected recording (or, with ``[design]``,
   each pooled condition of a subject). ``group`` tests the results of such a run across subjects
   (`The group level`_); it needs ``--config`` with a ``[group]`` section, reads
   ``OUTPUT_DIR/dirconn`` only and does not read ``BIDS_DIR``.

A BIDS directory whose name is a subcommand (``validate-config`` or ``list-methods``) must be written
with a path prefix, for example ``./list-methods``, or it is read as the subcommand.

Selecting the inputs
--------------------

``--participant-label LABEL [LABEL ...]``
   Subjects to process, with or without ``sub-``; default all.
``--session-id ID [ID ...]``
   Sessions, with or without ``ses-``.
``--task-id ID [ID ...]``
   Tasks, with or without ``task-``.
``--run-id ID [ID ...]``
   Runs, with or without ``run-``.
``--bids-filter-file FILE``
   A JSON object whose keys are among ``subject``, ``session``, ``task``, ``acquisition`` and
   ``run``, each holding a list of values (prefixes allowed)::

      {"subject": ["01", "02"], "task": ["rest"]}

   Unknown keys and values that are not lists are errors. The file is **intersected** with the other
   filters: a recording must pass both, so ``--participant-label 01`` with a file listing subjects
   ``02`` and ``03`` selects nothing (and stops with exit code 2, "No recordings found"). Some BIDS
   Apps let the file replace the command-line filters; dirconn does not.

A recording with a session is skipped by ``--session-id`` filters that do not list it; one without a
session passes no ``--session-id`` filter. Several data files for one recording (split files) are an
error. Recordings are processed in the order (subject, session, task, acquisition, run). The
``acq`` entity has no command-line option; select it with the filter file.

With a ``[design]`` section (see :doc:`configuration`) only subjects and sessions can be selected:
``--task-id``, ``--run-id`` and the ``task``, ``acquisition`` and ``run`` keys of the filter file stop
the command with exit code 2 before anything is written, because they would change which recordings
are pooled into the same output files.

Configuration
-------------

``--config FILE``
   The TOML configuration; without it, the built-in default (see :doc:`configuration`). Unknown keys
   are errors. At the group level the option is required and only the ``[group]`` section of the
   file is read.
``--set KEY=VALUE``
   Override one field by its dotted path, after the file is read; may be repeated, and the overrides
   are applied in order before the whole configuration is validated again. The value is split on the
   first ``=``:

   * a field holding a list takes comma-separated values (``estimation.methods=gc,pdc``,
     ``prepare.lock.events=go,stop``); an empty value gives an empty list
     (``estimation.exclude_freqs=``). An existing band can be changed this way
     (``estimation.bands.theta=4,7``); a new band, or ``exclude_freqs`` ranges, must be written in the
     TOML file;
   * other fields take the text, converted and checked by the configuration model
     (``estimation.order=5``, ``prepare.zscore=false``, ``statistics.alpha=0.01``);
   * ``null`` (any case) turns a nullable field off (``prepare.resample_hz=null``,
     ``input.description=null``);
   * ``estimation.params.<method>.<key>=value`` sets a keyword argument of an estimator and creates
     the table if needed; the value is read as ``null``, ``true``/``false``, an integer, a float, or
     else kept as text (lists cannot be given this way). The method must be in
     ``estimation.methods``, or in ``controls.time_reversal_methods`` with
     ``controls.time_reversal`` on. With ``[design]`` a method's ``order`` is refused: both
     conditions are fitted at the design's shared order.

   A malformed override, an unknown path or a path that names a whole section stops the command with
   exit code 2 before anything runs; the first such override is reported. Invalid values are reported
   one line per problem with their dotted path.

Resources
---------

``--work-dir DIR``
   Intermediate files; default ``OUTPUT_DIR/work``. It holds the prepared-series cache
   (``prepared-<hash>.npz`` with a ``.json`` sidecar) shared by the tasks of a unit. The key of a cache
   entry covers the content of the unit's files, the ``prepare`` section, ``input.node_kinds``, the
   dirconn version and the ``_events.tsv`` file, so a stale entry is never reused; the directory can be
   deleted after a run.
``--nprocs N``
   Worker processes (default 1). With more than one, tasks run in parallel processes (joblib, loky
   backend).
``--omp-nthreads N``
   Threads per worker for the numerical libraries (default 1). It sets ``OMP_NUM_THREADS``,
   ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``NUMBA_NUM_THREADS``, which the worker
   processes read when they start. The main process has already set up its BLAS thread pool (numpy is
   imported with dirconn), so with ``--nprocs 1`` the setting reaches only libraries that read the
   variables later; set the variables in the environment before starting ``dirconn-bids`` to control
   that pool too. The number of threads can change floating-point sums in the last digits.
``--mem-mb N``
   Memory limit in MB. It is recorded in ``provenance.json``; nothing enforces it.
``--resource-monitor``
   Not implemented: a warning is printed and the option is ignored.

Other options
-------------

``--skip-bids-validation``
   Do not run ``bids-validator``. Otherwise it is run on ``BIDS_DIR`` when it is on the ``PATH`` (a
   warning is printed when it is not); a rejection stops the command with exit code 3.
``--reports-only``
   Rebuild the reports (``sub-XX.html``, :doc:`report`) and the methods boilerplate from the existing outputs of
   ``OUTPUT_DIR/dirconn``; nothing is recomputed. The subjects are the ``--participant-label`` values
   (default: every ``sub-*`` directory of the dataset). ``BIDS_DIR`` is not read, ``bids-validator`` is
   not run, and ``--config``, ``--set`` and the input filters are ignored with a warning. Exit code 2
   when ``OUTPUT_DIR/dirconn`` has no ``dirconn.toml`` or a requested subject has no results, and
   also when the option is given with the group level, which writes ``group.html`` on every run.
``--boilerplate-only``
   Rewrite only the methods boilerplate (``logs/CITATION.*``) from the existing outputs, under the
   same conditions. It excludes ``--reports-only``.
``-v``, ``--verbose``
   More log output on stderr: ``-v`` information (one line per task), ``-vv`` debug messages. The
   log file ``dirconn.log`` of the run always receives debug messages.
``--version``
   Print ``dirconn-bids <version>``.
``-h``, ``--help``
   Print the options.

Subcommands
-----------

``dirconn-bids validate-config FILE``
   Check a TOML configuration and print ``OK <config hash>``; errors go to stderr, one per line, and
   give exit code 2. A file with a ``[group]`` table is checked for the group level as well, and a
   second line ``OK group <group config hash>`` follows.
``dirconn-bids list-methods``
   List the methods that ``estimation.methods`` accepts, one per line after a header, with the columns
   ``name``, ``report_kind``, ``frequency_resolved``, ``supports_mask`` and ``backend``.

Reports and the methods text
----------------------------

After the tasks of a participant run have finished (exit code 0 or 1, not when the run stopped with
exit code 2), the command writes, for every subject that had a recording in the run,
``OUTPUT_DIR/dirconn/sub-XX.html`` (:doc:`report` explains what it shows), and then the methods text
of the whole output dataset, ``OUTPUT_DIR/dirconn/logs/CITATION.html``, ``.md``, ``.tex`` and ``.bib``.
Each file is written to a temporary name and moved into place, so a reader never sees half a file. The
report of a subject covers all recordings of that subject in the output dataset, also those of earlier
runs. The command prints one line per report (``dirconn-bids: report <path>``) and one for the methods
text to stderr.

The reports are built from the files that are already in the dataset. They compute no connectivity,
and nothing a report does can change a result. When a report or the methods text cannot be written,
the command prints the reason and the name of the crash file, goes on with the other subjects and ends
with exit code 1; the traceback is in ``crash-report-<subject>.txt`` (or
``crash-report-citation.txt``) in the run directory.

``--reports-only`` and ``--boilerplate-only`` do the same without a run:

* They read ``OUTPUT_DIR/dirconn`` only. ``BIDS_DIR`` must be given but is not read,
  ``bids-validator`` is not run, and ``--config``, ``--set``, ``--session-id``, ``--task-id``,
  ``--run-id`` and ``--bids-filter-file`` are ignored with a warning (also ``--participant-label``
  with ``--boilerplate-only``). The ``app`` extra is needed for both.
* ``--reports-only`` writes the report of each subject in ``--participant-label`` (default: every
  ``sub-*`` directory of the dataset) and then the methods text; ``--boilerplate-only`` writes the
  methods text only. The methods text always covers every subject of the dataset.
* They exit with 2 when ``OUTPUT_DIR/dirconn`` has no ``dirconn.toml`` (it is not an output dataset
  of ``dirconn-bids``), when a requested subject has no results, when the dataset has no subject
  with ``--reports-only``, and when both options are given. Failures leave crash files in
  ``logs/reports-<UTC time>-<pid>/`` and give exit code 1.
* Nothing is computed and the result files are not touched; the figures are drawn again.

Use ``--reports-only`` after updating dirconn (a newer version may draw the report differently) or to
rebuild a report that failed.

Exit codes
----------

=====  =================================================================================================
Code   Meaning
=====  =================================================================================================
0      Every task succeeded or was already done.
1      A result was computed but something after it failed. At the participant level: at least one
       task failed. The outputs of the other tasks are kept; each failure leaves a
       ``crash-<key>.txt`` file in the run directory, and its label is logged. With ``[design]``, a
       subject whose recordings could not be planned (for example an unreadable file) counts as a
       failed task and leaves ``crash-design-<plan label>.txt``. Also 1 when a report
       could not be written (``crash-report-<subject>.txt`` in the run directory, or in
       ``logs/reports-<time>-<pid>/`` with ``--reports-only``); the results are kept. At the group
       level only a report failure gives 1: ``group/`` holds the new tables,
       ``crash-report-group.txt`` lies in the group run directory, and the ``group.html`` of the
       previous run stays beside the new tables. The error line is then the last line of the
       output; there is no ``group done`` line.
2      The run did not start, or it stopped on a file system error of its own files: invalid
       arguments, configuration or ``--set`` override; the ``app`` extra missing; a file system
       error in the run's own files (dataset files, run directory, log, provenance; the message
       starts with ``the run stopped:`` or ``the group run stopped:``). At the participant level
       also: ``BIDS_DIR`` missing; an output location inside ``BIDS_DIR``; no matching recordings,
       an ambiguous layout or an invalid filter file; a task, acquisition or run filter with
       ``[design]``; an output dataset written with a different configuration, or whose stored
       ``dirconn.toml`` is not a valid configuration; with ``--reports-only`` or
       ``--boilerplate-only``, an output dataset or subject that does not exist, or both options
       together; ``bids-validator`` failing to start. Tasks that had finished keep their results
       and are skipped by the next run. At the group level also: no ``--config``, or a file
       without a usable ``[group]`` section; ``--reports-only`` or ``--boilerplate-only`` with it;
       a participant output the group level cannot use (`The group level`_). After a file system
       error the old ``group/`` is unchanged and the new tables wait in ``group.tmp-<pid>/``.
3      ``bids-validator`` rejected the dataset.
=====  =================================================================================================

Running again and resuming
--------------------------

A run can be repeated on the same ``OUTPUT_DIR``, for example after an interruption, after adding
recordings or with other participants. Every task has a key computed from the content of the unit's
input files, the analysis hash of the configuration (the ``prepare``, ``estimation``, ``statistics``
and ``controls`` sections, and ``design`` when it is set), the method (or ``controls``) and the
dirconn version. A task whose last written file already carries its key (the ``TaskKey`` of the
result sidecar; for the controls task the sidecar of the last contrast of
``controls.time_reversal_methods``, ``desc-trgc`` by default, or the ``task_key`` of the diagnostics
file when the time-reversal control is off) is skipped and counted as ``skipped``. Changed input
files or a new dirconn version therefore redo the affected tasks, and a task that failed or was
interrupted is run again. With ``[design]`` the key of a pooled unit covers the files of both
conditions, and a change of a subject's design record redoes every pooled unit of that subject and
session (see :doc:`outputs`).

The first run writes the configuration to ``OUTPUT_DIR/dirconn/dirconn.toml``. A later run is refused
(exit code 2, nothing written) when its ``prepare``, ``estimation``, ``statistics``, ``controls``,
``design`` or ``input`` section (``input.exclude`` included) differs from that file, and the message
names the parts that differ: results of different analyses never share a dataset. Use a new output directory, or run again
with the stored file (``--config OUTPUT_DIR/dirconn/dirconn.toml``). The ``output`` and ``execution``
sections may change between runs; each run records its own effective configuration in its run
directory. They are not part of the task keys, so changing ``execution.seed`` or
``output.long_table`` does not redo tasks that are already done.

Several jobs (for example one per participant on a cluster) may write to the same ``OUTPUT_DIR``:
every run has its own run directory, the result files of different units do not overlap, and the
dataset files and cache entries are moved into place atomically. Start the first job alone, or wait
until ``OUTPUT_DIR/dirconn/dirconn.toml`` exists, before starting the others: two runs that start at
the same moment on an empty directory can both pass the configuration check.

Each job also rewrites ``logs/CITATION.*`` from the subjects that exist when it finishes, so the text
written by an early job does not cover the subjects of the later ones. Run
``dirconn-bids BIDS_DIR OUTPUT_DIR participant --boilerplate-only`` once after the last job to get the
text for the whole dataset (``--reports-only`` for the pages is not needed: each job writes the pages
of its own subjects).

A paired design
---------------

When every subject was recorded in two conditions, for example off and on medication as
``acq-MedOff`` and ``acq-MedOn``, each in several tasks and runs, a ``[design]`` section (see
:doc:`configuration`) compares the two conditions within each subject on equal footing. This
configuration pools all tasks and runs of a condition, estimates spectral Granger causality on a
fixed grid of 1 to 60 Hz in steps of 0.5 Hz, and computes the time-reversed contrasts of ``gc`` and
``ssgc``:

.. code-block:: toml

   [estimation]
   methods = ["ssgc"]

   [estimation.freqs]
   start = 1
   stop = 60
   step = 0.5

   [estimation.ssgc]
   check_order_stability = false

   [controls]
   time_reversal_methods = ["gc", "ssgc"]

   [design]
   condition_entity = "acq"
   conditions = ["MedOff", "MedOn"]
   combine_over = ["task", "run"]
   combined_task_label = "pooled"
   shared_order = "max"
   match_samples = "first"   # the only rule in dirconn 0.3.0
   min_valid_seconds = 60

The options in ``[estimation.ssgc]`` apply to ``desc-ssgc`` and to its time reversal alike;
``check_order_stability = false`` skips the order-stability check, which refits the model at longer
orders (two to four times the cost of the fit). ``gc`` is time-reversed without being in
``estimation.methods``; an ``[estimation.gc]`` sub-table would be allowed too. For every subject
(and session) the run, before any task:

1. groups the recordings of each data type by condition: those with ``acq-MedOff`` of every task
   and run form one condition, those with ``acq-MedOn`` the other. A recording without ``acq`` or
   with another value is outside the design and is not analysed (it is listed in
   ``provenance.json``);
2. prepares every recording as usual (``[prepare]``) and checks that all of them can be pooled:
   continuous, the same sampling rate after preparation, the same nodes in the same order (name,
   kind, region, hemisphere, type) and the same ``units`` and ``type`` in ``channels.tsv``. The
   design never resamples anything itself; ``prepare.resample_hz`` applies to every recording
   alike;
3. concatenates the recordings of each condition in the order (task, run); no lag window of the
   model crosses from one recording into the next (:doc:`decisions/0006-segments`);
4. counts the valid samples of each condition, keeps the first ``n_keep`` of each (``n_keep`` is
   the smaller count) and marks the later ones invalid, so that both conditions have the same
   amount of data; with less than ``min_valid_seconds`` the subject is skipped;
5. selects the model order with ``estimation.order`` (BIC by default) on each condition's cut data
   and fits both conditions at the larger of the two orders.

Every decision goes into the design record ``sub-XX/sub-XX_design.json``, which every result of
the subject points to through its sidecar's ``Design`` block. The tasks then run on the two pooled
units ``sub-XX_task-pooled_acq-MedOff`` and ``sub-XX_task-pooled_acq-MedOn``: ``desc-ssgc``, and in
the controls task ``desc-gcrev``, ``desc-trgc``, ``desc-ssgcrev`` and ``desc-ssgctr``; the forward
``gc`` fit is computed for the contrast only and not written, since ``gc`` is not in
``estimation.methods``. :doc:`outputs` describes the files, the record and the reasons a subject
is skipped.

With a design, inputs can be selected by subject and session only (see `Selecting the inputs`_),
a per-method ``order`` is refused, methods without mask support (``imcoh``, ``mtgc``, ``psi``,
``te``, ``pcmci``, ``adtf``, ``tpdc``, ``wdtf``) are refused because a pooled series always carries
a mask, and a subject whose recordings cannot be read makes the run end with exit code 1 (its
report lists the failed plan in the Errors section, see :doc:`report`).

Limitations
~~~~~~~~~~~

* Only two conditions and only the ``first`` rule for equal sample numbers are supported: each
  condition keeps its first ``n_keep`` valid samples in time, not a random or spread-out subset.
* The design matches the amount of data, not the conditions of the recording. In a dataset where
  one condition is always recorded first, as ``MedOff`` before ``MedOn`` in ds004998, a difference
  between the two conditions is confounded with the order of recording, fatigue and time.
* The time-reversed contrasts (``desc-trgc``, ``desc-ssgctr``) weaken, but do not remove, an
  asymmetry produced by noise, for example by a different signal-to-noise ratio of a MEG region
  and an LFP contact.

The group level
---------------

The group level tests the participant results of a paired design across subjects::

   dirconn-bids validate-config my_config.toml      # prints OK <config hash> and OK group <group hash>
   dirconn-bids /data/bids /data/out group --config my_config.toml -v

It reads ``OUTPUT_DIR/dirconn``, computes one value per subject for every hypothesis of the
``[group]`` section, tests it with the Wilcoxon signed-rank test, corrects within each family and
writes the tables of ``OUTPUT_DIR/dirconn/group`` and the page ``OUTPUT_DIR/dirconn/group.html``
(see :doc:`outputs`). It never writes below ``sub-*`` and never writes ``dirconn.toml``: the
participant results stay as they are. When it finishes it prints two lines to stderr::

   dirconn-bids: group report /data/out/dirconn/group.html
   dirconn-bids: group done; 12 subjects, 84 tests; /data/out/dirconn/group

What it needs
~~~~~~~~~~~~~

* An output dataset of a participant run **with a** ``[design]`` **section** (`A paired design`_):
  the group level takes the conditions of each subject from the design records
  ``sub-XX[/ses-YY]/sub-XX[_ses-YY]_design.json`` and finds the results through the ``Design``
  block of the result sidecars. A single recording per subject cannot be tested.
* The long tables: the participant configuration must have ``output.long_table = true``, because
  the group level reads the values from the ``_edges.tsv`` files.
* One plan per subject after ``--participant-label`` and ``--session-id``. The statistical unit is
  the subject, so a subject with two sessions or two data types left in the selection stops the
  run; select one with ``--session-id``.
* The same analysis for every subject: all design records must carry the same ``AnalysisHash``,
  and every plan's conditions must be the two ``[group].conditions``.
* Results that match their design record. A result is used only when its ``Design.File`` names the
  record of its subject and its ``Design.Sha256`` is the digest of that record's current bytes.
  A result that fails either check (the participant level was rerun for other subjects only) is
  *stale*: that subject is left out of the tests that need it, with the reason ``stale_result``,
  and the completeness matrix of the report shows it.

``BIDS_DIR`` must be given, because the BIDS App convention asks for it, but the group level
neither reads nor validates it, and it does not check where ``OUTPUT_DIR`` lies.

Options
~~~~~~~

Besides ``--config`` the group level uses only ``--participant-label``, ``--session-id`` and
``-v``. Every other option of a run (``--task-id``, ``--run-id``, ``--bids-filter-file``,
``--set``, ``--work-dir``, ``--nprocs``, ``--omp-nthreads``, ``--mem-mb``,
``--resource-monitor``, ``--skip-bids-validation``) is ignored with one warning each, also when
its value is the default: ``--nprocs 1`` warns too. The warnings come before the error of a
missing ``--config``. ``--reports-only`` and ``--boilerplate-only`` stop the command with exit
code 2; the group level writes ``group.html`` on every run. No ``bids-validator`` is started, and
``--omp-nthreads`` is not written to ``OMP_NUM_THREADS`` or the other thread variables, since the
group level starts no worker.

The configuration
~~~~~~~~~~~~~~~~~

``--config`` is required, and only the ``[group]`` section is read (see :doc:`configuration` for
every key). One file can serve both levels: the participant level drops ``[group]`` before it
validates the file, so the section changes neither the configuration hash nor the analysis hash.
For that reason the stored ``OUTPUT_DIR/dirconn/dirconn.toml`` holds no ``[group]`` table: keep
your own file and pass it to both levels.

.. code-block:: toml

   [group]
   conditions = ["MedOff", "MedOn"]
   exclude_nodes = "exclusions.tsv"        # relative to this file; optional
   condition_order_randomised = false
   alpha = 0.05

   [[group.family]]
   name = "directionTrgc"
   measures = ["ssgctr"]
   band = "beta"
   sources = ["M1", "SMA", "PFC"]
   targets = ["STN"]
   hemispheres = "ipsilateral"
   tests = ["zero:MedOff", "zero:MedOn"]
   correction = "fdr_bh"
   exploratory = false

   [[group.matrix]]
   name = "trgcMatrix"
   measure = "ssgctr"
   band = "beta"
   nodes = ["M1-L", "SMA-L", "PFC-L", "M1-R", "SMA-R", "PFC-R", "STN-L", "STN-R"]
   tests = ["zero:MedOff", "zero:MedOn", "MedOn-MedOff"]
   correction = "fdr_bh"
   exploratory = true

This runs, for the ipsilateral side, the three region pairs ``M1 -> STN``, ``SMA -> STN`` and
``PFC -> STN`` of the time-reversed contrast ``ssgctr`` in the band ``beta`` against zero in each
condition, with one Benjamini-Hochberg family per condition; and the node-by-node panel of the
same measure for both conditions and their difference. A hypothesis with fewer than five subjects
gets a subject count and no p-value. ``alpha`` sets the stars and the counts of the report only; it
changes no number in the tables.

What makes it stop
~~~~~~~~~~~~~~~~~~

The group level computes nothing when the output it reads does not fit the configuration. Each of
these gives exit code 2, one message on stderr and no traceback:

* ``OUTPUT_DIR/dirconn`` has no ``dirconn.toml``, or that file cannot be read;
* the dataset holds no design record, or none is left by ``--participant-label`` and
  ``--session-id``;
* the design records carry different ``AnalysisHash`` values, a plan's conditions differ from
  ``[group].conditions``, or a subject has more than one plan that is not skipped;
* two result sidecars answer the same plan, condition and measure. Do not keep copies of results
  below ``sub-XX/``: a second ``*_conn.json`` for one plan, condition and estimator stops the run;
* no subject has a result of a measure's ``desc`` with an ``_edges.tsv`` next to it. Check the
  spelling, and remember that a control result such as ``ssgctr`` or ``trgc`` exists only for the
  methods in ``controls.time_reversal_methods`` of the participant run. A participant run with
  ``output.long_table = false`` writes no ``_edges.tsv`` at all, and the message says so when the
  stored ``dirconn.toml`` has that setting;
* a region of a family's ``sources`` or ``targets`` is in no result, in the family's band. A
  region that only *some* subjects have is kept: those subjects are left out of its hypothesis
  with the reason ``no_edge``;
* the ``exclude_nodes`` table cannot be read, holds no bytes at all, lacks one of its three
  columns, or names a participant that has no directory. A table with a header line and no row is
  accepted and excludes nothing. A node is checked against the nodes of the participant's results,
  so a misspelt node stops the run, unless that participant has no valid result at all (a skipped
  plan, or missing and stale results only): its rows cannot be checked and are kept;
* a measure cannot be read from a result: ``net()`` of a result that is already antisymmetric or
  tabulated as magnitudes, a measure of a matrix that is not antisymmetric, a band that no edge
  table has, or a damaged edge table;
* a family with ``hemispheres = "ipsilateral"`` or ``"contralateral"`` meets a node without a
  hemisphere, or a region pair with more than one edge on one hemisphere pair;
* ``group/`` is missing while a ``group.old-*`` directory exists (see :doc:`outputs`).

A run that starts but cannot replace ``group/`` also gives exit code 2; the old ``group/`` is then
unchanged and the new tables wait in ``group.tmp-<pid>/``. A ``group.html`` that cannot be written
gives exit code 1 and leaves the tables in place.

Limitations
~~~~~~~~~~~

* The group level reads the participant results only. It does not know in which order the
  recordings of the two conditions were made. In a dataset where one condition always comes first,
  as ``MedOff`` before ``MedOn`` in ds004998, a contrast between the conditions also holds order,
  fatigue and time effects. The report adds that sentence to its limitations while
  ``condition_order_randomised`` is ``false``; with ``true`` it says nothing about the order, so
  set the flag only when the order really was randomised.
* A time-reversed measure weakens an asymmetry that comes from noise, but it does not remove it.
  Two signal types with different signal-to-noise ratios, such as a MEG region and an LFP contact,
  can still differ.
* A hypothesis with fewer than five subjects gets no p-value. This rule follows the hand
  implementation of the reproduction; it is not a statistically optimal choice.
* The paired design supports two conditions and the ``first`` equalisation rule only
  (`A paired design`_).

Graph analysis of one matrix: ``dirconn-graph``
-----------------------------------------------

``dirconn-graph`` analyses one connectivity matrix file, for example the CSV of MRtrix3
``tck2connectome`` (see :doc:`graph_neurodesk`)::

    dirconn-graph connectome.csv --lut fs_default.txt --metrics clustering global_efficiency \
        --seed 1 --participant-label 01 --datatype dwi -o OUTPUT_DIR

It reads the matrix (:func:`~dirconn.io.connectome.read_connectome`), computes node-level metrics
on the thresholded graphs (:func:`~dirconn.graph.node_metrics_by_density`), tests graph-level
metrics against the degree-preserving null model over a density grid
(:func:`~dirconn.graph.graph_test`) and writes four files to
``OUTPUT_DIR/dirconn/sub-<label>[/ses-<label>]/<datatype>/`` (section "Graph results" of
:doc:`outputs`). It needs the ``graph`` extra only for ``modularity`` and ``betweenness``. A default
below is the default of the Python function.

Reading (the arguments of ``read_connectome``):

``MATRIX``
    Text file with one matrix row on each line.
``--kind {structural,functional}``
    Kind of connectivity (default ``structural``).
``--directed``
    The matrix describes a directed graph: row ``i`` is the source, column ``j`` the target.
``--triangle {full,upper,lower}``
    The part of an undirected matrix that the file stores. ``tck2connectome`` without
    ``-symmetric`` writes the upper triangle: give ``--triangle upper``. Default: the full matrix.
``--labels FILE``
    Tab-separated node table with the column ``name`` (optional ``index``, ``x``, ``y``, ``z``,
    ``region``, ``hemisphere``, ``atlas``). Not together with ``--lut``.
``--lut FILE``
    MRtrix3 or FreeSurfer lookup table; the indices other than 0 must be 1 to n.
``--coord-units {m,mm}``
    Units of ``x``, ``y``, ``z`` in ``--labels``; required when the table has coordinates.
``--header {auto,yes,no}``
    Does the matrix file have a header row (default ``auto``).
``--delimiter CHAR``
    Column separator: one character, ``tab`` or ``space`` (default: detected).

Test (the arguments of ``graph_test``):

``--metrics NAME [NAME ...]``
    Graph-level metrics to test (required).
``--seed N``
    Seed of the null model, 0 or more (required). The same seed gives the same result.
``--null NAME``
    Null model (default ``degree``, the only one so far).
``--n-null N``
    Number of null replicates (default 1000).
``--densities D [D ...]``
    Density grid, strictly increasing, at least two values (default 0.05 to 0.30 in steps of 0.05).
``--alternative {two-sided,greater,less}``
    Alternative hypothesis (default ``two-sided``).
``--correction {fdr_bh,bonferroni,none}``
    Correction over all metrics and densities (default ``fdr_bh``).
``--alpha A``
    Significance level, in (0, 1) (default 0.05).
``--n-swaps-per-edge N``
    Edge-swap attempts for each edge of a replicate (default 10).
``--binarize`` / ``--no-binarize``
    Make the thresholded graphs binary (default ``--binarize``).
``--normalize {max,none}``, ``--length {inverse,neglog}``
    Weight settings of a weighted graph (defaults ``max`` and ``inverse``).
``--node-metrics NAME [NAME ...]``
    Node-level metrics, without p-values (default ``degree clustering``).
    ``participation_coefficient`` needs a community partition, which the command cannot take: it
    exits with 2. Use :func:`dirconn.graph.node_metrics_by_density` with ``communities=``.

Output:

``-o``, ``--output-dir DIR``
    Output directory; the result goes to ``DIR/dirconn`` (required).
``--participant-label LABEL``
    Participant label, with or without ``sub-``; letters and digits (required).
``--session LABEL``
    Session label, with or without ``ses-`` (optional).
``--datatype TYPE``
    BIDS data type of the source of the matrix, for example ``dwi``, ``func``, ``eeg`` or ``meg``
    (required: a matrix file does not tell its source).
``--desc LABEL``
    Value of the ``desc`` entity, letters and digits (default ``graph``). Give another value to
    keep two results of one participant, for example ``graphSift2``.
``--overwrite``
    Replace an existing result. Without it, an existing file of the result stops the command
    before any computation.
``--version``
    Print the version and exit.

Exit codes:

======  ===================================================================================
Code    Meaning
======  ===================================================================================
0       The result is written.
1       An input, metric, null-model or file error, or the result exists without
        ``--overwrite``. The message starts with ``dirconn-graph: error:``; no traceback.
2       Invalid arguments (argparse).
======  ===================================================================================

Any other error is an error in the program and shows its traceback. Warnings (for example poor
mixing of the null model) are printed to stderr once each, as ``dirconn-graph: warning: ...``, and
copied to the sidecar.

**Overwriting.** The command writes the files to a temporary directory next to the result, deletes
the old sidecar, moves the three data files and then the new sidecar into place. If it stops before
the old sidecar is deleted, the old result is complete; later, the result has no sidecar and is
incomplete. Two runs must not write the same result at the same time.

Running in Docker
-----------------

The Docker image (see the README) has ``dirconn-bids`` as its entrypoint, so the arguments are those
above; for ``dirconn-graph`` add ``--entrypoint dirconn-graph``. Mount the BIDS dataset read-only at
``/data`` and an output directory at ``/out``::

   docker run --rm -v /path/to/bids:/data:ro -v /path/to/out:/out \
     ghcr.io/hanweiliu-viola/dirconn:<tag> /data /out participant --participant-label 01

The report is then ``/path/to/out/dirconn/sub-01.html``, and ``provenance.json`` of the run names the
image tag and revision (``image``). To rebuild the report from an existing output, give the same
mounts and add ``--reports-only``. The image does not contain ``bids-validator``: the command warns
that the dataset is not validated and goes on, so ``--skip-bids-validation`` is not needed. The
container runs as an unprivileged user (UID 1000); on Linux add ``--user $(id -u):$(id -g)`` when the
output directory belongs to someone else. Without arguments the image prints the help.

Where to look after a run
-------------------------

``OUTPUT_DIR/dirconn/logs/run-<UTC start time>-<pid>/`` holds the log, the progress lines, the crash
files and the provenance of that run; :doc:`outputs` describes every file. ``OUTPUT_DIR/dirconn/sub-XX.html`` is the report of
a subject (:doc:`report`). A group run writes ``logs/group-run-<UTC start time>-<pid>/`` with its
log, its provenance and a copy of the configuration, the tables of ``group/`` and the page
``group.html``.
