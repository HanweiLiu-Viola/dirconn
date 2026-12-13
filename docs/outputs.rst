Outputs
=======

``dirconn-bids BIDS_DIR OUTPUT_DIR participant`` writes a BIDS derivatives dataset to
``OUTPUT_DIR/dirconn`` (layout version 1, :doc:`decisions/0003-derivatives-layout`) and keeps its
intermediate files in the work directory (``--work-dir``, default ``OUTPUT_DIR/work``).

The tree
--------

.. code-block:: text

   OUTPUT_DIR/
     dirconn/
       dataset_description.json
       dirconn.toml                                  configuration of the first run
       sub-01.html                                   report of subject 01
       group.html                                    group report (after a group run)
       group/                                        group results of one run
         desc-ssgctr_subjects.tsv
         desc-directionTrgc_stats.tsv
         desc-directionTrgc_values.tsv
         desc-trgcMatrix_zeroMedOff_matrix.tsv
         provenance.json
       logs/
         CITATION.html, .md, .tex, .bib              methods text of the dataset
         run-20261117T094834-12184/                  one directory per run
           dirconn.log
           progress.jsonl
           crash-<task key>.txt                      one per failed task
           crash-design-<plan label>.txt             with [design]: one per plan that failed
           crash-report-<subject>.txt                one per report that failed
           provenance.json
           environment-lock.txt
           dirconn.toml                              effective configuration of this run
           design.json                               with [design]: copy of the design records
         group-run-20261212T081500Z-4312/            one directory per group run
           group.log
           provenance.json                           copy of group/provenance.json
           group_config.toml                         copy of the --config file
       sub-01/
         figures/
           sub-01_desc-summary_overview.json         subject-level reportlets
           sub-01_desc-summary_errors.json
         eeg/
           sub-01_task-rest_run-1_desc-gc_conn.nc
           sub-01_task-rest_run-1_desc-gc_conn.json
           sub-01_task-rest_run-1_desc-gc_edges.tsv
           sub-01_task-rest_run-1_desc-gcrev_conn.nc   controls.time_reversal = true
           sub-01_task-rest_run-1_desc-gcrev_conn.json
           sub-01_task-rest_run-1_desc-gcrev_edges.tsv
           sub-01_task-rest_run-1_desc-trgc_conn.nc
           sub-01_task-rest_run-1_desc-trgc_conn.json
           sub-01_task-rest_run-1_desc-trgc_edges.tsv
           figures/
             sub-01_task-rest_run-1_diagnostics.json
             sub-01_task-rest_run-1_desc-gc_matrix-alpha.json   reportlets of the report
             sub-01_task-rest_run-1_desc-gc_matrix-alpha.svg    (a figure, when it has one)
       sub-02/
         ses-01/                                     only when the input has a session
           eeg/
             ...
     work/
       prepared-<hash>.npz                           prepared-series cache
       prepared-<hash>.json

File names carry the entities of the input recording in the order ``sub ses task acq run``, then
``desc-<desc>``, then the suffix. ``<desc>`` is the method name in ``estimation.methods``, or for
the time-reversal controls (see `The controls of a recording`_) ``<m>rev`` and ``<m>tr`` of a
method ``m`` in ``controls.time_reversal_methods``, with ``trgc`` in place of ``gctr``. The data
type directory is that of the input. With a ``[design]`` section the unit is not a recording but
the pooled recordings of one condition, named after them (see `Paired designs`_).

Dataset files
-------------

``dataset_description.json`` and ``dirconn.toml`` are written by the first run, when they do not exist
yet, and are never rewritten. The description has ``Name`` ``"dirconn derivatives"``,
``BIDSVersion`` ``"1.9.0"``, ``DatasetType`` ``"derivative"``, one ``GeneratedBy`` entry (``Name``
``"dirconn"``, ``Version``, ``CodeURL`` and, inside the Docker image, ``Container`` with ``Type``,
``Tag`` and ``Revision``) and ``"Dirconn": {"DerivativesVersion": "1"}``, which marks the dataset as a
connectivity output, so it is never taken for an input. ``dirconn.toml`` is the configuration that
later runs are checked against (see :doc:`usage`); it can be passed back with ``--config``.

One result
----------

Each method gives three files per recording.

``_conn.nc``
   The full result, a :class:`~dirconn.Connectivity` in NetCDF4 with the axes ``source``,
   ``target``, ``freq`` and ``time`` and its whole provenance (method, parameters, assumption checks,
   data history). It is the source of truth; read it with :meth:`dirconn.Connectivity.from_netcdf`.
   ``values[i, j]`` is the influence of node ``i`` on node ``j``. Excluded frequencies
   (``estimation.exclude_freqs``) are NaN.

``_conn.json``
   The sidecar, readable without dirconn:

   .. list-table::
      :header-rows: 1
      :widths: 25 75

      * - Field
        - Meaning
      * - ``Measure``
        - Method name recorded in the provenance. For ``desc-<m>rev`` it is the method ``m``
          itself, so ``Estimator`` tells the two apart.
      * - ``Directed``
        - Whether ``values[i, j]`` and ``values[j, i]`` differ in general.
      * - ``Estimator``
        - The ``desc`` entity (for example ``gc``, ``gcrev`` or ``trgc``).
      * - ``Parameters``
        - The estimator's parameters, as recorded in the provenance.
      * - ``NodeLabels``
        - Node names, in the order of both axes.
      * - ``NodeKinds``
        - Kind of each node, in the order of ``NodeLabels``: ``cortical`` or ``direct`` for
          region-level inputs, ``sensor`` for sensor-level ones.
      * - ``NodeRegions``, ``NodeHemispheres``
        - Region and hemisphere of each node, in the order of ``NodeLabels`` (the ``region`` and
          ``hemisphere`` of the node's channel, from ``channels.tsv``); ``null`` for a node
          without one.
      * - ``Bands``
        - Band name to ``[low, high]`` in Hz; empty for a method without frequency resolution.
      * - ``SamplingFrequency``
        - Sampling rate in Hz of the prepared series the result was estimated on (after
          ``prepare.resample_hz``).
      * - ``Description``
        - The orientation of the matrix, in words: ``values[i, j]`` is the influence of node
          ``i`` on node ``j``; for a directed antisymmetric result (``Antisymmetric``), the net
          flow from node ``i`` to node ``j``; for an undirected antisymmetric one (``imcoh``), a
          signed value whose sign does not give a direction.
      * - ``Sources``
        - Input files, relative to ``BIDS_DIR`` (absolute when outside it); for a pooled unit,
          those of every recording it concatenates.
      * - ``Statistics``
        - One entry per test: ``Band`` (``"broadband"`` for a method without bands), ``Test``
          (``"surrogate"``, ``"analytic"`` or ``"builtin"``), ``Generator`` (``name``, the null hypothesis
          ``null`` and ``params``, for example the block size), ``NSurrogates``, ``Seed`` and
          ``ObservedHistory``, the data history of the observed value (with the block counts for
          block shuffling). The analytic test gives a single ``"broadband"`` entry with
          ``Generator`` ``{"name": "analytic"}`` and ``NSurrogates`` and ``Seed`` ``null``.
          The built-in test of ``pcmci`` and ``te`` gives a single ``"broadband"`` entry with
          ``Generator`` ``{"name": "builtin", "source": ...}``. Empty when
          ``statistics.test = "none"`` or when the result was not tested (``StatisticsNote``).
          No arrays are stored here.
      * - ``StatisticsNote``
        - Present when a test was configured but the result was not tested, with the reason:
          a time-resolved result on a continuous record, where block shuffling has no time
          points of the result.
      * - ``ValueIsMagnitude``
        - Present for complex-valued measures: the edge table holds magnitudes.
      * - ``Signed``
        - Whether the sign of a value carries meaning: a direction (``trgc`` and the other
          ``<m>tr`` contrasts, ``psi``, ``imcoh``) or the sign of a coupling (``pcmci``). A measure with ``Signed`` false can still have
          small negative estimates (the bias of ``te``), so do not read it as "never negative".
          ``false`` for complex-valued measures, whose table holds magnitudes.
      * - ``Antisymmetric``
        - Whether ``value(j, i) = -value(i, j)`` by construction (``trgc``, ``<m>tr``, ``psi``,
          ``imcoh``): one number per pair, so the net direction is the value itself.
          ``desc-<m>rev`` has the ``Signed``, ``Antisymmetric`` and ``Directed`` of ``m``.
      * - ``Design``
        - Only for the results of a pooled unit (see `Paired designs`_): ``Conditions`` (the two
          values of ``design.conditions``), ``Condition`` (this unit's), ``Plan`` (the ``Label``
          of its plan in the design record), ``File`` (the design record, relative to the
          dataset root), ``Sha256`` (digest of the record's bytes), ``SharedOrder`` and
          ``NKeep``.
      * - ``TaskKey``
        - Key of the task that wrote the result; a later run skips the task when it matches.
      * - ``DirconnVersion``, ``DerivativesVersion``
        - Version of dirconn that wrote the file, and of the layout (``"1"``).

``_edges.tsv``
   Written when ``output.long_table`` is on: one row per ordered pair of distinct nodes and band,
   tab-separated, with the columns

   =============== ==============================================================================
   ``source``      Node the influence comes from.
   ``target``      Node it goes to.
   ``band``        Band name; ``broadband`` for a method without frequency resolution.
   ``value``       The band value, with its sign (magnitude for complex measures). Read back
                   with ``dirconn.io.derivatives.read_edges``, values are bit-identical to
                   the written ones.
   ``p``           Raw p-value of the band's test.
   ``p_adj``       Corrected p-value (``statistics.correction``).
   ``significant`` ``True`` when ``p_adj < statistics.alpha``, else ``False``.
   =============== ==============================================================================

   The test columns are ``n/a`` without a test (``statistics.test = "none"``, and always for the
   time-reversal results ``desc-<m>rev``, ``desc-<m>tr`` and ``desc-trgc``). ``dirconn.io.derivatives.read_edges`` reads the table with ``n/a`` as NaN. A
   time-resolved result (``adtf``, ``tpdc``, ``wdtf``) has one row per pair, band and time point,
   with a ``time`` column (seconds) after ``band``; its correction runs over pairs and time points
   together. On a continuous record with block shuffling (the default) it is not tested and its
   test columns are ``n/a`` (``StatisticsNote`` in the sidecar): block shuffling fits the observed
   value on 5 s blocks, whose time points are not those of the result. Should a test with another
   shape reach the writer, its columns stay ``n/a`` too; ``PValueShape`` in the sidecar's
   ``Statistics`` shows the shape the test had. A frequency-resolved result without bands gives a table with the header only; the
   NetCDF file has the values.

   The three files are written in the order ``_conn.nc``, ``_edges.tsv``, ``_conn.json``. The
   sidecar is written last and atomically: its ``TaskKey`` marks the result as complete, so a task
   that stopped before it is run again.

The controls of a recording
---------------------------

The ``controls`` task of every recording writes

* ``figures/<recording>_diagnostics.json``: ``valid_fraction`` (share of valid samples after
  preparation), ``n_trials``, ``n_times``, ``sfreq``, ``channel_std`` (standard deviation of each
  channel over its valid samples, ``null`` for a channel without any), ``spectral`` (the spectral
  dynamic range per channel and band, ``null`` when ``controls.spectral_range_check`` is off),
  ``checks`` (the assumption checks drawn from it, with ``name``, ``status``, ``detail`` and
  ``value``), ``order_selection`` (the criterion curves of the order selection, ``null`` for a
  fixed order), ``task_key`` and, for a pooled unit only, ``design`` (the unit's ``Design``
  block, as in the sidecars);
* with ``controls.time_reversal``, after the diagnostics, two results for every method ``m`` of
  ``controls.time_reversal_methods`` (default ``["gc"]``), in that order, none of them tested:

  ``desc-<m>rev``
     The estimation layer: ``m`` fitted on the record reversed in time, with the options of
     ``[estimation.<m>]`` and always at the model order of the fit on the record itself (the
     order is not selected again on the reversed data). Its provenance keeps the method name
     ``m`` and records a ``time_reversed_input`` step; the sidecar's ``Estimator`` is
     ``<m>rev``. By default this is ``desc-gcrev``, new in dirconn 0.3.0.
  ``desc-<m>tr``, ``desc-trgc`` for gc
     The contrast layer: ``(F_ij - F_ji) - (R_ij - R_ji)`` at every frequency, with ``F`` the
     fit of ``m`` on the record and ``R`` the ``desc-<m>rev`` fit
     (:func:`dirconn.methods.time_reversal.time_reversed_contrast`). It is signed and
     antisymmetric with a NaN diagonal: a positive ``value[i, j]`` means that the net flow
     ``i -> j`` is larger in the data than in their time reversal, as a lagged influence
     ``i -> j`` predicts, while an instantaneous mixture adds the same to both brackets and
     cancels.
     A frequency-resolved contrast (``ssgctr``) is reduced to the bands with
     ``estimation.reduce``, which is then limited to ``"mean"`` and ``"median"`` so that the band
     values stay antisymmetric. ``desc-trgc`` has the values of :class:`~dirconn.TRGC`, bit for
     bit; its provenance is that of the gc fit with the method ``"trgc"`` and a
     ``time_reversed_contrast`` step.

  ``F`` is fitted again in the controls task, with the same options and order as the
  ``desc-<m>`` result (and equal to it bit for bit), so ``m`` does not have to be in
  ``estimation.methods``: ``F`` is then not written. Options that make ``m`` fail make the
  controls task fail too. The sidecar of the last contrast written marks the task as done.

The participant report shows ``desc-trgc`` as the time-reversal control; the other time-reversal
results are not shown in the report.

Paired designs
--------------

With a ``[design]`` section (:doc:`configuration`; an example in :doc:`usage`) the recordings are
first planned in *plans*, one per group of a subject's recordings that agree in every entity
except ``design.condition_entity`` and ``design.combine_over``, and in data type. In a plan the
recordings of each condition are concatenated into one *pooled unit*, both units are cut to the
same number of valid samples ``n_keep`` and fitted at one shared model order. The tasks then run
on the pooled units instead of the recordings, and their files are named after the pooled
entities: the condition entity keeps the condition, and ``task`` becomes
``design.combined_task_label`` when it is pooled. With the example of :doc:`usage`
(``condition_entity = "acq"``, ``combine_over = ["task", "run"]``):

.. code-block:: text

   OUTPUT_DIR/dirconn/
     sub-01/
       sub-01_design.json                                     the design record
       eeg/
         sub-01_task-pooled_acq-MedOff_desc-ssgc_conn.nc
         sub-01_task-pooled_acq-MedOff_desc-ssgc_conn.json
         sub-01_task-pooled_acq-MedOff_desc-ssgc_edges.tsv
         sub-01_task-pooled_acq-MedOff_desc-gcrev_conn.json   (and .nc, _edges.tsv)
         sub-01_task-pooled_acq-MedOff_desc-trgc_conn.json
         sub-01_task-pooled_acq-MedOff_desc-ssgcrev_conn.json
         sub-01_task-pooled_acq-MedOff_desc-ssgctr_conn.json
         sub-01_task-pooled_acq-MedOn_desc-...                  the same for MedOn
         figures/
           sub-01_task-pooled_acq-MedOff_diagnostics.json
           sub-01_task-pooled_acq-MedOn_diagnostics.json

A recording without the condition entity, or with a value that is not in ``design.conditions``,
is outside the design: it is not analysed, and it is logged and listed under ``design.ignored``
in ``provenance.json``.

The design record
~~~~~~~~~~~~~~~~~

Every run writes one design record per subject and session,
``sub-XX/sub-XX_design.json`` or ``sub-XX/ses-YY/sub-XX_ses-YY_design.json``, before any task
runs, with every plan of that subject and session, skipped ones included. It is a JSON object with
``AnalysisHash`` (the configuration's analysis hash), ``DirconnVersion``, ``Excluded`` (the
recordings of this subject and session left out by ``input.exclude``, each with ``Label`` and
``Reason``, sorted by ``Label``; ``[]`` when none) and ``Plans``, the plans sorted by their
``Label``. It is written atomically with sorted keys, an indent of 2 and LF line
endings and holds no time stamp, so the same plans give the same bytes on every platform; the
``Design.Sha256`` of the sidecars is the digest of these bytes. Each plan has the keys

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Content
   * - ``Label``
     - The group's entities and data type, for example ``sub-01_datatype-eeg`` (or
       ``sub-01_task-rest_datatype-eeg`` when ``task`` is not pooled); the sidecars' ``Design.Plan``.
   * - ``Subject``, ``Session``
     - Subject and session labels (``Session`` ``null`` without one).
   * - ``SamplingFrequency``
     - Sampling rate of the prepared recordings in Hz; ``null`` when none was prepared.
   * - ``Conditions``
     - One entry per condition, in the order of ``design.conditions``: ``Condition``;
       ``Members``, the recordings concatenated in discovery order, each with ``Label``,
       ``Entities``, ``Sha256``, ``NTimes`` and ``NValid`` (samples and valid samples after
       preparation); ``Dropped``, the recordings left out because no valid sample remained after
       preparation, each with ``Label`` and ``Reason``; ``NValidBefore`` and ``NValidAfter``, the
       valid samples of the condition before and after the cut; ``Order``, the order selected on
       this condition's cut data (or the fixed ``estimation.order``). When the planning stopped
       before the recordings were prepared (a missing condition, an error), ``Members`` lists
       every recording of the condition and the counts are ``null``.
   * - ``Compatibility``
     - ``null`` when the recordings are compatible, otherwise what differs (see below).
   * - ``NKeep``
     - The valid samples kept in each condition, the smaller of the two ``NValidBefore``.
   * - ``SharedOrder``
     - The order both conditions are fitted with, the larger of the two ``Order``.
   * - ``SharedOrderSelectionFrom``, ``Criterion``
     - The condition whose order selection gave ``SharedOrder`` (the first in
       ``design.conditions`` when both selected it) and the criterion; ``null`` for a fixed order.
       The results of *both* conditions carry this one selection, with its criterion curves, in
       their provenance and diagnostics file, so for the other condition these curves come from
       the other condition's data.
   * - ``Skipped``
     - ``null`` for a plan that gives pooled units, otherwise the reason (below).

Every count (``NTimes``, ``NValid``, ``NValidBefore``, ``NValidAfter``, ``NKeep``) has a sibling
ending in ``Seconds``, the count divided by ``SamplingFrequency``, not rounded (``null`` when the
rate is unknown). A skipped plan gives no pooled unit, and its reason starts with

``missing condition``
   One condition has no recording, or none with valid samples, in the group.
``incompatible:``
   The recordings of the group differ: a recording that is not continuous (``segmentation``),
   the sampling rate, the number of nodes, a node's ``name``, ``node_kind``, ``region``,
   ``hemisphere`` or ``type`` (in order, the node counted from 0), or the ``units`` or ``type``
   of a node in ``channels.tsv``. The recordings are never resampled to make them agree.
   ``Compatibility`` holds the same text without the prefix.
``too little valid data:``
   ``NKeep`` is below ``design.min_valid_seconds``, for example
   ``too little valid data: 59.9 s < 60 s`` (the seconds rounded down to one decimal).
``error:``
   A recording could not be read, prepared or planned: ``error: <type>: <message>``. This plan
   counts as a failed task (exit code 1) and leaves ``crash-design-<plan label>.txt`` with the
   traceback in the run directory; with ``execution.fail_fast`` the run stops before any task.
   The other reasons are logged as warnings and do not change the exit code.

The task key of a pooled unit covers its condition and the input files of every recording of its
plan, both conditions, so a changed file of one condition redoes the other condition too (its
``n_keep`` and shared order may change). A pooled task also counts as done only when its marker
file carries the unit's current ``Design`` block: any change of a subject's design record, such
as a changed ``Sha256`` after another plan of the same subject and session changed, runs every
pooled unit of that record again. When a plan is skipped while results of its pooled units from
an earlier run are still in place, the run logs a warning naming them; they are never deleted, and
their ``Design.Sha256`` no longer matches the record.

Group results
-------------

``dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE`` (see :doc:`usage`) writes the tables of
one group-level run to ``OUTPUT_DIR/dirconn/group``, the page ``group.html`` next to it and its
log, provenance and configuration copy to ``logs/group-run-<UTC start time>-<pid>/``. It writes
nothing below ``sub-*`` and never writes ``dirconn.toml``. Every file name carries a ``desc``
entity built from the names of the configuration: a ``[[group.family]]`` or ``[[group.matrix]]``
``name``, a measure label (``<desc>``, ``<desc>Reverse``, ``<desc>Net``) or a test label
(``zero<c>``, ``<a>Minus<b>``), all letters and digits.

Every table is tab-separated with ``n/a`` for a missing value and LF line endings, as the
``_edges.tsv`` files are; floats are written in their shortest form that reads back to the same
bits. Read them as :func:`~dirconn.io.derivatives.read_edges` reads an edge table: ``n/a`` as the
only missing value and every label column as text, so a node named ``NA`` or ``1`` keeps its name.

``group/desc-<measure>_subjects.tsv``
   The values of one measure, one row per subject, condition, band and ordered node pair; one
   file per measure of the whole configuration. Columns: ``participant_id`` (``sub-<label>``),
   ``session``, ``condition``, ``plan``, ``source``, ``target``, ``source_region``,
   ``target_region``, ``source_hemisphere``, ``target_hemisphere`` (from the sidecar's
   ``NodeLabels``, ``NodeRegions`` and ``NodeHemispheres``), ``band``, ``value`` and ``excluded``
   (``excluded_node`` when the source or the target is in the ``exclude_nodes`` table of that
   participant). A subject whose plan was skipped, and a condition without a usable result, have
   no row here; the reason is in ``provenance.json``.

``group/desc-<family>_values.tsv``
   The subject values of one ``[[group.family]]`` block after the hemisphere pooling, which the
   paired plots of the report draw. Columns: ``measure`` (as written in the configuration),
   ``participant_id``, ``condition``, ``hypothesis`` (``"<source region>-><target region>"``, or
   the node pair with ``hemispheres = "none"``), ``source_region``, ``target_region``, ``source``,
   ``target``, ``side`` (``ipsi``, ``contra`` or ``none``), ``value`` (the arithmetic mean over
   the available node pairs), ``pairs`` (the pairs that entered the mean, ``"<source>><target>"``,
   sorted and joined by ``;``) and ``reason`` (set only when there is no value).

``group/desc-<family>_stats.tsv``
   The tests of one ``[[group.family]]`` block, one row per measure, test and hypothesis.
   Columns: ``family_id`` (``"<family>/<side>/<measure>/<test>"``, the identifier of the
   correction family), ``family``, ``index`` (the row's number in its correction family, from 1),
   ``family_size`` (the rows of that family with a p-value), ``side``, ``measure``, ``test``,
   ``hypothesis``, ``source_region``, ``target_region``, ``source``, ``target``, ``n``,
   ``n_zero``, ``n_ties``, ``method`` (``exact`` or ``asymptotic``), ``median``, ``q1``, ``q3``,
   ``mean``, ``p``, ``p_adj``, ``rbc`` (the rank-biserial correlation), ``correction`` and
   ``exploratory``. A hypothesis with fewer than five subjects has only ``n``; one whose
   differences are all zero has no ``method``, ``p`` and ``rbc``. A row without ``p`` is outside
   its correction family and has no ``p_adj``.

``group/desc-<matrix>_<test>_matrix.tsv``
   One panel of a ``[[group.matrix]]`` block, one file per test. Columns: ``i``, ``j`` (the
   positions of ``source`` and ``target`` in the node order, from 0), ``source``, ``target``,
   ``n``, ``n_zero``, ``n_ties``, ``method``, ``median``, ``q1``, ``q3``, ``mean``, ``p``,
   ``p_adj`` and ``rbc``. The rows are the whole N x N panel in row-major order, the diagonal
   included (``n`` is 0 there, every other column is missing). Only the cells ``i < j`` are
   tested and corrected; a cell ``i > j`` mirrors the cell ``[j, i]``: ``p``, ``p_adj``, ``n``,
   ``n_zero``, ``n_ties`` and ``method`` are the same, ``median``, ``mean`` and ``rbc`` are
   negated, and ``q1`` and ``q3`` swap places under the negation. A mirrored zero is written as
   ``-0.0``.

``group/provenance.json``
   What the run read and what it left out (``json.dumps(sort_keys=True, indent=2)``):

   .. list-table::
      :header-rows: 1
      :widths: 20 80

      * - Key
        - Content
      * - ``Inputs``
        - One entry per result used: ``Participant``, ``Session``, ``Condition``, ``Desc``,
          ``Sidecar``, ``Sha256``, ``Edges``, ``EdgesSha256`` and ``TaskKey``; the paths are
          relative to the derivatives root.
      * - ``AnalysisHash``
        - The analysis hash shared by every design record the run read.
      * - ``DesignRecords``
        - One per subject: ``Participant``, ``Plan``, ``Path`` and ``Sha256``.
      * - ``GroupConfigHash``
        - Hash of the ``[group]`` section (see :doc:`configuration`).
      * - ``ExcludeNodes``
        - ``Path`` (resolved, machine-specific), ``Written`` (as written in the configuration)
          and ``Sha256`` of the table's bytes; ``null`` without ``exclude_nodes``.
      * - ``Versions``
        - Versions of dirconn, Python, numpy, scipy and pandas.
      * - ``Tests``
        - One entry per test: for a family ``FamilyId``, ``Hypothesis``, ``Included`` (the
          participants of the test vector) and ``Excluded`` (participant to reason); for a matrix
          ``Matrix``, ``Test``, ``Included`` and ``Excluded``.
      * - ``Excluded``
        - ``Subjects`` (participant to the ``design_skipped`` text), ``Results`` (``Participant``,
          ``Condition``, ``Desc``, ``Reason`` of every missing or stale result), ``Nodes`` (the
          rows of the ``exclude_nodes`` table that were used) and ``Tests`` (participant to the
          distinct reasons with which it was left out of some test).
      * - ``IgnoredSections``
        - The other top-level sections of the configuration file, which the group level ignores.
      * - ``Argv``, ``Started``, ``Finished``
        - The command line, and the start and end in ISO 8601, UTC.

Why a subject is left out
~~~~~~~~~~~~~~~~~~~~~~~~~

The reasons are a fixed vocabulary; the report explains each of them on the page.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Reason
     - Meaning
   * - ``design_skipped: …``
     - The participant level skipped the subject's plan; the text of the design record follows.
   * - ``missing_result``
     - The participant level wrote no result for this condition and measure.
   * - ``stale_result``
     - The result no longer matches its design record (``Design.Sha256``): the participant level
       was rerun for other subjects only. Rerun it for this subject.
   * - ``no_edge``
     - No node pair of the hypothesis has a value for this subject.
   * - ``hemisphere_mismatch``
     - The two conditions of a paired test do not have the same available node pairs, so the
       difference would mix different pairs.
   * - ``excluded_node``
     - Every node pair of the hypothesis touches a node of the ``exclude_nodes`` table.

A subject can be left out of one test and used in another: the reasons are per test, which is why
``Tests`` in the provenance and the completeness matrix of the report list them per test. A family
with ``hemispheres = "none"`` that has no node pair at all produces no ``Tests`` entry; its
subjects then appear only under ``Excluded``.

How ``group/`` is replaced
~~~~~~~~~~~~~~~~~~~~~~~~~~

A group run never adds to an older ``group/``: a directory always holds the output of one
configuration. The run writes everything into ``group.tmp-<pid>/``, renames the old ``group/`` to
``group.old-<pid>/``, renames the new directory to ``group/`` and deletes the old one;
``group.html`` is written to a temporary name and moved into place. Therefore:

* **Two group runs on one output directory at the same time are not supported.** Between the two
  renames there is a short moment without a ``group/``.
* After a failure before the swap, the old ``group/`` is untouched and ``group.tmp-<pid>/`` stays
  for inspection. You may delete it. A run logs a warning for each ``group.tmp-*`` and
  ``group.old-*`` of another process that it finds, and leaves it in place.
* If a file of ``group/`` is held open (as Windows does for an open file), the replacement fails:
  the command stops with exit code 2, ``group/`` is unchanged, ``group.log`` names the directory
  and the new outputs wait in ``group.tmp-<pid>/``. Close the file and run again.
* If ``group/`` is missing while a ``group.old-*`` exists, an earlier run stopped between its two
  renames and that directory may be the only complete copy. The run refuses to start and asks you
  to rename it back to ``group/`` or to delete it.

The group run directory
~~~~~~~~~~~~~~~~~~~~~~~

``logs/group-run-<UTC start time>-<pid>/``, the start time as ``YYYYmmddTHHMMSSZ`` with ``-2``,
``-3``, ... appended when a run of the same process started in the same second. It holds
``group.log`` (debug level; stderr shows what ``-v`` asks for), a copy of ``provenance.json`` and
``group_config.toml``, the bytes of the ``--config`` file. A report that could not be written
leaves ``crash-report-group.txt`` here. **Keep the run directory of the run that wrote**
``group/``: ``group.html`` is built from it.

``group.html``
~~~~~~~~~~~~~~

The group report, one self-contained page with inline CSS and SVG, no script and no external
resource except the DOI links. It is written after every group run, from the tables of ``group/``
and ``group/provenance.json``: it computes no statistic, every number on the page is read from a
file. Its seven sections are summary, completeness, family results, paired values, matrices,
methods and limitations. ``alpha`` of the ``[group]`` section drives the stars and the counts of
significant tests only.

The page needs the configuration of the run that wrote ``group/``. It looks through the
``logs/group-run-*`` directories that kept a ``group_config.toml``, newest first, and takes the
first one whose ``provenance.json`` copy is byte-identical to ``group/provenance.json``: that run
wrote ``group/``. If no directory holds such a copy, it takes the newest ``group_config.toml``
whose ``GroupConfigHash`` is the hash that ``group/provenance.json`` records, and goes on to the
next one when a copy does not match or cannot be read. The footer of the page always says which
run directory the configuration came from, and whether its ``provenance.json`` copy matched.

If no run kept a ``group_config.toml``, or none of them has the recorded hash, the report is
refused: :class:`~dirconn.reports.group.GroupReportError`, with the recorded hash, the hashes that
were found, and the advice to keep the run directory of the run that wrote ``group/`` or to run
the group level again. The command then exits with code 1 and leaves the tables in place. The
configuration decides ``alpha``, the stars, the order of the blocks and one sentence of the
limitations, so a configuration of another run would put wrong numbers on the page.

Numbers
~~~~~~~

The tests are :func:`~dirconn.stats.signed_rank.signed_rank_test` (Wilcoxon signed-rank, fixed
parameters) and the correction is :func:`~dirconn.stats.signed_rank.adjust`. Against the
hand-written ds004998 analysis the adjusted p-values are bitwise equal wherever the Wilcoxon
p-value is exact. With an asymptotic p-value (a zero difference, a tie, or more than 50 subjects)
the largest adjusted value of a Benjamini-Hochberg family can differ by one unit in the last
place: dirconn keeps ``p_adj >= p`` for that value, while ``p * m / m`` can round one unit below
``p``.

Graph results
-------------

``dirconn-graph`` (see :doc:`usage`) and :func:`~dirconn.io.graph_derivatives.write_graph_result`
write one result as four files in ``OUTPUT_DIR/dirconn/sub-<label>[/ses-<label>]/<datatype>/``. The
dataset root is the root of ``dirconn-bids``; ``dataset_description.json`` is written only if it does
not exist. ``<desc>`` is ``graph`` unless ``--desc`` gives another value. The rules are G3-1 to G3-10
of :doc:`decisions/0008-graph-analysis`.

``*_desc-<desc>_metrics.tsv``
   The table of :class:`~dirconn.graph.GraphTestResult`, with the same columns in the same order:
   ``metric, density, null, role, observed, null_mean, null_sd, z, p, p_adj, p_min, n_valid,
   status``. One ``primary`` row for each metric and density (all of them corrected together), and
   one ``descriptive`` row for each metric: the AUC, with ``density``, ``null_sd``, ``z``, ``p``,
   ``p_adj`` and ``p_min`` empty. A missing value is ``n/a``.
``*_desc-<desc>_nodes.tsv``
   Node-level metrics on the same thresholded graphs, one row for each node, metric and density:
   ``node, metric, definition, density, value, status``. They have no p-value. ``definition`` names
   the formula (:func:`~dirconn.graph.metric_definition`): for example ``clustering_und_bin`` or
   ``clustering_dir_wei``. A directed graph has ``in_degree`` and ``out_degree``, never ``degree``.
``*_desc-<desc>_null.nc``
   ``null_values``, dims ``metric, density, replicate`` (NetCDF4, engine ``netcdf4``). The AUC of
   each replicate is not stored: :func:`~dirconn.io.graph_derivatives.rebuild_null_auc` computes it
   (trapezoid over ascending density; NaN if a replicate is NaN at one density or more). Do not use
   the spread of the null AUC to test the observed AUC.
``*_desc-<desc>_metrics.json``
   The sidecar, written last: it marks the result as complete. Its fields:

   - ``inputs``: ``path``, ``resolved`` and ``sha256`` of ``matrix``, ``labels`` and ``lut`` (null
     when not given);
   - ``command``, ``read_connectome``, ``graph_test``: the command line and all arguments;
   - ``graph`` and ``nodes``: the graph type and the node labels in matrix order (``index``,
     ``name``, and ``region``, ``hemisphere``, ``atlas``, ``x``, ``y``, ``z`` in metres when known);
   - ``metric_definitions`` and ``metric_settings``: the formula key of each graph-level metric at
     each density, and ``normalize`` and ``length``;
   - ``mixing``: the mixing diagnostics of each density; ``warnings``: the warning texts;
   - ``auc_rule``: the rule above; ``reproduce``: the random streams, constants and inputs that
     rebuild the per-replicate diagnostics, which are not written;
   - ``files``: name and SHA-256 of the three data files, and the NetCDF engine and format;
   - ``software``: the versions of Python, dirconn, numpy, scipy, pandas, xarray, networkx,
     netCDF4, the netCDF-C and HDF5 libraries, and the platform.

To draw a node-level value on the cortex, select one metric and one density and pass a
``{name: value}`` mapping to :func:`~dirconn.viz.region_values`; the node names must end in ``-lh``
or ``-rh``::

    nodes = read_graph_table(path)
    values = nodes.query("metric == 'degree' and density == 0.2").set_index("node")["value"]
    region_values(values)

The report and the methods text
-------------------------------

``sub-XX.html``
   The report of subject ``XX`` (:doc:`report`), written after every participant run and by
   ``--reports-only``. One self-contained file; it is built from the other files of the dataset and
   can be deleted and rebuilt.

``<recording>_desc-<desc>_<name>.json`` and ``.svg``
   One *reportlet*, a figure or a table of the report, in the recording's ``figures`` directory
   (``desc`` is a method name or ``prep``, ``diag`` or ``trgc``). The subject-level reportlets
   (``desc-summary``: ``overview`` and ``errors``) are in ``sub-XX/figures`` with the label
   ``sub-XX``. The JSON has ``name``, ``section``, ``desc``, ``title``, ``caption``, ``status``
   (``pass``, ``warn``, ``fail`` or ``info``), ``table`` (rows, or ``null``) and ``data``; the SVG
   is the figure. They are replaced whenever the report is built.

``logs/CITATION.html``, ``.md``, ``.tex``, ``.bib``
   The methods paragraphs for a manuscript and their references, in four formats: what the pipeline
   did (the configuration, the selected model orders, the parameters dirconn filled in, the tests and
   controls). They cover every subject of the dataset and are replaced by every run and by
   ``--reports-only`` and ``--boilerplate-only``.

``crash-report-<subject>.txt``, ``crash-report-citation.txt``
   The traceback of a report or of the methods text that could not be written, in the run directory
   (``logs/run-<time>-<pid>/``), or in ``logs/reports-<time>-<pid>/`` for ``--reports-only`` and
   ``--boilerplate-only``. They exist only when something failed.

The run directory
-----------------

Every run creates ``logs/run-<start time>-<pid>/``, the start time in UTC as ``YYYYmmddTHHMMSS``,
with ``-2``, ``-3``, ... appended when a run of the same process started in the same second. Runs
never share files, so jobs writing to the same output directory do not overwrite each other's logs.

``dirconn.log``
   The log of the run at debug level (stderr shows what ``-v`` asks for). Messages emitted inside
   worker processes (``--nprocs`` above 1) do not reach this file; the task outcomes are logged by the
   main process.
``progress.jsonl``
   One JSON object per task, appended when the task ends: ``key``, ``label`` (``<unit>:<method>``
   or ``<unit>:controls``, the unit being a recording or a pooled unit), ``status`` (``done``, ``skipped`` or ``failed``), ``seconds``,
   ``crash`` (the crash file name, or ``null``) and ``finished`` (UTC time).
``crash-<key>.txt``
   For each failed task: its label, its payload and the traceback.
``crash-design-<plan label>.txt``
   With ``[design]``, for each plan skipped with an ``error:`` reason: the plan label, the reason
   and the traceback. The run counts it as a failed task labelled ``<plan label>:design``.
``design.json``
   With ``[design]``, a copy of the design records written by this run, as one JSON object from
   the path of each record (relative to the dataset root) to its content. The records in
   ``sub-XX/`` are the ones the sidecars point to; this copy only keeps what the run saw.
``provenance.json``
   Written when the run ends, with the keys

   .. list-table::
      :header-rows: 1
      :widths: 20 80

      * - Key
        - Content
      * - ``command``
        - The command line, as a list.
      * - ``started``, ``finished``
        - Start and end in ISO 8601, UTC.
      * - ``hostname``, ``platform``, ``python``
        - The machine, the operating system and the Python version.
      * - ``versions``
        - Versions of Python, dirconn and the installed scientific packages it records.
      * - ``image``
        - ``tag`` and ``revision`` of the Docker image (from ``DIRCONN_IMAGE_TAG`` and
          ``DIRCONN_BUILD_REVISION``); outside it ``{"tag": null, "revision": null}``.
      * - ``git``
        - Commit of the dirconn source tree for a source install, otherwise ``null``.
      * - ``inputs``
        - One entry per recording: ``label``, ``files`` (absolute paths with ``/``: the data file
          and its data companions such as ``.eeg`` and ``.vmrk``, then the ``.json`` sidecar,
          ``channels.tsv`` and ``events.tsv`` when present) and ``sha256``, one digest over all of
          them in that order (each file's name and length, then its bytes). With ``[design]``
          these are still the recordings, not the pooled units.
      * - ``excluded``
        - The recordings left out by ``input.exclude``, each with ``label`` and ``reason``.
      * - ``design``
        - Only with ``[design]``: ``records`` (paths of the design records written, relative to
          the dataset root), ``skipped`` (``plan`` and ``reason`` of every skipped plan),
          ``ignored`` (``label`` and ``reason`` of every recording outside the design) and
          ``units``, one entry per pooled unit sorted by ``Label``: ``Label``, ``Plan``,
          ``Sha256`` (the unit's digest, which its task keys are built from) and ``Members``,
          the labels of the recordings it concatenates in discovery order, whose files are in
          ``inputs``. The report reads the overview of a pooled unit from here.
      * - ``config_hash``, ``analysis_hash``
        - Hashes of the configuration (see :doc:`configuration`).
      * - ``resources``
        - ``nprocs``, ``omp_nthreads``, ``mem_mb`` and ``work_dir``.
      * - ``tasks``
        - Counts ``done``, ``skipped`` and ``failed`` (plans that failed included).
``environment-lock.txt``
   The installed Python distributions as sorted ``name==version`` lines; inside the Docker image a
   copy of the image's ``/opt/environment-lock.txt``.
``dirconn.toml``
   The effective configuration of this run (``--config`` with the ``--set`` overrides applied),
   which may differ from the dataset's in its ``output`` and ``execution`` sections.

The work directory
------------------

``prepared-<hash>.npz`` and its ``.json`` sidecar hold a prepared record (data, masks, channels,
history), shared by the tasks of the recording within and across runs (with ``[design]`` the
planning prepares every recording in the main process, and the tasks of the pooled units read the
prepared recordings from here and concatenate them again). The hash covers the input
files, the ``prepare`` section, ``input.node_kinds``, the dirconn version and the events file, and an
unreadable entry is recomputed. Nothing in the dataset refers to the work directory; it can be
deleted.
