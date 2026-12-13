Pipeline configuration
======================

What ``dirconn-bids`` computes is set by one TOML file, given with ``--config`` (see :doc:`usage`).
Every key is optional: an omitted key takes its default, and a file with only

.. code-block:: toml

   [estimation]
   methods = ["gc", "pdc"]

is a complete configuration. Unknown keys and sections are errors, and so are values of the wrong
type or out of range. ``dirconn-bids validate-config FILE`` checks a file without running anything
and prints its hash.

The file
--------

* **Sections.** ``[input]``, ``[prepare]`` (with ``[prepare.lock]``), ``[estimation]`` (with
  ``[estimation.bands]``, the optional ``[estimation.freqs]`` and one sub-table per method),
  ``[statistics]``, ``[controls]``, ``[output]``, ``[execution]`` and the optional ``[design]``,
  plus the top-level ``schema_version``. The optional ``[group]`` section (with its
  ``[[group.family]]`` and ``[[group.matrix]]`` blocks) belongs to the group level: the
  participant level drops it before it validates the file, so one file serves both levels.
* **No null in TOML.** TOML has no null value, so the nullable fields (``prepare.resample_hz`` and
  ``input.description``) are switched off with the string ``"null"`` (any case), in the file or with
  ``--set key=null``. The configuration that dirconn writes back (``dirconn.toml`` in the output)
  uses the same string. ``estimation.freqs`` is unset by default and is written back as
  ``freqs = "null"``; it is switched on (a ``[estimation.freqs]`` sub-table) or off in the file
  only. ``--set estimation.freqs.<field>=...`` changes a grid that is set. The same holds for the
  ``[design]`` section: unset, it is written back as the top-level ``design = "null"``, and
  ``--set design.<field>=...`` changes a design that is set.
* **Per-method options.** A sub-table of ``[estimation]`` that is not one of its fields holds the
  keyword arguments of the estimator of that name:

  .. code-block:: toml

     [estimation]
     methods = ["gc"]

     [estimation.gc]
     method = "state_space"

  It is stored as ``estimation.params.gc.method``. Options may be given only for methods listed in
  ``estimation.methods`` and, with ``controls.time_reversal`` set, in
  ``controls.time_reversal_methods`` (whose time reversal uses them); an option the estimator does
  not have makes its task fail.
  ``dirconn-bids list-methods`` lists the method names, and :doc:`api` the options of each
  estimator. ``estimation.order`` and ``estimation.order_max`` are passed as ``order`` and
  ``max_order`` to the estimators that have these options, unless the sub-table sets them.
* **Checks across sections.** With ``prepare.resample_hz`` set, every band's upper edge must lie below
  half of it (the Nyquist frequency), and ``estimation.freqs`` must not end above it.
  ``statistics.test = "analytic"`` is refused when
  ``estimation.methods`` lists a frequency-resolved method (see ``statistics.test``).

Hashes
------

``config_hash`` (printed by ``validate-config`` and recorded in ``provenance.json``) is a digest of
the whole configuration. ``analysis_hash`` covers only the sections that change the numbers:
``prepare``, ``estimation``, ``statistics`` and ``controls``, plus ``input.exclude`` when it is not
empty and ``design`` when it is set. It is part of every task key, and an
output directory refuses a run whose analysis hash or ``input`` section differ from the ones it was
created with; ``output`` and ``execution`` may change between runs (see :doc:`usage`).

``[group]`` is in neither hash: it is dropped before the participant configuration is validated.
It has a hash of its own, the *group configuration hash*, which ``validate-config`` prints as a
second line ``OK group <hash>`` and a group run records in ``group/provenance.json`` under
``GroupConfigHash``. The ``exclude_nodes`` path enters it as written in the file, so the hash does
not depend on where the file lies.

Fields
------

Types are TOML types; a list of two numbers is written ``[4.0, 8.0]``.

``schema_version``
   Integer, default ``1``. Version of the configuration format; only 1 is accepted.

``[input]``: what is read
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``input.level``
     - ``"roi"`` or ``"sensor"``
     - ``"roi"``
     - ``"roi"`` reads the region-level series of the dirconn derivatives below
       ``BIDS_DIR/derivatives``; ``"sensor"`` reads the raw recordings.
   * - ``input.datatypes``
     - list of strings
     - ``["meg", "eeg", "ieeg"]``
     - BIDS data types searched.
   * - ``input.node_kinds``
     - list of strings
     - ``["cortical", "direct"]``
     - Kinds of region-level nodes kept (the ``node_kind`` column of ``channels.tsv``; ``direct``
       is a recorded channel such as an LFP contact). At least two nodes must remain. Ignored at
       ``level = "sensor"``.
   * - ``input.description``
     - string or ``"null"``
     - ``"DK"``
     - The ``desc`` entity of the region-level files (the parcellation); ``"null"`` accepts any.
       Ignored at ``level = "sensor"``.
   * - ``input.exclude``
     - list of tables
     - none
     - Recordings left out of the run, one ``[[input.exclude]]`` table each, with the keys
       ``sub`` (required), ``ses``, ``task``, ``acq``, ``run`` and ``reason`` (required). An entry
       must name every entity of the recording (values with or without their prefix) and match
       exactly one recording of the dataset at this level, data types and description; zero or
       several matches stop the run with exit code 2. The match is made before
       ``--participant-label`` and the other filters, so an entry stays valid when only some
       participants are run. Each excluded recording and its reason are written to the run
       provenance, and a non-empty list is part of the analysis hash.

``[prepare]``: preparation before estimation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The steps run in this order: padding of the bad segments, cleaning, resampling, z-score, event
lock. Each is recorded in the data history that every result carries in its provenance.

Cleaning runs when ``keep_annotations`` is set, ``reject_robust_z`` is not ``"null"`` or
``min_valid_run_seconds`` is positive. It needs ``bad_segments = "mask"`` and a continuous record,
and runs spike rejection, then short-run removal, then crops the record to the span from its first
to its last valid sample. A record with no valid sample left fails its task with a message; the
other recordings run on. Without cleaning nothing is cropped, as in dirconn 0.2.

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``prepare.resample_hz``
     - number > 0, or ``"null"``
     - ``250.0``
     - Target sampling rate in Hz; ``"null"`` keeps the recorded rate, and so does a rate equal to
       it. The ratio to the recorded rate must be exactly representable as a fraction with a
       denominator up to 10000, otherwise the task fails and names the nearest possible rate.
       After resampling, the samples within the filter's half-length of a bad segment are
       invalid. The filter transients at both ends of the record (and of every epoch) are cut
       off rather than masked: ``guard_samples`` samples go from each end, ``tmin`` moves later by
       the same time, and the times of the remaining samples are unchanged (10 samples, 40 ms, when
       downsampling to 250 Hz). A record without bad segments therefore carries no mask after
       resampling. Data that is already epoched gets shorter epochs: -1 to 1 s at 1000 Hz becomes
       -0.96 to 0.96 s at 250 Hz. The resample entry of the data history records
       ``guard_samples`` and the new ``tmin``.
   * - ``prepare.zscore``
     - boolean
     - ``true``
     - Standardise each channel over its valid samples. A channel with zero variance makes the
       task fail.
   * - ``prepare.bad_segments``
     - ``"mask"`` or ``"ignore"``
     - ``"mask"``
     - ``"mask"`` leaves the ``BAD_`` annotations (and the resampling guards around them) out of the
       estimate through the validity mask (see :doc:`masks`); methods without mask support then refuse the
       record (``supports_mask`` in ``list-methods``). ``"ignore"`` drops the mask after
       resampling, so every method runs and the bad samples enter the estimate: at
       ``input.level = "sensor"`` the recording is read without the ``BAD_`` mask, so these are
       the samples as recorded. A region-level file stores its bad samples as NaN, and the
       recorded values cannot be recovered from it; in ``"ignore"`` mode they enter the estimate
       as zeros.
   * - ``prepare.pad_bad_seconds``
     - number >= 0
     - ``0.0``
     - Extra seconds masked on both sides of every bad segment (``"mask"`` mode only).
   * - ``prepare.keep_annotations``
     - list of strings
     - ``[]``
     - Description prefixes of the annotations whose samples are analysed, for example
       ``["rest"]``; every other sample is masked. Empty keeps every sample. ``"mask"`` mode only,
       at both levels (a region-level file keeps the annotations passed to ``write_roi_bids``).
   * - ``prepare.bad_annotations``
     - list of strings
     - ``["BAD"]``
     - Description prefixes of the annotations whose samples are masked (``"mask"`` mode only).
       Matching is case-sensitive: ``bad_...`` is not matched unless listed. An annotation covers
       the samples from ``floor((onset - first_time) * sfreq)`` to
       ``ceil((onset - first_time + duration) * sfreq)``, so every sample it touches; this differs
       from MNE's ``reject_by_annotation``, which rounds both ends.
   * - ``prepare.reject_robust_z``
     - number > 0 or ``"null"``
     - ``"null"``
     - Spike rejection: a valid sample where any channel lies more than this many robust standard
       deviations (``1.4826 * MAD``) from its median over the valid samples is masked.
       ``"null"`` turns it off.
   * - ``prepare.reject_pad_seconds``
     - number >= 0
     - ``0.0``
     - Seconds masked on both sides of every rejected sample (``int(seconds * sfreq)`` samples).
   * - ``prepare.min_valid_run_seconds``
     - number >= 0
     - ``0.0``
     - Valid runs shorter than this many seconds are masked; ``0`` keeps every run.
   * - ``prepare.zscore_scope``
     - ``"recording"``
     - ``"recording"``
     - The z-score uses the mean and standard deviation (``ddof = 0``) over all valid samples of
       the recording; invalid samples are set to 0.
   * - ``prepare.lock.events``
     - list of strings
     - ``[]``
     - ``trial_type`` values of the recording's ``_events.tsv`` to cut epochs around; empty keeps the
       record continuous. Epochs that cross the record edges or contain invalid samples are dropped.
       At ``input.level = "roi"`` the events come from the ``_events.tsv`` next to the
       region-level file, which :func:`~dirconn.io.write_roi_bids` writes only for epoched records
       (one ``epoch`` event per epoch); a continuous region-level record has none unless one is
       added.
   * - ``prepare.lock.tmin``
     - number
     - ``-1.0``
     - Start of the epoch relative to the event, in seconds.
   * - ``prepare.lock.tmax``
     - number
     - ``1.0``
     - End of the epoch relative to the event, in seconds; must be above ``tmin``.

``[estimation]``: connectivity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``estimation.methods``
     - list of strings, not empty
     - ``["gc"]``
     - Methods to run, by their registry names (``dirconn-bids list-methods``). Each gives one task
       and one ``desc-<method>`` result per recording. Control estimators (``trgc``, report kind
       ``control``) are refused here: the time-reversal control runs through
       ``controls.time_reversal``.
   * - ``estimation.order``
     - integer >= 1, or ``"aic"``, ``"bic"``, ``"hqc"``, ``"cv"``
     - ``"bic"``
     - Model order of the model-based methods, or the criterion that selects it. A
       criterion selects the order **once per recording**, on the prepared record, and
       every method with an order (and the time-reversal controls) uses it, also on the
       surrogates of its test; the null distribution therefore does not include the
       variability of the selection. With ``[design]`` it selects once per condition and
       both conditions use the larger order (``design.shared_order``). The selection
       (criterion curves) is in each result's provenance and in the recording's
       diagnostics file. An ``order`` in a method's sub-table wins; with ``[design]`` it is
       refused.
   * - ``estimation.order_max``
     - integer >= 1
     - ``30``
     - Largest order a criterion may select.
   * - ``estimation.bands.<name>``
     - ``[low, high]`` in Hz, ``0 <= low < high``
     - ``theta = [4.0, 8.0]``, ``beta_low = [13.0, 20.0]``, ``beta_high = [20.0, 30.0]``
     - Named frequency bands; at least one. A frequency-resolved result is reduced to one value
       per band and tested per band; the tests of all bands use the same surrogates (each
       surrogate is fitted once and reduced to every band). Giving ``[estimation.bands]``
       replaces the default bands.
   * - ``estimation.reduce``
     - ``"mean"``, ``"median"``, ``"max"`` or ``"peak_freq"``
     - ``"mean"``
     - How a spectrum is reduced to the value of a band. ``"max"`` and ``"peak_freq"`` are refused
       when ``controls.time_reversal_methods`` holds ``ssgc`` (see there).
   * - ``estimation.exclude_freqs``
     - list of ``[low, high]`` in Hz
     - ``[]``
     - Frequency ranges (for example line noise, ``[[49.0, 51.0]]``) set to NaN in the spectrum
       before the band reduction.
   * - ``estimation.freqs``
     - sub-table ``[estimation.freqs]`` with ``start`` (>= 0), ``stop`` and ``step`` (> 0) in Hz
     - unset
     - An explicit frequency grid, ``np.arange(start, stop + step / 2, step)`` (``start = 1.0``,
       ``stop = 60.0``, ``step = 0.5`` gives the 119 points 1, 1.5, ..., 60 Hz). ``stop`` must lie
       above ``start`` and a whole number of steps from it, and at most at the Nyquist frequency:
       half of ``prepare.resample_hz`` when it is set, and half of each record's sampling rate
       (checked when the record is estimated). It is passed as ``freqs`` to the estimators that
       have that option: ``dtf``, ``pdc``, ``gpdc``, ``rpdc``, ``ssgc`` and the time-varying
       ``adtf``, ``tpdc``, ``wdtf``. The other frequency-resolved methods (``mtgc``, ``imcoh``,
       ``psi``) keep their own frequency axis. With a grid, every band of ``estimation.bands``
       must lie within ``[start, stop]``, and the sub-tables of the methods that get the grid may
       not set ``freqs``, ``fmax`` or ``n_freqs``. The last point is clamped to ``stop``, so the
       grid never ends a rounding error above it. Unset, each estimator uses its default axis.
   * - ``estimation.params.<method>.<key>``
     - any TOML value
     - none
     - Keyword argument ``<key>`` of the estimator ``<method>``, written as the sub-table
       ``[estimation.<method>]`` (see above).

``[statistics]``: significance tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every test is corrected over the pairs of its band; the choice of test and surrogate is discussed in
:doc:`statistics` and :doc:`surrogates`.

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``statistics.test``
     - ``"surrogate"``, ``"analytic"`` or ``"none"``
     - ``"surrogate"``
     - ``"surrogate"`` tests every band (or the single value of a method without frequency
       resolution) against surrogates; ``"analytic"`` uses the estimator's asymptotic test (a task
       fails for estimators without one); ``"none"`` runs no test (the p-value columns of the
       edge table are ``n/a``). The pipeline runs the analytic test only for methods without
       frequency resolution (one test, no band): a configuration that combines it with a
       frequency-resolved method is refused. ``pcmci`` and ``te`` (in its default multivariate
       mode) are not resampled: with ``"surrogate"`` or ``"analytic"`` their own p-values are
       used (PCMCI's MCI test, TE's permutation tests), recorded as test ``"builtin"``. A
       time-resolved method (``adtf``, ``tpdc``, ``wdtf``) is not tested with block shuffling,
       whose observed value is fitted on blocks of the record and has no time points of the
       result: on a continuous record with ``surrogate = "auto"`` it stays descriptive
       (``StatisticsNote`` in the sidecar); on epoched records trial shuffling tests every time
       point.
   * - ``statistics.surrogate``
     - ``"auto"`` or a generator name
     - ``"auto"``
     - ``"auto"`` is ``block_shuffle`` for continuous records and ``trial_shuffle`` for epoched
       ones, the two generators that carry masks. Otherwise one of ``phase_randomize``, ``aaft``,
       ``iaaft``, ``circular_shift``, ``trial_shuffle``, ``block_shuffle``. With block shuffling the
       observed value of the test is computed on the blocks, so it differs a little from the
       stored estimate on the unbroken record.
   * - ``statistics.block_seconds``
     - number > 0
     - ``5.0``
     - Block length of ``block_shuffle`` in seconds. Blocks are cut inside every run of valid
       samples; the numbers of blocks kept are recorded with the test.
   * - ``statistics.n_surrogates``
     - integer >= 1
     - ``200``
     - Number of surrogates per test.
   * - ``statistics.alpha``
     - number in (0, 1)
     - ``0.05``
     - Significance level applied to the corrected p-values.
   * - ``statistics.correction``
     - ``"fdr_bh"``, ``"bonferroni"`` or ``"none"``
     - ``"fdr_bh"``
     - Multiple-comparison correction over the pairs of a band.

``[controls]``: control analyses
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run once per recording (or pooled unit of a ``[design]``) by its ``controls`` task; the files it
writes are described in :doc:`outputs`.

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``controls.time_reversal``
     - boolean
     - ``true``
     - Also compute the time reversal of the methods in ``controls.time_reversal_methods``,
       without tests.
   * - ``controls.time_reversal_methods``
     - list of ``"gc"`` and ``"ssgc"``, no repeats; not empty with ``time_reversal``
     - ``["gc"]``
     - Methods whose time reversal is computed, in this order. For each method ``m`` two results
       are written: ``desc-<m>rev``, ``m`` fitted on the recording reversed in time (at the
       recording's order, which is not selected again on the reversed data; its provenance keeps
       the method name ``m`` and records a ``time_reversed_input`` step), and ``desc-<m>tr``, the
       time-reversed contrast ``(F_ij - F_ji) - (R_ij - R_ji)`` of the fit ``F`` on the recording
       and the fit ``R`` on its reversal (antisymmetric, signed; reduced to the bands for
       ``ssgc``). The contrast of ``gc`` is named ``desc-trgc`` and equals time-reversed Granger
       causality. Both fits use the method's ``[estimation.<m>]`` options, which may be given
       for a method listed here even when it is not in ``estimation.methods``; ``F`` is then
       fitted in the ``controls`` task only and not written. ``R`` is always fitted at the model
       order of ``F``, also when ``[estimation.<m>]`` sets an order criterion. Only methods that
       support time reversal are accepted (``dirconn.methods.base.MethodInfo.supports_time_reversal``).
       With ``ssgc`` (frequency resolved) in the list, ``estimation.reduce`` must be ``"mean"`` or
       ``"median"``: ``"max"`` and ``"peak_freq"`` would not keep the contrast antisymmetric in its
       bands, so such a configuration is refused.
   * - ``controls.spectral_range_check``
     - boolean
     - ``true``
     - Measure the spectral dynamic range of each channel across the bands and record it, with an
       assumption check, in the diagnostics file of the recording.

``[output]``
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``output.long_table``
     - boolean
     - ``true``
     - Write the long ``_edges.tsv`` table next to every result (see :doc:`outputs`).

``[execution]``
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``execution.seed``
     - integer
     - ``20261115``
     - Base seed of the significance tests. Each task derives its own seed from it and its task
       key, and band ``i`` of a task uses that seed plus ``i``; the seeds are recorded in the
       sidecars. It is not part of the task keys: changing it does not redo finished tasks.
   * - ``execution.fail_fast``
     - boolean
     - ``false``
     - Stop at the first failing task instead of recording it and going on. With ``--nprocs`` above
       1 the tasks run in batches of that size and the run stops after the batch with the failure.

``[design]``: paired conditions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``design``
   Optional section, unset by default (written back as ``design = "null"``). Unset, every
   recording is analysed on its own. Set, the recordings of a subject are split into two
   conditions by the value of ``design.condition_entity``; the recordings of one condition are
   concatenated in file-name order into one unit (no lag window crosses a recording boundary), the
   two units are cut to the same number of valid samples, and both are fitted at one shared model
   order. The whole section is part of the analysis hash. For example:

   .. code-block:: toml

      [design]
      condition_entity = "acq"
      conditions = ["MedOff", "MedOn"]
      combine_over = ["task", "run"]
      combined_task_label = "pooled"
      shared_order = "max"
      match_samples = "first"
      min_valid_seconds = 60

   **Limitations.** Only two conditions and only the ``"first"`` rule for equal sample numbers are
   supported. The condition entity and the pooled entities are taken from ``task``, ``acq`` and
   ``run``; ``ses`` is not supported (pairing across sessions is not possible), since the session
   places the design record.

   **With the other settings.** ``[estimation.<method>]`` may not set ``order`` for a method that
   has one (a configuration error): both conditions are fitted at the design's shared order.
   ``estimation.methods`` and ``controls.time_reversal_methods`` may only name methods that
   support masked samples (a configuration error names the others: ``imcoh``, ``mtgc``, ``psi``,
   ``te``, ``pcmci``, ``adtf``, ``tpdc`` and ``wdtf``): a pooled series always carries a mask,
   at the boundaries between its recordings and after its first ``n_keep`` valid samples. Inputs
   can be selected by subject and session only (see :doc:`usage`). A subject whose recordings
   cannot be read or planned is skipped and counts as a failed task (exit code 1, with
   ``crash-design-<plan label>.txt`` in the run directory); with ``execution.fail_fast`` the run
   stops there, before any task. Recordings without ``condition_entity``, or with a value that is
   not in ``conditions``, are not analysed.

   :doc:`usage` walks through an example and its limitations; :doc:`outputs` describes the pooled
   file names, the design record and the reasons a subject is skipped.

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``design.condition_entity``
     - ``"task"``, ``"acq"`` or ``"run"``
     - ``"acq"``
     - The BIDS entity whose value names the condition of a recording.
   * - ``design.conditions``
     - list of two strings
     - required
     - The two condition values, for example ``["MedOff", "MedOn"]``: exactly two, different, each
       a BIDS label (letters and digits only).
   * - ``design.combine_over``
     - list of ``"task"``, ``"acq"``, ``"run"``
     - ``["task", "run"]``
     - Entities whose values are pooled into the unit of a condition. No entity twice, and never
       ``condition_entity`` (recordings of different conditions are never pooled).
   * - ``design.combined_task_label``
     - string
     - ``"pooled"``
     - The ``task`` label of the pooled units, a BIDS label (letters and digits only).
   * - ``design.shared_order``
     - ``"max"``
     - ``"max"``
     - The model order used for both conditions: each condition selects its own order on the cut
       data with the criterion ``estimation.order``, and the larger of the two is used. With an
       integer ``estimation.order`` nothing is selected: that order is used as is for both.
   * - ``design.match_samples``
     - ``"first"``
     - ``"first"``
     - How the conditions are cut to the same number of valid samples ``n_keep`` (the smaller of
       the two): each keeps its first ``n_keep`` valid samples in time and the later ones are
       marked invalid. The only rule supported.
   * - ``design.min_valid_seconds``
     - number > 0
     - ``60.0``
     - A subject whose ``n_keep`` is below this many seconds is skipped, with the reason recorded.

``[group]``: the group level
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``group``
   Optional section, read by ``dirconn-bids BIDS_DIR OUTPUT_DIR group --config FILE`` only (see
   :doc:`usage`). The participant level drops it, so the same file serves both levels and the
   section changes neither hash of the participant analysis. It holds the two conditions of the
   paired design, the node exclusions, the ``alpha`` of the report and the hypotheses: one
   ``[[group.family]]`` block for each set of region-to-region hypotheses and one
   ``[[group.matrix]]`` block for each node-by-node panel. At least one block is required. Every
   field of a block is required; the section has no partial defaults.

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Field
     - Type
     - Default
     - Meaning
   * - ``group.conditions``
     - list of two strings
     - required
     - The two conditions of the paired design, distinct BIDS labels (letters and digits). They
       must be, as a set, the conditions of every design record the run reads.
   * - ``group.exclude_nodes``
     - string or ``"null"``
     - ``"null"``
     - Path of a tab-separated table of nodes to leave out, with the columns ``participant_id``
       (``sub-<label>``), ``node`` (a label of the result's ``NodeLabels``) and ``reason``. Write
       the path **relative to the configuration file**, with ``/`` separators: it is resolved
       against the directory of that file, and it enters the group configuration hash as written.
       An absolute path, or a Windows path with ``\``, makes the hash machine-specific. A node
       that none of the participant's results has stops the run, so a typo is not ignored; only a
       participant without any valid result cannot be checked, and its rows are kept.
   * - ``group.condition_order_randomised``
     - boolean
     - ``false``
     - Whether the order of the two conditions was randomised across subjects. It changes no
       number. While it is ``false``, the report adds to its limitations that a contrast also
       holds order, fatigue and time effects; with ``true`` the page says nothing about the
       order.
   * - ``group.alpha``
     - number in (0, 1)
     - ``0.05``
     - Threshold of the adjusted p-values for the stars and the counts of ``group.html``. It
       changes no value of the output tables.

``[[group.family]]``: region-to-region hypotheses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One block holds the hypotheses of one hemisphere side. Each (family, side, measure, test) is one
correction family; its hypotheses are the region pairs ``sources`` x ``targets``.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Field
     - Type
     - Meaning
   * - ``name``
     - string
     - Name of the block, a BIDS label (letters and digits only), unique among the families and
       matrices. It becomes the ``desc`` of the output files, for example
       ``desc-directionTrgc_stats.tsv``.
   * - ``measures``
     - list of strings
     - The measures, at least one, no repeats (see `The measure grammar`_).
   * - ``band``
     - string
     - Name of the band of the participant results, for example ``beta``.
   * - ``sources``, ``targets``
     - lists of strings
     - Source and target regions (the sidecar's ``NodeRegions``), at least one each, no repeats.
       The hypotheses are the pairs, sources outer, in configuration order.
   * - ``hemispheres``
     - ``"ipsilateral"``, ``"contralateral"`` or ``"none"``
     - Which node pairs enter a region pair: the same hemisphere (side ``ipsi``), opposite
       hemispheres (``contra``), or the nodes without a hemisphere (``none``). The value of a
       region pair is the arithmetic mean over the available node pairs. With ``"none"`` every
       node pair is its own hypothesis. A block has one side; write the two sides as two blocks.
   * - ``tests``
     - list of strings
     - The tests, at least one, no repeats (see `The tests`_).
   * - ``correction``
     - ``"fdr_bh"``, ``"holm"``, ``"bonferroni"`` or ``"none"``
     - Multiple-comparison correction inside each correction family.
   * - ``exploratory``
     - boolean
     - Whether the family is exploratory. It changes no number; the report says so.

``[[group.matrix]]``: node-by-node panels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One block gives one panel per test, and each (matrix, test) is one correction family. Only the
node pairs ``i < j`` are tested; the cells ``i > j`` mirror them, so the measure must be
antisymmetric (a time-reversed contrast, or ``net(<desc>)``).

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Field
     - Type
     - Meaning
   * - ``name``
     - string
     - Name of the block, a BIDS label, unique among the families and matrices.
   * - ``measure``
     - string
     - One measure (see `The measure grammar`_).
   * - ``band``
     - string
     - Name of the band of the participant results.
   * - ``nodes``
     - list of strings or ``"all"``
     - The node labels in panel order, at least two, no repeats; ``"all"`` takes the nodes of the
       results, which must then be the same in every result. A node that no result has stops the
       run.
   * - ``tests``
     - list of strings
     - The tests, at least one, no repeats (see `The tests`_).
   * - ``correction``
     - ``"fdr_bh"``, ``"holm"``, ``"bonferroni"`` or ``"none"``
     - Correction over the cells ``i < j`` of one panel.
   * - ``exploratory``
     - boolean
     - Whether the matrix is exploratory.

A repeated entry in ``measures``, ``sources``, ``targets``, ``tests`` or ``nodes`` is refused: it
would count one hypothesis twice in its correction family, or give two families one identifier.
The same measure in two different blocks is allowed.

The measure grammar
^^^^^^^^^^^^^^^^^^^

A measure names one participant result by its ``desc`` entity and how to read its edge table. With
``v`` the edge value of the result and the pair ``(s, t)`` the influence ``s -> t``:

.. list-table::
   :header-rows: 1
   :widths: 22 22 21 35

   * - Written
     - Value at ``(s, t)``
     - File label
     - Allowed for
   * - ``<desc>``
     - ``v[s, t]``
     - ``<desc>``
     - every result
   * - ``<desc>:reverse``
     - ``v[t, s]``
     - ``<desc>Reverse``
     - directed results
   * - ``net(<desc>)``
     - ``v[s, t] - v[t, s]``
     - ``<desc>Net``
     - directed results that are neither antisymmetric nor tabulated as magnitudes

``<desc>`` holds letters and digits only. ``net()`` is refused for an antisymmetric result (``trgc``,
any ``*tr`` contrast, ``psi``): it is a net value already, and a second difference would count the
direction twice. It is also refused when the edge values are the magnitudes of complex values
(``ValueIsMagnitude`` in the sidecar, written for a result whose values are complex): a difference
of two magnitudes is not a net direction. Both ``:reverse`` and ``net()`` are refused for an undirected result. The checks
read the result's sidecar. Two measures whose file labels are equal (``net(ssgc)`` and ``ssgcNet``)
are refused; rename one.

The tests
^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Written
     - File label
     - Meaning
   * - ``zero:<c>``
     - ``zero<c>``
     - The values of condition ``c`` against zero.
   * - ``<a>-<b>``
     - ``<a>Minus<b>``
     - The paired differences ``a - b``, taken after the hemisphere mean.

``c``, ``a`` and ``b`` must be among ``group.conditions``, and ``a`` and ``b`` must differ.

What the group level refuses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Besides an invalid section, the run stops with exit code 2 when the configuration does not fit the
participant output (see :doc:`usage`). Three cases are easy to hit:

* a measure whose ``desc`` **no** subject has. A control result such as ``ssgctr`` exists only for
  the methods in ``controls.time_reversal_methods`` of the participant run;
* a participant output written with ``output.long_table = false``: the group level reads the
  ``_edges.tsv`` tables, and such a run wrote none;
* a region in a family's ``sources`` or ``targets`` that **no** subject has. The regions are the
  ``NodeRegions`` of the result sidecars, which come from ``[nodes]`` of the participant run.

dirconn needs SciPy 1.15 or newer (``scipy>=1.15`` in its dependencies, every install, not only a
group run): the group level calls ``wilcoxon(method="asymptotic")``, which SciPy added in 1.15.

The default file
----------------

The built-in default (``src/dirconn/workflows/_data/default_config.toml``), with a comment on
every key:

.. code-block:: toml

   # dirconn participant pipeline: default configuration.
   # Every key is optional in a user file; omitted keys take the values below.
   # TOML has no null: write the string "null" (or `--set key=null`) to turn a nullable option
   # (prepare.resample_hz, input.description) off.

   schema_version = 1

   [input]
   level = "roi"                          # "roi" (parcellated sources) or "sensor"
   datatypes = ["meg", "eeg", "ieeg"]     # BIDS data types to include
   node_kinds = ["cortical", "direct"]    # kinds of nodes to keep
   description = "DK"                     # parcellation (BIDS desc entity)
   # Recordings to leave out, one table each; every entity of the recording and a reason:
   # [[input.exclude]]
   # sub = "01"
   # task = "rest"
   # acq = "MedOn"
   # reason = "no STN contact"

   [prepare]
   resample_hz = 250.0                    # target sampling rate; every band edge must be < half of it
   zscore = true                          # standardise each channel
   bad_segments = "mask"                  # "mask" bad annotations out of the estimate, or "ignore"
   pad_bad_seconds = 0.0                  # extra seconds masked around each bad segment
   keep_annotations = []                  # keep only samples under these annotation prefixes
   bad_annotations = ["BAD"]              # mask samples under these prefixes (case-sensitive)
   reject_robust_z = "null"               # mask samples beyond this robust z in any channel
   reject_pad_seconds = 0.0               # seconds masked around each rejected sample
   min_valid_run_seconds = 0.0            # mask valid runs shorter than this
   zscore_scope = "recording"             # z-score over all valid samples of the recording

   [prepare.lock]
   events = []                            # event names to lock to; empty = continuous data
   tmin = -1.0                            # window start relative to the event, seconds
   tmax = 1.0                             # window end relative to the event, seconds

   [estimation]
   methods = ["gc"]                       # names from the method registry
   order = "bic"                          # integer, or "aic" / "bic" / "hqc" / "cv"
   order_max = 30                         # upper bound for criterion-based order selection
   reduce = "mean"                        # band reduction: "mean", "median", "max", "peak_freq"
   exclude_freqs = []                     # [[lo, hi], ...] ranges left out of band reduction

   # An explicit frequency grid, np.arange(start, stop + step / 2, step), for the estimators with a
   # freqs option (dtf, pdc, gpdc, rpdc, ssgc, adtf, tpdc, wdtf); unset, each keeps its own axis:
   # [estimation.freqs]
   # start = 1.0
   # stop = 60.0                          # whole number of steps from start; <= resample_hz / 2
   # step = 0.5

   # Per-method options go in sub-tables named after the method, for example:
   # [estimation.gc]
   # method = "state_space"
   #
   # Options the library leaves without a default get one from the pipeline (override them here):
   #   mtgc, imcoh, psi: segment_length = 2.0 on continuous records (frequency resolution 0.5 Hz);
   #                     whole epochs on epoched records
   #   wdtf:             window = 2.0 on continuous records, 0.5 on epoched records (step: half a window)
   #   psi:              bands = the bands below (one value per band; a band must not contain
   #                     another band's centre); [estimation.psi] must not set bands

   [estimation.bands]                     # named bands in Hz, lo < hi
   theta = [4.0, 8.0]
   beta_low = [13.0, 20.0]
   beta_high = [20.0, 30.0]

   [statistics]
   test = "surrogate"                     # "surrogate", "analytic" or "none"
   surrogate = "auto"                     # auto = block_shuffle (continuous) / trial_shuffle (epoched);
                                          # or phase_randomize, aaft, iaaft, circular_shift, trial_shuffle, block_shuffle
   block_seconds = 5.0                    # block length of block_shuffle, in seconds
   n_surrogates = 200
   alpha = 0.05
   correction = "fdr_bh"                  # "fdr_bh", "bonferroni" or "none"

   [controls]
   time_reversal = true                   # also compute time-reversed controls
   time_reversal_methods = ["gc"]         # gc and/or ssgc: desc-<m>rev and desc-<m>tr (trgc)
   spectral_range_check = true            # check bands against the usable spectral range

   [output]
   long_table = true                      # write the long-format results table

   [execution]
   seed = 20261115
   fail_fast = false                      # stop at the first failing task

   # A paired design, unset by default: per subject, the recordings of each of two conditions are
   # concatenated into one unit, both cut to the same number of valid samples, fitted at one order:
   # [design]
   # condition_entity = "acq"             # entity naming the condition: "task", "acq" or "run"
   # conditions = ["MedOff", "MedOn"]     # exactly two values (BIDS labels)
   # combine_over = ["task", "run"]       # entities pooled within a condition
   # combined_task_label = "pooled"       # task label of the pooled units
   # shared_order = "max"                 # larger of the two selected orders; an integer order is used as is
   # match_samples = "first"              # keep the first valid samples (only rule)
   # min_valid_seconds = 60.0             # skip a subject with less after the cut
