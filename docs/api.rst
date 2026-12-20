API reference
=============

All names in this page are importable from ``dirconn`` unless a module is given.

Data structures
---------------

.. currentmodule:: dirconn

.. autosummary::
   :toctree: generated
   :nosignatures:

   TimeSeries
   ChannelMeta
   Connectivity
   Provenance
   AssumptionChecklist
   AssumptionCheck

Simulation
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Network
   Edge
   dk_node
   direct_node
   NodeDynamics
   simulate
   SimulatedData
   coupled_nonlinear

Estimators
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Estimator
   MethodInfo
   GC
   DTF
   PDC
   GPDC
   RPDC
   SSGC
   ADTF
   TPDC
   WDTF
   TRGC
   ImCoh
   PSI
   MTGC
   PCMCI
   TE
   fit_var
   select_order
   VarFit
   OrderSelection

Every estimator class has a lower-case shorthand that builds the estimator and fits it in one call:

.. autofunction:: dirconn.gc

.. autofunction:: dirconn.dtf

.. autofunction:: dirconn.pdc

.. autofunction:: dirconn.gpdc

.. autofunction:: dirconn.rpdc

.. autofunction:: dirconn.ssgc

.. autofunction:: dirconn.adtf

.. autofunction:: dirconn.tpdc

.. autofunction:: dirconn.wdtf

.. autofunction:: dirconn.trgc

.. autofunction:: dirconn.imcoh

.. autofunction:: dirconn.psi

.. autofunction:: dirconn.mtgc

.. autofunction:: dirconn.pcmci

.. autofunction:: dirconn.te

The state-space form behind ``GC(method="state_space")`` and :class:`~dirconn.SSGC`, for VAR
coefficients known in advance (for example the truth of a simulation):

.. autosummary::
   :toctree: generated
   :nosignatures:

   methods.statespace.var_to_state_space
   methods.statespace.reduced_model
   methods.statespace.state_space_gc
   methods.statespace.spectral_state_space_gc
   methods.statespace.InnovationsForm

A heuristic that compares any estimator with itself on time-reversed data (not an estimator, not a
test):

.. autosummary::
   :toctree: generated
   :nosignatures:

   time_reversal_asymmetry
   TimeReversalAsymmetry

The time-reversed contrast of a method that declares ``MethodInfo.supports_time_reversal``
(``gc`` and ``ssgc``), from its result on the data and on the data reversed with
``reverse_time``, and the ``desc`` names the pipeline gives both layers:

.. autosummary::
   :toctree: generated
   :nosignatures:

   methods.time_reversal.reverse_time
   methods.time_reversal.time_reversed_contrast
   methods.time_reversal.contrast_desc
   methods.time_reversal.reversed_desc

Statistics
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   significance_test
   surrogate_test
   SurrogateTestResult
   analytic_gc_test
   AnalyticTestResult
   analytic_pdc_test
   analytic_rpdc_test
   AsymptoticTestResult
   pcmci_test
   PCMCITestResult
   bootstrap
   BootstrapResult
   contrast_test
   ContrastResult
   adjust_pvalues
   baseline_normalise

The group level tests one value per subject with every parameter fixed and corrects inside one
family (see :doc:`outputs` and :doc:`decisions/0009-group-level`). These names live in
``dirconn.stats.signed_rank``:

.. autosummary::
   :toctree: generated
   :nosignatures:

   stats.signed_rank.signed_rank_test
   stats.signed_rank.adjust
   stats.signed_rank.SignedRankResult

Test-retest agreement and subject-level summaries take one value per subject and session (see
:doc:`statistics`). These names live in ``dirconn.stats.reliability``:

.. autosummary::
   :toctree: generated
   :nosignatures:

   stats.reliability.subject_session_values
   stats.reliability.icc_absolute
   stats.reliability.ICCResult
   stats.reliability.paired_comparison
   stats.reliability.PairedComparison
   stats.reliability.bland_altman
   stats.reliability.BlandAltmanResult
   stats.reliability.group_summary
   stats.reliability.GroupSummary
   stats.reliability.connectivity_similarity
   stats.reliability.ConnectivitySimilarity

Figures
-------

``Connectivity.plot(kind=...)`` draws the result alone (matrices, spectra, panels and small graphs;
see :meth:`dirconn.Connectivity.plot`). The functions of :mod:`dirconn.viz` need more than a result:
several results side by side, a grouping of the nodes, or the cortical surface. The ``structural_``
functions draw a structural weight matrix, or a structural :class:`~dirconn.graph.Graph` at its node
coordinates in millimetres.

.. currentmodule:: dirconn.viz

.. autosummary::
   :toctree: generated
   :nosignatures:

   connectivity_grids
   chord_diagram
   degree_imbalance_map
   group_matrix
   yeo_networks
   yeo_groups
   region_values
   dominant_networks
   plot_null
   structural_matrix
   structural_connectome
   structural_node_map

Graph analysis
--------------

Graph metrics of functional or structural connectivity matrices, and tests of graph-level metrics
against a degree-preserving null model (``pip install dirconn[graph]``; see
:doc:`decisions/0008-graph-analysis`, the :doc:`glossary` and :doc:`graph_validation`). These names are importable from
``dirconn.graph``, :func:`~dirconn.io.connectome.read_connectome` from ``dirconn.io.connectome`` and the
writer of the ``dirconn-graph`` result from ``dirconn.io.graph_derivatives`` (see :doc:`outputs`).

.. currentmodule:: dirconn.graph

.. autosummary::
   :toctree: generated
   :nosignatures:

   Graph
   threshold
   density_grid
   graph_metrics
   node_metrics
   node_metrics_by_density
   metric_definition
   list_metrics
   MetricSpec
   graph_test
   GraphTestResult
   null_replicate
   null_rng
   pilot_rng
   NullReplicate
   GraphInputError
   GraphMetricError
   NullModelError

.. currentmodule:: dirconn

.. autosummary::
   :toctree: generated
   :nosignatures:

   io.connectome.read_connectome
   io.graph_derivatives.write_graph_result
   io.graph_derivatives.graph_result_files
   io.graph_derivatives.read_graph_table
   io.graph_derivatives.rebuild_null_auc

Reports
-------

The group report ``group.html`` is built from the files of one group-level run and computes no
statistic; it refuses to be built when the configuration of that run cannot be found (see
:doc:`outputs`). The participant report has its own page, :doc:`report`.

.. currentmodule:: dirconn

.. autosummary::
   :toctree: generated
   :nosignatures:

   reports.group.build_group_report
   reports.group.GroupReportError

Files and data
--------------

.. currentmodule:: dirconn

.. autosummary::
   :toctree: generated
   :nosignatures:

   read_bids
   write_roi_bids
   read_simulation_bids
   write_simulation_bids
   SimulationRecord
   datasets.require_sample

Modules the tutorials use
-------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulation.scenario.load_scenario
   simulation.scenario.list_scenarios
   simulation.simulation.simulate_on_head
   simulation.headmodel.load_head_model
   simulation.inverse.roi_series
   simulation.inverse.crosstalk
   diagnostics.regions.centre_distances

Modules
-------

The package is split into nine subpackages of ``dirconn``: the eight of
:doc:`decisions/0002-package-layout` and ``graph`` (:doc:`decisions/0008-graph-analysis`). The old top-level module paths (such as ``dirconn.granger``
or ``dirconn.plotting``) are deprecated shims that warn on import and are removed in dirconn 0.4.0.

.. currentmodule:: dirconn

.. autosummary::
   :toctree: generated

   data
   io
   methods
   stats
   diagnostics
   simulation
   validation
   viz
   graph
