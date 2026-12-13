dirconn
=======

Directed functional connectivity for neurophysiology signals (EEG, MEG, iEEG, LFP) at sensor and
region level.

.. note::

   dirconn is alpha software. It estimates *predictive* directed influence (Granger causality and
   related measures). It does not establish interventional causality, and every result records the
   assumptions it relies on.

Where to start
--------------

* :doc:`auto_tutorials/index`: nineteen tutorials, from a first directed connectivity to the reading of
  sources and sinks, the controls for zero-delay mixing, model-free spectral Granger causality, PCMCI,
  transfer entropy (including one hypothesis on the EEG sources of a recording and the multivariate
  mode on an indirect path and a shared driver), three methods compared on the same simulated
  regions, the renormalised PDC with its asymptotic threshold, and the whole pipeline run on a BIDS
  dataset with one ``dirconn-bids`` command, the reading of the participant report it writes, and the
  graph metrics of a structural network against a null model. Each ends on what its result does and
  does not show.
* :doc:`statistics` and :doc:`surrogates`: which test answers which question, and what each
  surrogate keeps.
* :doc:`masks`: records with gaps, models fitted on selected samples (such as bursts), and event
  locks with matched controls.
* :doc:`api`: every public class and function.
* :doc:`usage`, :doc:`configuration` and :doc:`outputs`: the ``dirconn-bids`` command line, which
  runs the pipeline on a BIDS dataset, its TOML configuration and the derivatives it writes.

Install
-------

.. code-block:: bash

   pip install dirconn                  # the package
   pip install "dirconn[plot,stats]"    # with plotting and the statsmodels-based tests
   pip install "dirconn[app]"           # with the dirconn-bids command line
   pip install -e ".[dev,all]"          # from a clone, for development

Plots need the ``plot`` extra (matplotlib and, for the chord diagram of :mod:`dirconn.viz`,
pyCirclize); the map of the cortical surface needs ``plot-extra`` and MNE's 3D plotting.

Tutorials that need the MNE sample dataset
------------------------------------------

Tutorials 1 to 6, 9 to 12 and 15 to 18 use simulated data only. Tutorials 7, 8, 13 and 14 need the MNE
``sample`` dataset (about 1.5 GB). dirconn **never downloads it without being asked**: the tutorials
call :func:`dirconn.datasets.require_sample`, which looks for the data locally and, if it is missing,
stops with the size, the ``MNE_DATA`` setting and the download command.

How the methods were validated
------------------------------

Every method is scored on simulated networks with a known truth. :doc:`method_validation` covers
small region-level networks (chain, common driver, collider, feedback loop, zero-lag coupling, hidden
driver, observation noise); :doc:`benchmark` describes the benchmark through the head models of the
MNE ``sample`` subject, and :doc:`benchmark_results` states what the results do and do not show,
followed by tables generated from the saved results. :doc:`timevarying` and
:doc:`nonstationary_validation` do the same for the time-varying methods. :doc:`graph_validation`
gives the Type I calibration of the graph tests.

.. toctree::
   :hidden:
   :maxdepth: 2

   auto_tutorials/index
   api

.. toctree::
   :hidden:
   :caption: Command line
   :maxdepth: 1

   usage
   configuration
   outputs
   report

.. toctree::
   :hidden:
   :caption: Background
   :maxdepth: 1

   statistics
   surrogates
   masks
   timevarying
   method_validation
   nonstationary_validation
   graph_validation
   graph_neurodesk
   benchmark
   Benchmark conclusions and results <benchmark_results>
   decisions/0001-bids-roi-layout
   decisions/0002-package-layout
   decisions/0003-derivatives-layout
   decisions/0004-report-spec
   decisions/0005-heatmap-rules
   decisions/0006-segments
   decisions/0007-design-and-time-reversal
   decisions/0008-graph-analysis
   decisions/0009-group-level
   glossary
