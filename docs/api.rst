API reference
=============

Only the public entry points are documented here. Everything else under
``pygv`` is internal and may change without notice.

Command line
------------

``pygvamp`` and ``python -m pygv`` both call :func:`pygv.pipe.master_pipeline.main`.
``pygvamp --help`` lists every flag.

.. autofunction:: pygv.pipe.master_pipeline.main

.. autoclass:: pygv.pipe.master_pipeline.PipelineOrchestrator
   :members: run_complete_pipeline, run_preparation_phase, run_training_phase, run_analysis_phase
   :no-special-members:

Pipeline phases
---------------

Each phase can be called on its own with an ``argparse.Namespace`` like the one
the orchestrator builds.

.. autofunction:: pygv.pipe.preparation.run_preparation

.. autofunction:: pygv.pipe.training.run_training

.. autofunction:: pygv.pipe.analysis.run_analysis

Configuration
-------------

.. autofunction:: pygv.config.get_config

Valid names (``pygv.config.CONFIG_REGISTRY``): ``base``, ``schnet``, ``meta``,
``ml3``, ``gin``, ``painn``, and the size presets
``{small,medium,large}_{schnet,meta,ml3,gin}``.

Analysis artefacts
------------------

.. autofunction:: pygv.utils.ragged_io.load_edge_artifacts

.. autofunction:: pygv.utils.ragged_io.load_ragged
