..
   Tutorial 6 -- Hyperparameter optimization

Tutorial 6: Hyperparameter Optimization (HPO)
=============================================

This tutorial runs an Optuna study with ``spectramr hpo``. One **study file** describes the experiment: the
base arm, the objective, the parameters to search and the run controls. The parameters you list are the
search space; nothing else is searched. The full reference is ``docs/hpo_guide.md``.

Step 1 -- Write the study file
------------------------------

Pick a ``config_version: '1.0'`` arm as the base (it is not modified), and create
``experiments/hpo/<paradigm>/<name>.hpo.yaml``:

.. code-block:: yaml

   base: experiments/inprogress/<paradigm>/<arm>.yaml
   objective: {metric: val_psnr, direction: maximize}   # an exact validation_metrics.csv column
   parameters:
     optimization.optimizer.learning_rate: {dist: loguniform, low: 1.0e-05, high: 3.0e-04}
     optimization.optimizer.weight_decay:  {dist: loguniform, low: 1.0e-07, high: 1.0e-03}
   num_trials: 30
   max_iterations_per_trial: 4000

Bounds are YAML numbers: write ``1.0e-05``, not ``1e-5`` (YAML reads that as a string). Add ``space: default``
to also search the strategy's default knobs.

Step 2 -- Check it
------------------

.. code-block:: bash

   spectramr hpo experiments/hpo/<paradigm>/<name>.hpo.yaml --check

``--check`` loads the study and the base arm, validates every path and bound, and prints the resolved space and
the effective controls (which of them were defaulted). A path the arm never reads, or a bound its validator
rejects, exits 2 with the reason and what to change.

Step 3 -- Run it
----------------

.. code-block:: bash

   spectramr hpo experiments/hpo/<paradigm>/<name>.hpo.yaml
   # on SLURM
   sbatch --gpus=1 --wrap "spectramr hpo experiments/hpo/<paradigm>/<name>.hpo.yaml"

Each trial is a ``spectramr train`` subprocess on its own copy of the arm. Re-running the command resumes the
study; ``--num-trials 60`` extends a 30-trial study to 60. For parallel workers, submit several jobs with the same
output directory and a different ``--seed`` each.

Step 4 -- Read the results
--------------------------

``<output_dir>/study_manifest.json`` records what was run, ``trials.csv`` lists every trial, and ``best_trial.json``
holds the best trial (or the Pareto front for several objectives), and ``best_arm.yaml`` is the base arm with
the best trial's values applied. To put it in the corpus:

.. code-block:: bash

   spectramr hpo S.hpo.yaml --export-best experiments/inprogress/<paradigm>/<arm>_tuned.yaml [--trial N]

With several objectives add ``select: {metric: val_psnr}`` to the study file (the best on that metric within the
Pareto front), or pass ``--trial N``.

Multi-objective
---------------

List several objectives, each with its direction, for example ``val_psnr`` (maximize) and ``val_loss``
(minimize). A trial must produce every objective column; one that does not fails the study. Pruning is for a
single objective only.
