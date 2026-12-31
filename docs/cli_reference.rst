CLI Reference & Entry-Point Scheme
==================================

spectraMR exposes a single installed entry point, the ``spectramr`` console
script, which maps to :func:`spectramr.cli.app.main` (``pyproject.toml``
``[project.scripts]``). Every operation is a subcommand of that one parser.

.. code-block:: bash

   spectramr <command> [options]
   # equivalently:
   python -m spectramr.cli <command> [options]

Command index
-------------

The verbs, read from the live ``argparse`` tree. ``--config?`` is per
subparser: a blank cell means the verb takes its input another way (``audit``
takes the YAML as a positional). ``launch?`` marks the verbs reachable through
``spectramr launch --pipeline``.

.. list-table::
   :header-rows: 1
   :widths: 20 8 8 64

   * - Command
     - ``--config``
     - ``launch``
     - Purpose
   * - ``spectramr doctor``
     - yes
     - —
     - Print environment diagnostics (torch/CUDA, devices, cache/data roots, env knobs).
   * - ``spectramr train``
     - yes
     - yes
     - Train a model.
   * - ``spectramr sanity_check``
     - yes
     - yes
     - Sanity check — overfit a single batch.
   * - ``spectramr ablation``
     - yes
     - yes
     - Train the baseline plus one variant per ``--vary`` override; report per-metric deltas. Sequential/local.
   * - ``spectramr infer``
     - yes
     - yes
     - Run inference using a trained model, or a chain of them, on scans or :doc:`session files <session_file>`.
   * - ``spectramr session-export``
     - yes
     - —
     - Write an arm's validation sessions as the files ``infer`` reads.
   * - ``spectramr fit-scanner``
     - yes
     - —
     - Find the scanner behind measured k-space of a known object: :doc:`scanner_fit`.
   * - ``spectramr bench``
     - —
     - —
     - Benchmark an engine-ready bundle on the CPU.
   * - ``spectramr bundle``
     - —
     - —
     - Pack, verify or run a local model bundle; nothing is uploaded.
   * - ``spectramr checkpoint-op``
     - —
     - —
     - Run an operation on checkpoints (``ema_select``, ...) and write a new one.
   * - ``spectramr model-card``
     - —
     - —
     - Print the model card that the manifest of a checkpoint supports.
   * - ``spectramr stress-test``
     - —
     - —
     - Score a trained image model over simulated fields, sequences, noise and errors.
   * - ``spectramr experiment``
     - yes
     - yes
     - Run a complete experiment with directory management.
   * - ``spectramr train-distributed``
     - yes
     - —
     - DDP training. Not launched directly — see :doc:`distributed_training`.
   * - ``spectramr predict``
     - yes
     - —
     - Inference via the SSOT pipeline.
   * - ``spectramr serve``
     - —
     - —
     - Reconstruct MRD (ISMRMRD) streams; research use only (:doc:`serve`).
   * - ``spectramr import-scans``
     - —
     - —
     - Convert vendor images or raw scans into a training set (:doc:`scanner_files`). Folder names are
       written into it unless ``--subjects numbered`` is given.
   * - ``spectramr view``
     - —
     - —
     - Open result volumes in an installed ITK-SNAP or FSLeyes.
   * - ``spectramr profile``
     - yes
     - —
     - Run a capped train + validation (``--iterations``, default 100;
       ``--val-batches``, default 4) under Scalene; writes the profile,
       ``phases/`` and a ranked ``hotspots.json``. ``--backend auto`` (default)
       runs ``torch.profiler`` instead when the mode would sample the GPU
       through Scalene, or Scalene is not installed, and stamps why in the
       manifest; that backend records GPU kernel time only (no ``phases/``, no
       ``hotspots.json``) and needs CUDA and ``--iterations >= 16``. The child is stopped after ``--timeout-min``
       (default 30; ``0`` = no cap). ``submit_profile_array.sh`` (maintainer tree, not exported)
       submits a whole folder as an array (``audit`` first, ``--mode cpu-only``:
       ``cpu+gpu`` is for one arm, not an array) and a parameter-free arm is
       refused up front. Artifacts land in ``<training.output_dir>/profile/<run_id>/``
       (``--output-dir`` sets the arm directory); ``spectramr campaign profile`` files
       every arm of a campaign under ``<campaign>/<arm>/profile/``.
   * - ``spectramr analyse``
     - yes
     - —
     - Run the analysis steps a YAML declares (fMRI, diffusion, elastography, clean-up, registration,
       labels, measurements, sequence estimates); ``--check`` validates, ``--list`` prints the steps.
       Research use only (:doc:`analyse`).
   * - ``spectramr benchmark``
     - —
     - —
     - Run benchmarks.
   * - ``spectramr export``
     - yes
     - —
     - Export a model.
   * - ``spectramr list-features``
     - —
     - —
     - List available models, losses, metrics, strategies.
   * - ``spectramr audit``
     - —
     - —
     - Audit an experiment YAML: Tier 0 schema, Tier 1 health checker, Tier 2 probe with ``--probe``. Takes the YAML as a **positional**, not ``--config``. Exit 0 pass / 1 warnings / 2 errors.
   * - ``spectramr audit-pair``
     - —
     - —
     - Check that two arm YAMLs differ only in the declared factor. Exit 0 pass / 2 differs.
   * - ``spectramr campaign``
     - —
     - —
     - Manage campaigns (``submit`` / ``status`` / ``evaluate`` / ``cancel``).
   * - ``spectramr hpo``
     - yes
     - yes
     - Optuna-backed HPO over a base training YAML; each trial is a separate trainer subprocess.
   * - ``spectramr report``
     - yes
     - —
     - Canonical figures + tables for an output dir (same pipeline as the end-of-training hook).
   * - ``spectramr meta-evaluate``
     - —
     - —
     - Rank a metric set with the meta-evaluation framework.
   * - ``spectramr audit-ksd``
     - —
     - —
     - Tier-3 KSD defensibility audit over a generative-prior model.
   * - ``spectramr infer-protocol``
     - —
     - —
     - Posterior-mode inference over acquisition parameters.
   * - ``spectramr simulate-acquisition``
     - —
     - —
     - Synthetic IB-acquisition trajectory with per-step metrics; writes CSV.
   * - ``spectramr design-mrf-sequence``
     - —
     - —
     - Beltrami-CRLB-optimal MRF pulse-sequence design.
   * - ``spectramr regulatory``
     - —
     - —
     - Regulatory bundle CLI (``bundle`` / ``verify`` / ``status``).
   * - ``spectramr launch``
     - —
     - —
     - Unified launcher — any pipeline, anywhere. See :doc:`environment_variables`.
   * - ``spectramr verify-run``
     - —
     - —
     - Compare what a run declared with what it built and computed at step 0.

Dispatch architecture
---------------------

There is **one** argparse parser (composed in :mod:`spectramr.cli.app`; each subcommand's arguments and handler live in :mod:`spectramr.cli.commands`). Each subcommand
sets a handler via ``set_defaults(func=...)`` and ``main()`` calls
``args.func(args)``.

The training commands (``train`` / ``sanity_check``) call
:func:`spectramr.main.train_command` / :func:`spectramr.main.sanity_check_command`
**directly** with the parsed args. They do *not* rebuild ``sys.argv`` and
re-invoke a second parser.

Common commands
---------------

.. code-block:: bash

   # Train (config is the SSOT; loaded once into a frozen TrainingSettings)
   spectramr train --config experiments/inprogress/<paradigm>/<arm>.yaml
   spectramr train -c <arm>.yaml --device cpu --seed 7 --dry-run
   spectramr train -c <arm>.yaml -O optimization.optimizer.learning_rate=1e-4

   # Cap validation for a smoke run (see "Capping validation" below)
   spectramr train -c <arm>.yaml --val-batches 1

   # Overfit a single batch (collapse-vs-bug diagnostic)
   spectramr sanity_check -c <arm>.yaml

   # Pre-flight a config (Tier 0+1 ~100 ms; --probe adds Tier 2 forward pass)
   spectramr audit <arm>.yaml [--probe]

   # Bulk-audit a whole cohort (positional is a directory → recurse all YAMLs)
   spectramr audit experiments/inprogress/<cohort>

   # ...skipping ablation arms to focus the audit on training arms.
   # --exclude PATTERN is fnmatch glob over the path relative to the directory
   # (a bare substring is wrapped as *PATTERN*); repeatable. Use -path-style
   # '*ablation*' so it catches BOTH ablations/ subdirs and *ablation* filenames.
   spectramr audit experiments/inprogress/<cohort> --exclude '*ablation*'
   spectramr audit experiments/inprogress/<cohort> --exclude '*ablation*' --exclude '*baseline*'

Capping validation (``--val-batches``)
--------------------------------------

A full validation pass walks every volume in the validation split, which is what
a real run wants and what makes a smoke run slow: the training side is already
capped at a handful of iterations while validation still grades the whole split.

``--val-batches N`` caps it, on ``train`` and ``sanity_check``:

.. code-block:: bash

   spectramr train -c <arm>.yaml --val-batches 1        # grade one batch
   spectramr sanity_check -c <arm>.yaml --val-batches 2

The flag is sugar for ``-O validation.loader.num_batches=N`` and is resolved in
:func:`spectramr.cli.val_batches.resolve_val_batches_overrides`, so it goes
through the config SSOT rather than a second code path. Passing it *and* an
explicit ``-O`` for the same key raises rather than letting one silently win.

Two things are worth knowing about what the cap buys:

* **It saves the decode, not just the progress bar.**
  :mod:`spectramr.infrastructure.builders.directors.data_pipeline_director`
  strides the validation dataset down to the capped budget when the loader is
  built, so the volumes outside the budget are never read;
  :mod:`spectramr.pipelines.train` caps the loop as well, which is what covers a
  dataset that has no ``__len__``.
* **The kept samples are spread across the split**, endpoint-inclusive, rather
  than taken from the front. Validation splits are commonly ordered by slice
  position, so a head-truncated cap grades a run almost entirely on background
  slices. ``--val-batches 1`` is therefore not necessarily the first sample.

On a volume-backed arm the direct validation loader emits one volume per batch,
so ``N`` is also the number of volumes graded.

``--val-batches`` caps validation; it cannot switch it off, so a value below 1 is
refused rather than quietly meaning "no cap". To profile without validation, pass
``-O validation.enabled=false``: the data builder then attaches no validation loader.

Generating reports (``report``)
-------------------------------

``spectramr report`` builds the figures + tables (and the quality-control QC
report) from an already-downloaded run directory — the same
:func:`spectramr.infrastructure.reporting.generate_report` orchestrator the
end-of-training hook calls, so the output is identical whether training triggers
it or you invoke it by hand. **Every registered figure is attempted** (data-less
ones soft-skip), so the report includes all figures the reporting module
supports; set ``reporting.figures`` in a ``--config`` YAML to restrict. It reads ``logs/training_metrics.csv`` /
``final_metrics.json`` (via the aggregator) plus recorded ``report_cases`` images
— or, when those npz cases are absent, the downloaded ``real_images`` /
``fake_images`` PNG pairs.

.. code-block:: bash

   # Report from a downloaded run (figures + tables + the run's hub page)
   spectramr report --exp-dir experiments/results/<run>/

   # Reuse a config's reporting: block verbatim (parity with the training hook)
   spectramr report -e experiments/results/<run>/ -c experiments/inprogress/<paradigm>/<arm>.yaml

   # Toggle the QC figures / hub page / per-case plotly views (override the config)
   spectramr report -e <run>/ --no-html            # figures only, skip the hub page
   spectramr report -e <run>/ --qc --task reconstruction
   spectramr report -e <run>/ --no-interactive     # hub page without the per-case plotly views

   # Batch: report EVERY run under a cohort root + the campaign hub over them
   spectramr report --exp-dir experiments/results/ --recursive
   spectramr report -e experiments/results/vf/ --all -c <arm>.yaml   # config parity per run

   # Build the campaign hub over a run, a campaign or a folder of campaigns (no new figures)
   spectramr report -e <campaigns>/ --dashboard --out-root ~/dashboards/hub

Outputs land under ``<exp-dir>/<out-subdir>/`` (default ``report/``): the vector
+ raster figures, ``report_summary.md``, ``report_manifest.json``, and the run's hub
page under ``report/hub/`` (open ``run/<run_id>.html``; figures are linked from
``figures/``). When ``--interactive`` is on (the default) and the run recorded cases or
per-call metrics, the page adds hoverable group IQMs, metric distributions, Bland-Altman,
and **2-D + 3-D MRIQC-style slice viewers** (scrub subjects/slices, flick
Prediction/Target/\|Error\|). plotly.js is written once to ``_assets/`` so the page works
**offline** (no CDN). The 3-D viewer appears only when the run
recorded volumes (``reporting.record_volumes``); see :doc:`reporting`.
Both ``--interactive`` and the config's ``reporting.interactive`` are forwarded
(CLI wins). With ``--recursive`` (alias ``--all``/``-r``) ``--exp-dir`` is treated
as a *cohort root*: every run beneath it (any dir carrying
``logs/training_metrics.csv`` / ``final_metrics.json`` / ...) is reported and a
top-level dashboard ``index.html`` links them all; a failing run is logged and
skipped rather than aborting the batch. To fire the single-run report
automatically at the end of training, add a ``reporting:`` block
(``enabled: true``) to the run's YAML; see :doc:`reporting`.

Cluster diagnostics & global flags
----------------------------------

``spectramr doctor`` prints an environment snapshot — no job launched — so you can
confirm a node is set up before submitting:

.. code-block:: bash

   spectramr doctor                       # version, torch/CUDA, devices+memory,
                                        # cudnn flags, cache/data roots, SPECTRAMR_* knobs, SLURM
   spectramr doctor --json                # machine-readable (for SLURM prologue checks)
   spectramr doctor -c <arm>.yaml         # also validate the config loads against the schema
   spectramr doctor --require-cuda        # exit non-zero if no GPU is visible (pre-flight GATE)

``doctor`` is import-safe: torch is probed defensively, so it still runs (and
reports the failure) on a broken / CPU-only environment — exactly when you need
it. ``--require-cuda`` / ``-c`` make it a gate you can chain before ``train`` in
a SLURM script (``spectramr doctor --require-cuda -c arm.yaml && spectramr train -c arm.yaml``).

Global flags (before the subcommand):

* ``--version`` — print the installed version and exit.
* ``-v`` / ``--verbose`` — print full tracebacks on error (otherwise a concise
  one-line error is logged; the env var ``SPECTRAMR_DEBUG=1`` does the same).
* ``--log-level LEVEL`` — ``debug``, ``info``, ``warning``, ``error`` or ``critical``
  for this run. Beats ``SPECTRAMR_LOG_LEVEL`` and the config's
  ``logging.sinks.level``; an unknown value exits ``2``. ``train --debug`` is
  shorthand for ``--log-level debug``.

**Error boundary.** ``main()`` wraps the dispatch: ``Ctrl-C`` exits ``130`` with
a clean message (no raw ``KeyboardInterrupt`` traceback in the SLURM log), a
handler's own ``sys.exit`` code is preserved, and any other exception becomes a
concise error + exit ``1`` (full traceback only under ``-v`` / ``SPECTRAMR_DEBUG``).

Ablation studies
----------------

``spectramr ablation`` trains the baseline config plus one variant per
``--vary`` override, then writes ``ablation_results.json`` with the
baseline→variant delta and percent change per validation metric.

.. code-block:: bash

   spectramr ablation \
       --config <your-config>.yaml \
       --vary model.model_kwargs.force_pure_kspace=false \
       --output-dir experiments/results/fpk_ablation \
       --device cuda

* ``--vary DOTTED.PATH=VALUE`` (repeatable) — each defines one variant. The
  value is type-coerced exactly like ``--override`` (``false`` → ``bool``,
  ``1e-4`` → ``float``, ``none`` → ``None``). A spec without ``=`` raises at
  parse time (no silent fallback).
* ``--max-iterations N`` — caps iterations per arm for quick local sweeps
  (folded into every variant *and* the baseline for a fair comparison).
* ``--output-dir`` — defaults to ``<config_stem>_ablation/``.

Under the hood the command calls
:func:`spectramr.pipelines.ablation.run_ablation_study` with the default
training-backed evaluator
:func:`spectramr.pipelines.ablation.train_and_score`, which trains each config
via :func:`spectramr.pipelines.train.run_training_pipeline` and reads the best
validation metrics back from ``validation_metrics.csv``.

Verifying a run against its declaration
---------------------------------------

``spectramr verify-run RUN_DIR`` reads three artifacts of a finished or running
run and builds no model: ``resolved_config.json`` (the declared side),
the step-0 trace that training writes beside it, and ``provenance.json``.

.. code-block:: bash

   spectramr verify-run experiments/results/<arm>            # table
   spectramr verify-run experiments/results/<arm> --json     # machine-readable
   spectramr verify-run <run_dir> --trace <run_dir>/step0_trace.json
   spectramr verify-run experiments/results/<arm> --strict   # a partial plan exits 2

Each row compares one fact: the strategy class, the generator class, the output
domain (complex or real) and spatial rank, the paradigm, every declared loss
term, every declared metric against the first validation pass's keys, and every
declared held-out level against its ``val_*_heldout_x*``, ``val_*_valtwin_x*`` or
``val_ood_*x_*`` keys. The declared facts come from the artifact's ``_facts``
block when it has one, and otherwise are recomputed with ``extract_facts`` from
its ``_declared`` block; the ``source`` column says which. A fact neither side
can state is ``unverified``, never ``pass``.

The arm's ``PLAN.bend`` is also checked with the Bend kernel (``bend --verdict``),
one ``plan`` row per declared intent (the strategy that resolves, the losses that
reach the objective, the metrics that are measured): ``pass`` when the kernel proves
it, ``fail`` when it refutes it, ``unverified`` when the facts cannot state it. All
theorems are checked in one call; only when that call fails is each intent re-run on
its own to name the ones that break. A timeout or output that is neither a proof nor
a refutation leaves every intent ``unverified`` and exits ``2``.

The arm's plan verdict follows Article 5 of the constitution, *unverified is not a
pass*: ``failed`` when any intent is refuted, otherwise ``partial`` when any applicable
intent is unverified, otherwise ``proven``. A ``partial`` plan is printed as a
``PLAN.bend PARTIAL`` line naming the unverified intents (on stderr under ``--json``).
When ``bend`` is not installed, every theorem's row is ``unverified`` with the reason
``bend not installed`` and the plan is ``partial``; the run's other rows decide the
exit code.

Without ``--trace`` the trace of the run's latest segment is read: the
``step0_trace.resume_<n>.json`` with the largest ``n``, else ``step0_trace.json``.

Exit codes: ``0`` every row agrees (unverified rows are listed but do not fail),
``1`` at least one row fails, ``2`` there is no trace or the trace cannot be read
(a ``recorder_error``, an unknown schema version or term status), ``bend`` ran but
could not decide ``PLAN.bend``, or, under ``--strict``, the plan is ``partial``.

When to use ``ablation`` vs ``campaign`` vs ``hpo``
---------------------------------------------------

All three run more than one configuration; they differ in scale and venue:

.. list-table::
   :header-rows: 1
   :widths: 14 30 30 26

   * - Command
     - What it does
     - Where / how
     - Use when
   * - ``ablation``
     - Baseline + N single-knob ``--vary`` variants; automated delta report
     - **Local, sequential**, one process
     - A few variants, interactive, single GPU
   * - ``campaign``
     - Many declared arms (``CampaignConfigSchema``); leaderboard + reports
     - **Cluster (SLURM)**, parallel
     - Large studies, many arms
   * - ``hpo``
     - Optuna search over a base YAML; each trial a subprocess
     - Local or cluster, sampler/pruner-driven
     - Tuning continuous/categorical hyperparameters

.. warning::

   ``ablation`` trains the baseline and every variant **sequentially in one
   process**. For many arms or long runs, prefer ``campaign`` so arms run in
   parallel on the cluster.

Related verbs
-------------

``predict`` is the ``--model`` spelling of ``infer``: the same
``run_inference_pipeline`` behind the same preamble. Both take their settings
from the ``resolved_config.json`` beside the checkpoint when it exists
(``--config`` optional; the YAML is used when the artifact is absent or predates
its ``_declared`` block, and under ``--from-yaml``); see
:doc:`running_pipelines`. A key that the schema removed after the run was written
(``config/schemas/removals.py``) is dropped from the artifact with a warning
naming it, because nothing read it; any other key the schema refuses still fails
the rebuild, and a training YAML that declares a removed key is still refused.

``predict --acceleration R`` (cold diffusion only) reproduces what validation
scores at ``R``. A fully sampled input is masked to the rung for ``R``, counted
over the lines its ISMRMRD header says were acquired, and the reverse loop starts
at that rung's timestep. Validation resolves the rung through the same owner,
``models/diffusion/cold_rung.py``. If the input file carries its own ``mask``
dataset, it is treated as already undersampled. That mask is passed to the
sampler unchanged, and the start timestep comes from ``R``, or from the mask's
acceleration over the acquired lines when ``R`` is not given. Predict refuses an
``R`` that the schedule does not realise, which is a level validation would skip.
It also refuses ``--acceleration`` on an input that is not fully sampled. Without
the flag or a file mask, predict behaves as before: it infers the mask and starts
at ``T - 1``. The rung each file was sampled from is stamped as
``rung_at_predict`` in the result and in the run summary.

``infer --test-split --checkpoint <run>/checkpoints/<step> --config <arm>.yaml`` scores
the arm's held-out test set (``data.source.test_index_path``) on that checkpoint and
writes ``test/final_eval.json`` into the checkpoint's own run directory. An arm with
``data.source.test_pass: infer`` is scored only this way; the default ``train_end``
also scores it once when training finishes. A sharded arm (deepspeed, FSDP) is launched
under ``torchrun`` as its training was. Only the test set is scored; ``--with-validation``
(also on ``campaign infer``) runs a full validation pass first and writes its metrics to
the same directory. When the test set is carved from a paired
manifest by the config rather than named by file, the first run writes
``test_split.json`` (strategy, fractions, manifest digest, test subjects) into its run
directory, and every later run on that directory raises if it derives a different set.

``experiment`` is a thin experiment-named wrapper over ``train``: it translates
``--experiment`` / ``--max-epochs`` / ``--checkpoint-interval`` into config
overrides (``training.output_dir`` / ``training.epochs`` /
``checkpoint.save_interval``) and runs the canonical ``run_training_pipeline``.

The first call in a fresh process is slow
-----------------------------------------

The first heavy verb (``train`` / ``audit`` / ``infer`` / …) in a fresh process
imports PyTorch and the model registry (transitively monai and torchio). Cold,
that is tens of seconds. ``import spectramr``, ``spectramr --help`` and the
lightweight verbs (``doctor``, ``campaign``, ``regulatory``, ``launch``) never
import torch and stay fast.

Before dispatching a heavy verb, one line goes to **stderr** — never stdout, so
``audit --json | jq`` stays parseable::

   ⏳ spectramr audit: importing PyTorch + model registry (first call in a fresh process is slow, ~30–60 s)…

Silence it in batch jobs with ``SPECTRAMR_QUIET=1`` or
``SPECTRAMR_SUPPRESS_CLINICAL_WARNING=1`` (the switch that silences the clinical
banner silences this too).
