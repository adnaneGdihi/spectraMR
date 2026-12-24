# HPO Guide

`spectramr hpo` runs an Optuna study that a **study file** describes. The principle is that your file is the
chosen set: its `parameters` are the search space, and the infrastructure accommodates what you ask for. Nothing
is searched that you did not name, and a request that cannot be honoured raises with the reason and what to change.

```bash
spectramr hpo experiments/hpo/<paradigm>/<name>.hpo.yaml                 # run (resumes if the output dir holds the study)
spectramr hpo experiments/hpo/<paradigm>/<name>.hpo.yaml --check         # resolve and validate, print the space, run no trial
spectramr hpo S.hpo.yaml --num-trials 40 --timeout-hours 12 --output-dir D --seed 3   # the only command-line overrides; --seed sets run.seeds.hpo_study
```

On SLURM submit with `sbatch --gpus=1 --wrap "spectramr hpo S.hpo.yaml"`. The study process and its trials share the job's GPU.

## The study file

```yaml
base: experiments/inprogress/<paradigm>/<arm>.yaml     # a config 1.0 arm; left byte-identical
objective: {metric: val_psnr, direction: maximize}     # exact column of validation_metrics.csv
parameters:                                            # the search space
  optimization.optimizer.learning_rate: {dist: loguniform, low: 1.0e-05, high: 3.0e-04}
  training.diffusion.guidance_scale:    {dist: uniform, low: 2.0, high: 6.0}
  losses.kspace_losses[name=sobolev_kspace].weight: {dist: loguniform, low: 0.005, high: 0.5}
```

That is the whole minimal file: `base`, `objective`, `parameters`. A study file has no `config_version` (it is not an
arm), and lives under `experiments/hpo/<paradigm>/`, not beside the arm.

Optional controls, with the defaults used when you leave them out (the manifest records the effective values and
which were defaulted):

| Key | Default | Meaning |
|---|---|---|
| `space` | none | `default` adds the strategy's default table (below) to `parameters`; a `parameters` entry for the same path replaces its range |
| `num_trials` | 20 | total trials the study should hold; resuming with a larger value runs the difference |
| `timeout_hours` | none | wall-clock limit for one session |
| `max_iterations_per_trial` | the base arm's `training.max_iterations` | budget of each trial; required when the arm is epoch-bounded |
| `sampler` | `{name: tpe}` | `tpe`, `random`, `cmaes` or `nsgaii` |
| `pruner` | `none` | `none`, `median`, `hyperband`, `successive_halving` (single objective only; ASHA is spelled `successive_halving`; `bohb` and `pbt` are refused by name). Any pruner needs `fidelity` |
| `fidelity` | none | `{pilot_report, min_resource, reduction_factor: 3, min_spearman: 0.7}`; required with a pruner, forbidden without one. `pilot_report` is written by a finished `pruner: none` run of the same study: `spectramr hpo S.hpo.yaml --write-pilot DEST`; it needs 10 complete trials and a rank correlation of the step-`min_resource` value with the final value of at least `min_spearman` |
| `storage` | a journal file `<output_dir>/study.journal` | an Optuna storage URL; the journal is safe on shared filesystems |
| `output_dir` | `<base training.output_dir>/hpo/<file stem>` | where results go |

An empty space (no `parameters` and no `space: default`) raises.

### Spelling is strict

`dist` is required and is `uniform`, `loguniform`, `int_uniform`, `int_loguniform` or `categorical` (with `choices`).
Bounds are YAML numbers: YAML reads `1e-5` as a string, so write `1.0e-05`. Integer distributions take whole
numbers. `low` is below `high`, and above zero for the log distributions. `choices` are scalars of one type. There
are no aliases, no tuple shorthand and no other keys.

### Objectives

`objective` is one mapping or a list of them. With several, the study is multi-objective: Optuna gets
`directions=[...]`, a trial returns one value per objective read from its own `validation_metrics.csv`, and a trial
missing any of them fails the study (a sentinel would rank). Pruning is single-objective only. Declare the direction
of each metric; it must agree with the metric registry where the registry knows it.

## The default space

`space: default` yields every row of `KNOBS` (`application/hpo/strategy_spaces.py`) whose family applies to the
arm's strategy class and whose switch is on for the arm: the shared core (learning rate, weight decay, Adam betas,
warmup, clip value, EMA decay), adversarial weights, diffusion (`timesteps`, `noise_schedule`, `cond_drop_prob`,
`guidance_scale`) and the VAE / VQ-VAE loss weights. `training.<strategy block>` and `model.model_kwargs` knobs are
never in the default; list them under `parameters`, and the arm must already declare them.

## What raises, and why

Every space is checked before trial 1 (`--check` runs only this):

* a path not in the 1.0 schema (a legacy spelling is folded through `RENAMES`);
* a path the arm never reads: its family does not apply, its switch is off (`ema.decay` with `ema.enabled: false`),
  a `training.<block>` belongs to another strategy, or it is outside the audited table and the arm does not declare it;
* a bound or choice the field's validator rejects.

Each message says which rule fired and what to change.

## Exporting the best arm

At the end of a run, `<output_dir>/best_arm.yaml` is the **base arm** with the best trial's searched values applied
(the base arm's own `training.max_iterations` stays; `metadata.name` becomes the file stem; `training.output_dir` is
dropped so the new arm derives its own). It is load-validated, and a comment header names the study, the trial, its
objective values and the study's identity hash.

A multi-objective study has no single best trial. Add `select: {metric: val_psnr}` to the study file to export the
best trial on that metric *within the Pareto front*; with no `select`, the run writes the front to `best_trial.json`
and no `best_arm.yaml`.

```bash
spectramr hpo S.hpo.yaml --export-best experiments/inprogress/<paradigm>/<arm>_tuned.yaml          # best / selected
spectramr hpo S.hpo.yaml --export-best experiments/inprogress/<paradigm>/<arm>_tuned.yaml --trial 7  # a COMPLETE trial of your choice
```

`--export-best` runs no trial; the destination must not exist and must lie under `experiments/inprogress/`. `--write-pilot` also runs no trial.

## Results

`<output_dir>/` holds `study_manifest.json` (written before trial 1: the identity block, the effective controls, the
code and Optuna versions), `sessions.jsonl`, `trials.csv`, `best_trial.json` (the best trial, or the Pareto front) and
`trials/trial_NNNN/` (its config, `train.log`, logs and checkpoints). On resume the identity block (base arm hash,
space, objectives, trial budget per trial, sampler, pruner) is recomputed and must match; the trial count and timeout
are budget and never compared. The study seed is the base arm's `run.seeds.hpo_study` (default 0; `sampler.seed` is refused) and is offset by the trials already run.

## Parallel workers

Run several SLURM jobs against one `output_dir` and storage, each with its own `--seed`. The manifest check makes
every worker run the same study. There is no `n_jobs`.

## History

Studies run before 2026-11-27 minimised every objective and negated loss-like ones, so they selected the worst trial;
their `best_config.yaml` files are invalid and must be rerun.
