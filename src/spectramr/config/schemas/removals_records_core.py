"""Removed keys of the model, validation, checkpoint, parallel, metrics and early-stopping blocks, plus the first training and physics records.

One of the record groups :mod:`removals` concatenates into ``REMOVALS``.
"""

from __future__ import annotations

from .removals_record import RemovalRecord

_SINCE = "2026-10-04"

RECORDS: list[RemovalRecord] = [
    RemovalRecord(
        "model.base_diffusion_config",
        "2026-11-23",
        "The adversarial-purification wrapper takes its diffusion model as a child node, "
        "{type, params}: base_model_type becomes `type` and base_model_kwargs `params`.",
        live="model.model_kwargs.base",
        was_read=True,
        carry_value=True,
    ),
    RemovalRecord(
        "model.denoising_model",
        "2026-11-23",
        "The diffusion wrappers take their denoiser as a child node, {type, params}, under "
        "model_kwargs; its `type` or `model_type` key becomes `type` and the rest `params`.",
        live="model.model_kwargs.denoising_model",
        was_read=True,
        carry_value=True,
    ),
    # Declared by four schema classes and ~450 arms (all false); no code read it, and
    # mixed precision for diffusion is not implemented. Two of the four classes are not
    # reachable from a settings document, so only the two YAML-reachable blocks refuse it.
    *(
        RemovalRecord(
            f"{block}.enable_diffusion_amp",
            "2026-11-26",
            "Mixed precision for diffusion is not implemented, so the flag switched nothing.",
            mount=block,
        )
        for block in ("training.diffusion", "losses.diffusion")
    ),
    RemovalRecord(
        "validation.use_training_loss",
        _SINCE,
        "Validation never chose its loss by it (#568).",
    ),
    RemovalRecord(
        "validation.visualization_dir",
        _SINCE,
        "No visualization was ever written there (#563).",
    ),
    RemovalRecord(
        "validation.num_visualizations",
        _SINCE,
        "No image logger read the count (#563).",
    ),
    RemovalRecord(
        "validation.validation_dir",
        "2026-12-22",
        "Without a separate validation index, data.split.validation_fraction applies.",
        live="data.source.validation_index_path",
    ),
    RemovalRecord(
        "validation.enable_validation_augmentation",
        "2026-10-25",
        "The validation transform chain builds no augmentation step, so the flag "
        "switched nothing; all 136 arms that set it said false.",
    ),
    *(
        RemovalRecord(
            f"model.{key}",
            "2026-11-13",
            "The central initialiser that took it had no caller, so every model kept "
            "its constructor's own initialisation.",
            live="model.initialization",
        )
        for key in (
            "apply_weight_init",
            "weight_init_type",
            "weight_init_gain",
            "weight_init_activation",
        )
    ),
    RemovalRecord(
        "checkpoint.save_on_epoch",
        _SINCE,
        "No epoch-boundary checkpoint was ever written (#568).",
        live="checkpoint.save_interval",
    ),
    RemovalRecord(
        "checkpoint.keep_best_n",
        "2026-10-09",
        "The best checkpoint is one file, `best.<format>`, replaced on "
        "each improvement, so there was never a set of best files to bound (#1972).",
    ),
    RemovalRecord(
        "metrics.track_best_metric",
        _SINCE,
        "Best-model tracking never consulted it (#568).",
    ),
    RemovalRecord(
        "training.diffusion.degradation_dynamics",
        _SINCE,
        "No degradation schedule consulted it (#568).",
        mount="training.diffusion",
    ),
    RemovalRecord(
        "physics.data_consistency.acs_mask_center_fraction",
        _SINCE,
        "No DC path masks a fixed ACS fraction (#563).",
        live="undersampling.center_fraction",
        mount="physics.data_consistency",
    ),
    RemovalRecord(
        "physics.data_consistency.enable_acs_replacement",
        _SINCE,
        "No DC path replaces ACS lines (#563).",
        mount="physics.data_consistency",
    ),
    RemovalRecord(
        "physics.coil_sensitivity.estimation_method",
        _SINCE,
        "The coil-map estimator never read it (#306).",
        live="physics.coil_processing.estimation.method",
        mount="physics.coil_sensitivity",
    ),
    RemovalRecord(
        "training.num_workers",
        _SINCE,
        "No DataLoader read it (#557).",
        live="data.loader.num_workers",
    ),
    RemovalRecord(
        "training.enable_gradient_checkpointing",
        _SINCE,
        "model_factory stripped it before any generator saw it (#1135).",
        live="optimization.gradient.enable_checkpointing",
    ),
    RemovalRecord(
        "artifacts",
        _SINCE,
        "`artifacts.persistent_root` never set an output path (#698).",
        live="training.output_dir",
    ),
    RemovalRecord(
        "backend_acceleration",
        "2026-11-02",
        "The SPECTRA RISC-V chip backend it configured had no caller under "
        "train/infer/predict and was removed with it.",
    ),
    RemovalRecord(
        "early_stopping.check_interval",
        "2026-10-09",
        "Only `EarlyStoppingService.should_check` used it, and nothing called "
        "that; early stopping updates on every validation pass, so `patience` "
        "counts passes (#1555).",
        live="validation.schedule.interval_steps",
    ),
    RemovalRecord(
        "checkpoint.checkpoint_dir",
        "2026-10-10",
        "No checkpoint was written there: training saves to "
        "<training.output_dir>/checkpoints, and resume and run_summary look there; "
        "its one effect was an empty ./checkpoints under the launch directory (#2842).",
        live="training.output_dir",
    ),
    RemovalRecord(
        "checkpoint.save_dir",
        "2026-10-10",
        "It was the validation alias of `checkpoint.checkpoint_dir`, removed with it (#2842).",
        live="training.output_dir",
    ),
    RemovalRecord(
        "parallel.deepspeed.save_consolidated_best",
        "2026-10-10",
        "The best checkpoint now carries the gathered weights itself (a ZeRO-3 capture "
        "consolidates them on rank 0), so there is no separate consolidated file to "
        "switch off.",
        mount="parallel.deepspeed",
        was_read=True,
    ),
    RemovalRecord(
        "parallel.fsdp.buffer_dtype",
        "2026-10-24",
        "FSDP2 never casts module buffers: they keep their own dtype (float32 BatchNorm "
        "statistics stay float32), so there is nothing left for this to select.",
        mount="parallel.fsdp",
        was_read=True,
    ),
    RemovalRecord(
        "parallel.fsdp.limit_all_gathers",
        "2026-10-24",
        "An FSDP1 rate limiter; FSDP2 schedules its all-gathers itself and has no such option.",
        mount="parallel.fsdp",
        was_read=True,
    ),
    RemovalRecord(
        "parallel.fsdp.use_orig_params",
        "2026-10-24",
        "An FSDP1 flat-parameter switch; FSDP2 always keeps the original parameters, as DTensors.",
        mount="parallel.fsdp",
        was_read=True,
    ),
    RemovalRecord(
        "parallel.fsdp.activation_checkpointing",
        "2026-10-24",
        "It wrapped every leaf Linear/Conv2d (little saved, Conv3d skipped) and could "
        "double-checkpoint models that already checkpoint their own blocks; the model's "
        "set_grad_checkpointing is the one owner now.",
        live="optimization.gradient.enable_checkpointing",
        mount="parallel.fsdp",
        was_read=True,
        carry_value=True,
    ),
    RemovalRecord(
        "checkpoint.pretrained_path",
        "2026-10-10",
        "No reader loaded it; a warm-start is model.checkpoint_path.",
        live="model.checkpoint_path",
    ),
    RemovalRecord(
        "checkpoint.resume_training",
        "2026-10-10",
        "No reader consulted it; resuming is the --resume flag (a path, auto or if-present).",
    ),
    RemovalRecord(
        "checkpoint.resume_from",
        "2026-10-10",
        "The schema dropped it, so the distillation teacher it named never loaded.",
        live="training.distillation.teacher_checkpoint",
        carry_value=True,
    ),
    RemovalRecord(
        "training.tissue_prior_checkpoint",
        "2026-10-10",
        "Existence-checked, never loaded: no code read the weights (#647).",
        live="training.paired_synthesis.tissue_prior.checkpoint",
    ),
    RemovalRecord(
        "training.corruption_calibration_checkpoint",
        "2026-10-10",
        "Existence-checked, never loaded: no code read the weights (#647).",
        live="training.paired_synthesis.corruption.checkpoint",
    ),
    RemovalRecord(
        "training.bloch_manifold_dps.pretrained_score_checkpoint",
        "2026-10-10",
        "Existence-checked, never loaded: no code read the weights (#647).",
        mount="training.bloch_manifold_dps",
    ),
    RemovalRecord(
        "training.equivariance_conformal.pretrained_reconstructor_checkpoint",
        "2026-10-10",
        "Existence-checked, never loaded: no code read the weights (#647).",
        mount="training.equivariance_conformal",
    ),
    RemovalRecord(
        "training.phys_residual_conformal.pretrained_reconstructor_checkpoint",
        "2026-10-10",
        "Existence-checked, never loaded: no code read the weights (#647).",
        mount="training.phys_residual_conformal",
    ),
]
