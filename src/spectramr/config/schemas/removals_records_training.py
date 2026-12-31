"""Removed keys of the undersampling, training, adapters, logging and optimization blocks.

One of the record groups :mod:`removals` concatenates into ``REMOVALS``.
"""

from __future__ import annotations

from .removals_record import RemovalRecord

RECORDS: list[RemovalRecord] = [
    # One name for the ramp (owner directive 2026-11-18). Its value never reached the
    # resolver, so carrying it to schedule_type would change the ramp a run trained on.
    RemovalRecord(
        "undersampling.acceleration_schedule",
        "2026-11-20",
        "resolve_undersampling_kwargs reads only schedule_type, so a declared value "
        "built the generator's power_law ramp; no loadable config declared it.",
        live="undersampling.schedule_type",
    ),
    # A removal, not a rename: the frozen configs of existing runs carry it and must rebuild.
    RemovalRecord(
        "training.batch_size",
        "2026-12-26",
        "One batch size, owned by the loader. The `training:` copy was an untyped extra the "
        "data pipeline never read, and it could disagree with the one that ran.",
        live="data.loader.batch_size",
    ),
    RemovalRecord(
        "training.lambda_recon",
        "2026-11-26",
        "Loss weights are declared as `weight` entries of the losses.*_losses lists.",
    ),
    RemovalRecord(
        "training.forward_operator",
        "2026-11-26",
        "The forward operator is assembled from the physics and undersampling blocks.",
    ),
    RemovalRecord(
        "undersampling.line_axis",
        "2026-11-26",
        "The masked axis comes from data.acquisition.phase_encode_axis and "
        "undersampling.mask_direction (#2160).",
        live="data.acquisition.phase_encode_axis",
    ),
    RemovalRecord(
        "adapters.pre_loss_pred",
        "2026-11-26",
        "No loss path applied the hook (#1777); fix a model/loss domain mismatch through "
        "losses.output_domain or the model.",
    ),
    RemovalRecord(
        "logging.wandb_project",
        "2026-11-26",
        "Weights & Biases is deferred by owner decision (2026-08-12, #675); TensorBoard "
        "is the only tracking backend.",
        live="logging.tracking.service",
    ),
    RemovalRecord(
        "logging.wandb_entity",
        "2026-11-26",
        "Weights & Biases is deferred by owner decision (2026-08-12, #675); TensorBoard "
        "is the only tracking backend.",
        live="logging.tracking.service",
    ),
    RemovalRecord(
        "training.beta_start",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
        live="training.diffusion.beta_start",
    ),
    RemovalRecord(
        "training.beta_end",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
        live="training.diffusion.beta_end",
    ),
    RemovalRecord(
        "training.guidance_prob",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
        live="training.field_guided_diffusion.guidance_prob",
    ),
    RemovalRecord(
        "training.enable_classifier_free_guidance",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
    ),
    RemovalRecord(
        "training.enable_data_consistency",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
    ),
    RemovalRecord(
        "training.enforce_zero_terminal_snr",
        "2026-11-26",
        "Never read at the flat `training:` path (the dead TrainingConfigDiffusion family "
        "declared it); the diffusion readers use the nested blocks.",
    ),
    RemovalRecord(
        "training.operator_id.soft_truncation_tau",
        "2026-11-26",
        "No Gibbs soft-projection exists: the truncation generator uses a hard k-space "
        "mask, so the sharpness had nothing to set.",
        mount="training.operator_id",
    ),
    RemovalRecord(
        "training.flow.sampling_method",
        "2026-11-26",
        "FlowMatchingStrategy integrates one fixed Euler loop with a solver choice nowhere; nothing read the key.",
        mount="training.flow",
    ),
    RemovalRecord(
        "training.flow.reflow_iterations",
        "2026-11-26",
        "FlowMatchingStrategy integrates one fixed Euler loop with a reflow stage nowhere; nothing read the key.",
        mount="training.flow",
    ),
    RemovalRecord(
        "training.flow.guidance_scale",
        "2026-11-26",
        "FlowMatchingStrategy integrates one fixed Euler loop with classifier-free guidance nowhere; nothing read the key.",
        mount="training.flow",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.n_mamba_layers",
        "2026-11-26",
        "The navigator is built from model.model_kwargs; this copy was never read.",
        mount="training.se3_equivariant_navigator",
        live="model.model_kwargs.num_mamba_layers",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.d_state",
        "2026-11-26",
        "The navigator is built from model.model_kwargs; this copy was never read.",
        mount="training.se3_equivariant_navigator",
        live="model.model_kwargs.d_state",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.d_conv",
        "2026-11-26",
        "The navigator is built from model.model_kwargs; this copy was never read.",
        mount="training.se3_equivariant_navigator",
        live="model.model_kwargs.d_conv",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.dc_navigator_sample_rate_Hz",
        "2026-11-26",
        "The navigator is built from model.model_kwargs; this copy was never read.",
        mount="training.se3_equivariant_navigator",
        live="model.model_kwargs.dc_navigator_sample_rate_hz",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.bio_harmonic_freqs_Hz",
        "2026-11-26",
        "The navigator is built from model.model_kwargs; this copy was never read.",
        mount="training.se3_equivariant_navigator",
        live="model.model_kwargs.bio_harmonic_freqs_hz",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.ib_beta_plus",
        "2026-11-26",
        "SE3EquivariantNavigatorStrategy has no information-bottleneck term; nothing read the key.",
        mount="training.se3_equivariant_navigator",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.ib_beta_minus",
        "2026-11-26",
        "SE3EquivariantNavigatorStrategy has no information-bottleneck term; nothing read the key.",
        mount="training.se3_equivariant_navigator",
    ),
    RemovalRecord(
        "training.se3_equivariant_navigator.infonce_temperature",
        "2026-11-26",
        "SE3EquivariantNavigatorStrategy has no information-bottleneck term; nothing read the key.",
        mount="training.se3_equivariant_navigator",
    ),
    RemovalRecord(
        "training.spectra_tta.num_inner_steps",
        "2026-11-26",
        "The strategy takes one step per batch on the optimizer's rate and has no inner loop; nothing read the key.",
        mount="training.spectra_tta",
    ),
    RemovalRecord(
        "training.spectra_tta.learning_rate",
        "2026-11-26",
        "The strategy takes one step per batch on the optimizer's rate and has no inner loop; nothing read the key.",
        mount="training.spectra_tta",
    ),
    RemovalRecord(
        "training.dispersion_bloch_ae.num_pools",
        "2026-11-26",
        "The model and the identifiability audit read model.model_kwargs; the training copy was a second owner.",
        mount="training.dispersion_bloch_ae",
        live="model.model_kwargs.num_pools",
    ),
    RemovalRecord(
        "training.dispersion_bloch_ae.fields_present",
        "2026-11-26",
        "The model and the identifiability audit read model.model_kwargs; the training copy was a second owner.",
        mount="training.dispersion_bloch_ae",
        live="model.model_kwargs.fields_present",
    ),
    RemovalRecord(
        "training.dispersion_bloch_ae.init_tau_c",
        "2026-11-26",
        "The model and the identifiability audit read model.model_kwargs; the training copy was a second owner.",
        mount="training.dispersion_bloch_ae",
        live="model.model_kwargs.init_tau_c",
    ),
    RemovalRecord(
        "training.dispersion_bloch_ae.tau_c_bounds",
        "2026-11-26",
        "The model and the identifiability audit read model.model_kwargs; the training copy was a second owner.",
        mount="training.dispersion_bloch_ae",
        live="model.model_kwargs.tau_c_bounds",
    ),
    RemovalRecord(
        "training.dispersion_bloch_ae.n_pools",
        "2026-11-26",
        "Renamed to num_pools, which is now model.model_kwargs.num_pools.",
        mount="training.dispersion_bloch_ae",
        live="model.model_kwargs.num_pools",
    ),
    RemovalRecord(
        "training.federated_config.client_fraction",
        "2026-11-26",
        "Only 1.0 was accepted (no client subsampling exists), so the key could not vary a run.",
        mount="training.federated_config",
    ),
    RemovalRecord(
        "training.ib_vf.navigator_source",
        "2026-11-26",
        "The strategy always reads the central readout line; only a health check read the key.",
        mount="training.ib_vf",
    ),
    RemovalRecord(
        "training.services",
        "2026-11-27",
        "Its ten enable_* switches (logging, checkpointing, profiling, metrics_tracking, "
        "visualization, early_stopping, validation, brain_extraction, co_registration, "
        "memory_optimization) had no reader; each service is configured by its own block.",
    ),
    # The nested spellings and the flat ones they were folded from (renames phase 8).
    *(
        RemovalRecord(legacy, "2026-11-27", reason, mount=mount)
        for legacy, mount, reason in (
            (
                "optimization.memory.enable_batch_size_optimization",
                "optimization.memory",
                "No code searched for a batch size; the budget owner is core.memory_budget.",
            ),
            (
                "optimization.optimize_batch_size_for_memory",
                None,
                "No code searched for a batch size; the budget owner is core.memory_budget.",
            ),
            (
                "optimization.memory.cleanup_interval",
                "optimization.memory",
                "No periodic memory cleanup exists to pace.",
            ),
            (
                "optimization.memory_cleanup_interval",
                None,
                "No periodic memory cleanup exists to pace.",
            ),
            (
                "optimization.memory.monitoring_interval",
                "optimization.memory",
                "The memory monitor runs every step when enable_monitoring is on; no cadence exists.",
            ),
            (
                "optimization.memory_monitoring_interval",
                None,
                "The memory monitor runs every step when enable_monitoring is on; no cadence exists.",
            ),
            (
                "optimization.memory.enable_fragmentation_mitigation",
                "optimization.memory",
                "Fragmentation is handled by PYTORCH_CUDA_ALLOC_CONF, which main.py sets.",
            ),
            (
                "optimization.enable_memory_fragmentation_mitigation",
                None,
                "Fragmentation is handled by PYTORCH_CUDA_ALLOC_CONF, which main.py sets.",
            ),
        )
    ),
]
