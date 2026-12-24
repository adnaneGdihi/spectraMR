"""Names rejected from the model registry, with the rationale for each."""

# ---------------------------------------------------------------------------
# Rejected aspirational model names (Phase 4 of
# TODO/deleted_model_types_reimplementation_plan.md).
#
# These 24 names appeared in the d8ccb8452 deletion ledger with NO implementing
# class anywhere. Unlike the Phase-3 set (glow, blurring_diffusion, ... — now
# implemented) and the Phase-1 aliases (e.g. reversible_network → invertible_
# network), these are rejected: each is either an under-specified umbrella name
# with no anchor paper, a misfiled non-model (operator / procedure), or a
# speculative variant already subsumed by an implemented family. Re-adding any
# of them to VALID_MODEL_TYPES re-creates the "audit-surface lie" the deletion
# fixed. The namespace-axis audit check consults this set to emit the rejection
# rationale as the fix hint instead of a generic "NOT FOUND in registry".
# ---------------------------------------------------------------------------
REJECTED_NAMES: dict[str, str] = {
    # Under-specified umbrella names — no anchor paper, so the name is
    # marketing not specification. File a real impl under the chosen paper's
    # specific name instead.
    "advanced_vae_latent": "under-specified umbrella name; no anchor paper",
    "attention_dense": "under-specified umbrella name; no anchor paper",
    "autoregressive_decoder": "under-specified umbrella name; no anchor paper",
    "contrastive_network": "under-specified umbrella name; no anchor paper",
    "dense_prediction_unet": "under-specified umbrella name; no anchor paper",
    "dynamic_unet": "under-specified umbrella name; no anchor paper",
    "hyperspherical_network": "under-specified; use hyperspherical_vae instead",
    "mesh_mri": "under-specified umbrella name; no anchor paper",
    "uncertain_pyramid": "under-specified umbrella name; no anchor paper",
    "universal_adapter": "under-specified umbrella name; no anchor paper",
    "student_unet": "under-specified distillation stub; no anchor paper",
    # Misfiled non-models — an operator or a procedure, not an architecture.
    "max_pool": "a pooling operator, not a model architecture",
    "pareto_optimization": "a multi-objective procedure, not a model",
    # Subsumed by existing primitives / losses.
    "epistemic_aleatoric": "covered by evidential + uncertainty losses on heads",
    # Speculative GAN/VAE variants — no anchor paper; implemented families
    # (glow, progressive_gan, hierarchical_vq_vae, hyperspherical_vae, moe_vae,
    # beta_vae_gan) cover the scientifically-grounded cases.
    "score_based_gan": "speculative variant; no anchor paper",
    "sn_gan": "spectral-norm is a layer flag, not a distinct model",
    "unet_gan": "speculative variant; use a discriminator + UNet generator",
    "topographic_vae": "speculative variant; no anchor paper",
    "recursive_cascade": "speculative variant; no anchor paper",
    "recursive_residual": "speculative variant; no anchor paper",
    "wasserstein_vae": "speculative variant; no anchor paper",
    # TRELLIS speculative variants — the implemented trellis_*_vae set covers
    # the structured-latent family; these have no formulation.
    "trellis_diffusion": "speculative TRELLIS variant; no formulation",
    "trellis_image_large": "speculative TRELLIS variant; no formulation",
    "trellis_volume": "speculative TRELLIS variant; no formulation",
}
