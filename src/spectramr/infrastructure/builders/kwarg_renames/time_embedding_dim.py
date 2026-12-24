"""Time-embedding width: ``time_embedding_dim`` (owner pick 2026-11-23); ``time_dim``, ``time_embed_dim`` and ``time_emb_dim`` retire."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for a time-embedding width"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "time_dim",
        "time_embedding_dim",
        (
            "cascaded_diffusion",
            "consistency_model",
            "doob_marginal_score_unet",
            "doob_residual_score_unet",
            "field_guided_score_unet",
            "field_physics_score_unet",
            "guided_diffusion",
            "hrf_diffusion_prior",
            "hybrid_transformer_diffusion",
            "kan_unet",
            "mrf_tangent_score",
            "riemannian_diffusion_qmap",
            "swin_hybrid_unet",
            "tangent_spd_diffusion",
            "tjl_mrf_estimator",
            "vit_hybrid_unet",
        ),
    ),
    (
        "time_emb_dim",
        "time_embedding_dim",
        (
            "conditional_diffusion",
            "conditional_diffusion_generator",
            "diffusion_sr",
        ),
    ),
    (
        "time_embed_dim",
        "time_embedding_dim",
        (
            "hdsf_hld_mamba",
            "hld_mamba",
            "sense_bridge_patchgan_conditioned",
            "velocity_network",
        ),
    ),
)
