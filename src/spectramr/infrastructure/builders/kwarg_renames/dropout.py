"""Probability of dropping a unit: ``dropout`` (owner pick 2026-11-23); ``drop_path_rate`` and ``attn_drop_rate`` keep their names."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for a dropout probability"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "drop_rate",
        "dropout",
        (
            "cycle_physio_diff",
            "monai_swin_unetr_3d",
            "swin_hybrid_unet",
            "swin_kan_generator",
            "vit_hybrid_unet",
        ),
    ),
    (
        "dropout_rate",
        "dropout",
        (
            "fusion_unet",
            "latent_discriminator",
            "multi_contrast_fusion",
            "multi_contrast_fusion_generator",
            "multicontrast_fusion",
            "sparse_vae",
            "sparse_vae_generator",
            "unetr_generator",
            "vae",
            "vae_generator",
        ),
    ),
)
