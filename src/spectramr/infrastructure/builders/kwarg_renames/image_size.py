"""Spatial extent of the input: ``image_size``; ``img_size`` and ``im_size`` retire."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for a spatial extent"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "img_size",
        "image_size",
        (
            "causal_transformer",
            "cycle_physio_diff",
            "deeponet",
            "generative_world_model",
            "gflownet",
            "gflownet_generator",
            "kspace_gpt",
            "kspace_gpt_foundation",
            "mae",
            "mae_mri",
            "medical_dino",
            "medical_dino_encoder",
            "mk_recon",
            "rl_acquisition_agent",
            "rl_scanner",
            "simae",
            "style_kan_gan",
            "swin_kan_generator",
            "unetr_generator",
            "unrolled_list",
            "unrolled_reconstruction",
            "varnet",
            "world_model",
        ),
    ),
    (
        "im_size",
        "image_size",
        (
            "dynamic_mr_nerf",
            "graph_unet",
            "graph_unet_diffusion",
        ),
    ),
)
