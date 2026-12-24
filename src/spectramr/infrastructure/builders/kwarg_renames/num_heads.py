"""Attention head count: ``num_heads`` (the standard name); ``heads`` and ``n_heads`` retire."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for an attention head count"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "heads",
        "num_heads",
        (
            "graph_unet",
            "graph_unet_diffusion",
            "hybrid_transformer_diffusion",
            "llm_mri_foundation",
            "swin_kan_transformer",
            "swin_transformer_kan",
            "vit_kan",
            "vit_kan_generator",
        ),
    ),
    (
        "n_heads",
        "num_heads",
        (
            "ensemble_unet",
            "xdta",
        ),
    ),
)
