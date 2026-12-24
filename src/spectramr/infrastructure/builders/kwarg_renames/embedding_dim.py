"""Embedding width: ``embedding_dim`` (owner pick 2026-11-23, with ``time_embedding_dim``); ``embed_dim`` retires."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for an embedding width"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "embed_dim",
        "embedding_dim",
        (
            "bch_operator_conditioner",
            "cross_attention_oracle_unet",
            "cycle_physio_diff",
            "efficient_transformer",
            "fourier_kan_swin",
            "hierarchical_vq_vae",
            "mae",
            "mae_mri",
            "medical_dino",
            "medical_dino_encoder",
            "mk_recon",
            "recon_former",
            "simae",
            "spectral_graph",
            "stable_vit",
            "structure_tensor_transformer",
            "swin_hybrid_unet",
            "swin_kan_generator",
            "swin_mamba_kan",
            "umr_fm",
            "vit_hybrid_unet",
        ),
    ),
)
