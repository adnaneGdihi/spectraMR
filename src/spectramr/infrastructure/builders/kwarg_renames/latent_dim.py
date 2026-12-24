"""Latent width: ``latent_dim`` (owner pick 2026-11-23); the schema field ``model.z_dim`` retires through RENAMES."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for a latent width"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "z_dim",
        "latent_dim",
        (
            "disentangled_mri",
            "disentangled_vae",
            "progressive_gan",
            "style_kan_gan",
            "stylegan",
            "stylegan2",
            "stylegan_kan_gen",
            "swin_kan_transformer",
            "swin_transformer_kan",
        ),
    ),
)
