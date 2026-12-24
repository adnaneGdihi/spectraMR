"""Learned unrolled stage count: ``num_cascades`` (owner pick 2026-11-23); non-learned solver loops keep ``num_iterations``."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard name for a learned unrolled stage count"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "num_iterations",
        "num_cascades",
        (
            "MambaReconstruction",
            "cs_lista_wavelet_sense",
            "cs_pnp_unet_sense",
            "deep_unfolding",
            "learned_dictionary",
            "mamba_reconstruction",
            "mambareconstruction",
            "physics_driven",
            "physics_driven_network",
            "pimn",
            "pinn",
        ),
    ),
    (
        "num_iters",
        "num_cascades",
        ("ls_ista",),
    ),
    (
        "num_unrolls",
        "num_cascades",
        (
            "unrolled_list",
            "unrolled_reconstruction",
        ),
    ),
    (
        "n_cascades",
        "num_cascades",
        (
            "ensemble_varnet_diffusion",
            "meta_varnet_recon_variant",
        ),
    ),
    (
        "iterations",
        "num_cascades",
        (
            "modl_ulf",
            "unrolled_tissue_net",
        ),
    ),
)
