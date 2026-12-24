"""Boolean flags: ``use_<x>`` (R5): ``use_spectral_norm`` and ``use_batch_norm``."""

from __future__ import annotations

SINCE = "2026-11-24"
REASON = "the standard use_<x> name for a boolean flag"

RENAMES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "spectral_norm",
        "use_spectral_norm",
        (
            "conditional_patchgan_discriminator",
            "frequency_domain_discriminator",
            "kan_discriminator",
            "kspace_aware_discriminator",
            "kspace_discriminator",
            "latent_discriminator",
            "lcah_encoder",
            "multiscale_latent_discriminator",
            "patch_gan",
            "patch_gan_discriminator",
            "patch_latent_discriminator",
            "patchgan",
            "patchgan_3d_discriminator",
            "patchgan_discriminator",
            "realesrgan_discriminator",
        ),
    ),
    (
        "use_batchnorm",
        "use_batch_norm",
        ("unet_recon",),
    ),
)
