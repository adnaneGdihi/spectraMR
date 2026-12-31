#!/usr/bin/env python3
"""Latent Diffusion Models Package
==============================

This package contains implementations of latent diffusion models including
VAE, VQ-VAE, and latent diffusion models for super-resolution tasks.
"""

from spectramr.models.losses.latent_losses import (
    LatentDiffusionLoss,
    LatentRegularizationLoss,
    PerceptualLatentLoss,
    create_beta_kl_loss,
)
from spectramr.models.losses.vq_losses import VQLoss

from .latent_discriminator import (
    LatentDiscriminator,
    MultiScaleLatentDiscriminator,
    PatchLatentDiscriminator,
    create_latent_discriminator,
)
from .latent_unet import LatentUNet, create_latent_unet

__all__ = [
    "LatentDiffusionLoss",
    "LatentDiscriminator",
    "LatentRegularizationLoss",
    "LatentUNet",
    "MultiScaleLatentDiscriminator",
    "PatchLatentDiscriminator",
    "PerceptualLatentLoss",
    "VQLoss",
    "create_beta_kl_loss",
    "create_latent_discriminator",
    "create_latent_unet",
]
