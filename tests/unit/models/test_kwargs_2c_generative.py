"""Kwargs rescope 2c: every diffusion backbone, VAE and MAE generator constructor names its parameters and takes no ``**kwargs``."""

from __future__ import annotations

import pytest

from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry

MODEL_TYPES = (
    "autoencoder_kl_pretrain",
    "css_diff",
    "mae",
    "mae_mri",
    "normalizing_flow",
    "normalizing_flow_image",
    "paired_synthesis_generator",
    "physics_vae",
    "simmlm",
    "slat_vae_slab_to_volume",
    "sparse_vae_slab_to_volume",
    "structured_vae",
    "tissue_diffusion_generator",
    "tissue_parameter_diffusion",
    "trellis",
    "trellis_gaussian",
    "trellis_gaussian_vae",
    "trellis_mesh",
    "trellis_mesh_vae",
    "vae_3d",
    "vae_fourier_kan_vae",
    "vae_wavelet_kan_vae",
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_constructor_takes_no_var_kwargs(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert not schema.accepts_var_kwargs and schema.strict, schema.source
