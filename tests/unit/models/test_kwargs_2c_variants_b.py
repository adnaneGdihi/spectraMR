"""Kwargs rescope 2c: every reconstruction, diffusion, generative, neural-field, quantum and physics-variant generator constructor names its parameters and takes no ``**kwargs``."""

from __future__ import annotations

import pytest

from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry

MODEL_TYPES = (
    "bloch_guided",
    "causal_autoregressive",
    "consistency_regularized",
    "coupling_flow_diffusion",
    "differentiable_convex",
    "diffusion_recon",
    "diffusion_unet",
    "dvs",
    "ensemble_varnet_diffusion",
    "fourier_augmented",
    "generative_prior",
    "geometric_mri",
    "hierarchical_bayesian",
    "hybrid_gs_diffusion",
    "implicit_representation",
    "infusion",
    "invariance_equivariance",
    "invertible_network",
    "kidot",
    "lagrangian_splatter",
    "latent_diffusion_hierarchical",
    "meta_varnet_recon_variant",
    "mixture_density",
    "mixture_density_network",
    "monai_swin_unetr",
    "neural_process",
    "nihs",
    "pggs_pipeline",
    "physics_diffusion",
    "printmesh",
    "qmri_network",
    "quantum_inspired",
    "quantum_unet",
    "reversible_network",
    "riemannian_geometric",
    "robust_certified",
    "score_sde",
    "spiking_neural_network",
    "spin_glass_inspired",
    "spirit_diffusion",
    "ssad_mri",
    "tda_informed",
    "tensor_decomposition_net",
    "vision_mamba_local_global",
    "vrnn_reconstruction",
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_constructor_takes_no_var_kwargs(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert not schema.accepts_var_kwargs and schema.strict, schema.source
