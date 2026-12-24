"""Kwargs rescope 2c: every operator, neural-field and corruption-model constructor names its parameters and takes no ``**kwargs``."""

from __future__ import annotations

import pytest

from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry

MODEL_TYPES = (
    "aftnet",
    "b0_estimator",
    "b0_mapping",
    "bch_operator_conditioner",
    "coil_sensitivity",
    "coil_sensitivity_network",
    "cpt_4dmr",
    "deeponet",
    "diffeomorphic_synthesis_net",
    "dynamic_mr_nerf",
    "g_mno_operator",
    "geo_fno",
    "gnn_coil_fusion",
    "grafmri",
    "graph_cuts_neural",
    "hamiltonian_trajectory_generator",
    "hardware_warp_operator",
    "hdsf_hld_mamba",
    "hdsf_mamba_unet",
    "hf_corruption_operator",
    "hyper_mamba_bridge",
    "inr_cristal",
    "nav_encoder_1d",
    "nc_pdnet",
    "neural_advection",
    "pin_nerf",
    "pinn_nerf",
    "qmap_generator",
    "spiral_trajectory_estimator",
    "structure_tensor_transformer",
    "tall_sr",
    "ulf_corruption_operator",
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_constructor_takes_no_var_kwargs(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert not schema.accepts_var_kwargs and schema.strict, schema.source
