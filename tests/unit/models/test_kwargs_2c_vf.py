"""Kwargs rescope 2c: every physics (vf_*) generator constructor names its parameters and takes no ``**kwargs``."""

from __future__ import annotations

import pytest

from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry

MODEL_TYPES = (
    "afi_ratio_cnn",
    "bloch_aware_unet",
    "bloch_siegert_algebraic",
    "bssfp_b0_regressor",
    "bssfp_peak_finder",
    "cin_unet",
    "cross_attention_fusion",
    "dam_trigfit",
    "diff_nufft",
    "diff_trajectory_opt",
    "dip_unet",
    "dirichlet_espirit",
    "eddy_predictor_1d",
    "fourier_shift_op",
    "hard_dc_forcing",
    "kalman_pll",
    "kspace_phase_ramp",
    "learned_dictionary",
    "ls_ista",
    "modl_sr",
    "mrf_dict_matcher",
    "pdhg_recon",
    "phase_navigator_lock",
    "phase_tracking_lstm",
    "pinn_helmholtz",
    "pre_whitening_layer",
    "reciprocity_divisor",
    "resnet_unwrap",
    "richardson_lucy",
    "rigid_affine_kabsch",
    "sh_fitter",
    "siamese_epi_tracker",
    "stn_warp",
    "svd_projection",
    "variational_network",
    "vcc_varnet",
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_constructor_takes_no_var_kwargs(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert not schema.accepts_var_kwargs and schema.strict, schema.source
