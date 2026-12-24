"""The reader classes of the operators family name what they read: no `**kwargs`, the declared defaults."""

import inspect

import pytest

from spectramr.models.edge.q_fno import QFNO
from spectramr.models.generators.fno_generator import FNOGenerator
from spectramr.models.generators.kspace_gpt import KSpaceGPT
from spectramr.models.generators.siren_generator import SIRENGenerator
from spectramr.models.generators.siren_pinn import SirenSensNet
from spectramr.models.generators.unet_generator import UNetGenerator
from spectramr.models.generators.vqgan_generator import VQGANGenerator
from spectramr.models.mamba.bloch_mamba_v2 import BlochMambaV2
from spectramr.models.volumetric.gauss_mrf import GaussMRF

READERS = {
    BlochMambaV2: {"bidirectional": True, "dim": None, "d_state": None},
    FNOGenerator: {"modes": None},
    GaussMRF: {"num_layers": 4, "neighborhood_size": 5},
    KSpaceGPT: {},
    QFNO: {"modes1": None, "modes2": None},
    SIRENGenerator: {
        "hidden_features": 256,
        "hidden_layers": 3,
        "first_omega_0": 30.0,
        "hidden_omega_0": 1.0,
    },
    SirenSensNet: {"in_features": None, "out_features": None},
    UNetGenerator: {"use_complex_conv": False},
    VQGANGenerator: {},
}


@pytest.mark.parametrize(("cls", "defaults"), READERS.items())
def test_reader_names_its_parameters_and_keeps_its_defaults(cls, defaults):
    params = inspect.signature(cls.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    for name, default in defaults.items():
        assert params[name].default == default, name
