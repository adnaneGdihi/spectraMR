"""The reader classes of the volumetric family name what they read: no `**kwargs`, the declared defaults."""

import inspect

import pytest

from spectramr.models.gaussian_splatting.medgs import MedGS
from spectramr.models.generators.base_3d_generator import Base3DGenerator
from spectramr.models.generators.unet3d_generator import UNet3DGenerator

READERS = {
    Base3DGenerator: {"output_dims": None},
    MedGS: {},
    UNet3DGenerator: {
        "depth": 16,
        "height": 16,
        "width": 16,
        "latent_shape": None,
        "output_dims": None,
        "device": None,
    },
}


@pytest.mark.parametrize(("cls", "defaults"), READERS.items())
def test_reader_names_its_parameters_and_keeps_its_defaults(cls, defaults):
    params = inspect.signature(cls.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    for name, default in defaults.items():
        assert params[name].default == default, name
