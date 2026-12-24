"""The reader classes of the disentangled family name what they read: no `**kwargs`, the declared defaults."""

import inspect

import pytest

from spectramr.models.generators.disentangled_mri import DisentangledMRI

READERS = {
    DisentangledMRI: {
        "latent_dim": None,
        "output_mode": None,
        "num_classes": None,
        "model_kwargs": None,
    },
}


@pytest.mark.parametrize(("cls", "defaults"), READERS.items())
def test_reader_names_its_parameters_and_keeps_its_defaults(cls, defaults):
    params = inspect.signature(cls.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    for name, default in defaults.items():
        assert params[name].default == default, name
