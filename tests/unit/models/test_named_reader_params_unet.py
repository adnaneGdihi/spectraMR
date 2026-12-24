"""UNet names every UNetConfig field; the refusals of its keyword path are unchanged."""

import inspect
from dataclasses import fields

import pytest
import torch

from spectramr.models.reconstruction.unet import UNet, UNetConfig


def test_every_unetconfig_field_is_a_named_parameter_and_there_is_no_var_kwargs() -> None:
    params = inspect.signature(UNet.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    assert {f.name for f in fields(UNetConfig)} <= set(params)


def test_an_unknown_key_is_still_a_type_error() -> None:
    with pytest.raises(TypeError):
        UNet(in_channels=1, out_channels=1, not_a_field=1)


def test_residual_is_the_alias_of_use_residual_and_unhonoured_features_still_raise() -> None:
    with torch.device("meta"):
        model = UNet(
            in_channels=1, out_channels=1, features=(64, 128, 256, 512, 1024), residual=False
        )
        assert model.use_residual is False
        with pytest.raises(ValueError, match="must have >= 2 entries and double"):
            UNet(in_channels=1, out_channels=1, features=(7, 16, 32, 64, 128))
