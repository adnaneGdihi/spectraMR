"""A generator without a device asks the accelerated-run contract, never its own cpu ladder."""

import pytest
import torch

from spectramr.core.compute_device import AcceleratorRequiredError, resolve_torch_device
from spectramr.core.device_backend import backend_for
from spectramr.models.generators.conditional_diffusion_generator import (
    ConditionalDiffusionGenerator,
)


def _resolve(requested):
    return ConditionalDiffusionGenerator._resolve_device(object(), requested)


def test_no_device_follows_the_contract() -> None:
    decided = torch.device(
        resolve_torch_device(None, pipeline="conditional_diffusion_generator").device
    )
    # An index-less accelerator is filled with the current device by the backend.
    assert _resolve(None) == backend_for(decided).device(decided.index)


def test_an_explicit_cpu_is_honoured() -> None:
    assert _resolve("cpu") == torch.device("cpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a host without CUDA")
def test_cuda_on_a_host_without_it_refuses_instead_of_building_a_dead_device() -> None:
    with pytest.raises(AcceleratorRequiredError):
        _resolve("cuda")
