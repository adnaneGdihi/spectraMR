"""A key that aliases another is transformed once, through the cohort's production chains (D5).

M4Raw serves ``input``/``measured_kspace`` and ``target``/``kspace`` as separate images over one
shared tensor; the fastMRI subject builder makes ``input`` the very image ``kspace`` is. Through
the C0 and coil_agnostic chains either shape comes out equal to independent copies: the coil
subset and the whitening skip an image they have already visited, and the leading
``EnsureSpatialConsistency`` re-creates every image ahead of ``KSpaceNormalizationTransform``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest
import torch

from spectramr.config.settings import TrainingSettings
import spectramr.data.plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.infrastructure.physics.fft_ops import fft2c

pytestmark = pytest.mark.usefixtures("plane_draws")


ROOT = Path(__file__).resolve().parents[4] / "experiments" / "inprogress" / "kspace_filling"
ARMS = {
    "c0": ROOT / "relaunch_c0" / "experiment_11_c0.yaml",
    "coil_agnostic": ROOT / "coil_agnostic" / "experiment_11_c0_coil_agnostic.yaml",
}
PAIRS = (("measured_kspace", "input"), ("kspace", "target"))
KEYS = ("input", "measured_kspace", "target", "kspace")
COILS, N = 4, 256


def _config(arm: str) -> TransformChainConfig:
    return chain_config_from_settings(TrainingSettings.from_yaml(str(ARMS[arm])))


@cache
def _kspace(i: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(i)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6).float() * (1 + 0.3 * xx)
    coils = torch.stack([disc * torch.exp(1j * c * (xx + 0.1 * i)) for c in range(COILS)])
    noise = 0.01 * torch.randn(COILS, N, N, 2, generator=gen)
    k = fft2c(coils.to(torch.complex64)) + torch.complex(noise[..., 0], noise[..., 1])
    inter = torch.empty(2 * COILS, N, N, 1)
    inter[0::2, ..., 0], inter[1::2, ..., 0] = k.real, k.imag
    return inter


def _subject(shape: str) -> tio.Subject:
    """``independent`` copies, ``storage`` (M4Raw) or ``object`` (fastMRI builder) aliasing."""
    tensors = {"input": _kspace(0), "target": _kspace(1)}
    images: dict[str, tio.Image] = {}
    for alias, owner in PAIRS:
        images[owner] = tio.ScalarImage(tensor=tensors[owner].clone())
        if shape == "object":
            images[alias] = images[owner]
        elif shape == "storage":
            images[alias] = tio.ScalarImage(tensor=images[owner].data)
        else:
            images[alias] = tio.ScalarImage(tensor=tensors[owner].clone())
    return tio.Subject(**images, kspace_scale=torch.tensor(1.0), kspace_normalized=False)


def _run(chain: tio.Compose, shape: str) -> tio.Subject:
    torch.manual_seed(1)  # the train chain's coil dropout draws the same coils for every shape
    return chain(_subject(shape))


@pytest.mark.parametrize("shape", ["storage", "object"])
@pytest.mark.parametrize("which", ["train", "val"])
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_an_aliased_key_is_transformed_once(arm, which, shape) -> None:
    chain = build_transform_chain(_config(arm), which)
    reference, out = _run(chain, "independent"), _run(chain, shape)
    for key in KEYS:
        # Not bitwise: the normaliser's FFT may pick a different kernel on its first call.
        torch.testing.assert_close(out[key].data, reference[key].data, rtol=1e-6, atol=1e-7)
