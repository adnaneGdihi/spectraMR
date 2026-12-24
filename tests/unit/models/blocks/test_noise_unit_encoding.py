"""``network_kspace_units``: k-space in noise units, with an optional phase-preserving modulus map."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from spectramr.infrastructure.physics.coil_basis import NOISE_SIGMA_SOURCES, supplies_noise_sigma
from spectramr.models.blocks.noise_unit_encoding import (
    NETWORK_KSPACE_UNITS,
    SIGMA_SOURCES,
    decode_units,
    encode_units,
)

ENCODING = sorted(set(NETWORK_KSPACE_UNITS) - {"none"})


def _complex(shape: tuple[int, ...], seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    re, im = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    return (scale * torch.complex(re, im) / 2**0.5).to(torch.complex64)


def _token_norm_ratio(z: torch.Tensor, patch: int = 8) -> float:
    """Norm of the tokens holding DC over the median token norm, on a ``[1, N, N]`` plane."""
    n = z.shape[-1]
    tokens = z[0].abs().pow(2).reshape(n // patch, patch, n // patch, patch).sum((1, 3)).sqrt()
    c = n // (2 * patch)  # DC at n/2 sits on the corner shared by these four tokens
    return float(tokens[c - 1 : c + 1, c - 1 : c + 1].max() / tokens.median())


def _power_law_kspace(n: int = 256, amplitude: float = 1e4) -> torch.Tensor:
    """``A / (|k|^2 + 1)`` with random phase, plus unit complex white noise."""
    g = torch.Generator().manual_seed(0)
    ky, kx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
    phase = torch.exp(2j * torch.pi * torch.rand(n, n, generator=g))
    signal = amplitude / ((kx**2 + ky**2).float() + 1.0) * phase
    return (signal + _complex((n, n), seed=1))[None].to(torch.complex64)


@pytest.mark.parametrize("units", ENCODING)
def test_decode_inverts_encode_in_complex64(units: str) -> None:
    k = _complex((3, 4, 16, 16), seed=0, scale=50.0)
    sigma = torch.tensor([0.5, 2.0, 7.0])
    back = decode_units(encode_units(k, sigma, units), sigma, units)
    assert back.dtype == torch.complex64
    torch.testing.assert_close(back, k, rtol=1e-6, atol=1e-6 * float(k.abs().max()))


@pytest.mark.parametrize("units", ENCODING)
def test_the_phase_is_preserved(units: str) -> None:
    k = _complex((2, 1, 8, 8), seed=3, scale=20.0)
    z = encode_units(k, torch.tensor([1.5, 3.0]), units)
    torch.testing.assert_close(torch.angle(z), torch.angle(k), atol=1e-5, rtol=0)


def test_white_noise_at_sigma_encodes_to_unit_variance() -> None:
    sigma = torch.tensor([0.01, 3.0, 250.0])
    noise = _complex((3, 1, 256, 256), seed=2) * sigma.reshape(-1, 1, 1, 1)
    z = encode_units(noise, sigma, "noise")
    variance = z.abs().pow(2).mean(dim=(1, 2, 3))
    torch.testing.assert_close(variance, torch.ones(3), atol=0.02, rtol=0)


def test_log1p_noise_units_flatten_a_power_law_spectrum() -> None:
    """PLANTED: the linear (``noise``) encoding leaves the DC tokens > 22x the median."""
    k = _power_law_kspace()
    sigma = torch.ones(1)
    assert 1.0 < _token_norm_ratio(encode_units(k, sigma, "noise_log1p")) < 10.0
    assert _token_norm_ratio(encode_units(k, sigma, "noise")) > 22.0


@pytest.mark.parametrize("units", ENCODING)
def test_a_missing_sigma_raises(units: str) -> None:
    k = _complex((1, 1, 4, 4), seed=0)
    with pytest.raises(ValueError, match="measurement_noise_sigma"):
        encode_units(k, None, units)
    with pytest.raises(ValueError, match="measurement_noise_sigma"):
        decode_units(k, None, units)


def test_a_misaligned_sigma_raises() -> None:
    with pytest.raises(ValueError, match="3 entries for a batch of 2"):
        encode_units(_complex((2, 1, 4, 4), seed=0), torch.ones(3), "noise")


def test_none_is_the_identity_and_never_reads_sigma() -> None:
    k = _complex((2, 1, 4, 4), seed=0)
    assert encode_units(k, None, "none") is k
    assert decode_units(k, None, "none") is k


def test_an_unknown_value_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        encode_units(_complex((1, 1, 4, 4), seed=0), torch.ones(1), "noise_log")


def test_the_sigma_sources_are_the_ones_coil_basis_supplies() -> None:
    assert {s for s in NOISE_SIGMA_SOURCES if supplies_noise_sigma(s)} == SIGMA_SOURCES


def test_the_registry_is_reachable_from_a_cold_import_of_the_generator() -> None:
    """Registered is not reachable: this process imported the block itself."""
    code = (
        "import spectramr.models.generators.kspace_cold_diffusion_generator; "
        "from spectramr.models.blocks.noise_unit_encoding import NETWORK_KSPACE_UNITS as u; "
        "print(sorted(u))"
    )
    env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.strip() == str(["noise", "noise_asinh", "noise_log1p", "none"])
