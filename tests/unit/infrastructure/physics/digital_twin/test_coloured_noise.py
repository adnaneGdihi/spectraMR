"""SPEC-LIFECYCLE-001 D5: the twin's coil-coloured receiver noise (knob noise_covariance)."""

from __future__ import annotations

import subprocess
import sys
from typing import get_args

import pytest
import torch

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.digital_twin.coloured_noise import (
    NOISE_COVARIANCES,
    build_coloured_noise,
)
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair

DIMS = (-3, -2, -1)
SNR_DB = 10.0  # unit signal power -> 0.1 total noise power per coil


def _noise(mode: str, coils: int = 4, dims: tuple[int, ...] = DIMS) -> torch.Tensor:
    twin = DigitalTwinSimulator(im_size=(64, 64), noise_covariance=mode)
    clean = torch.ones(2, coils, 64, 64, dtype=torch.complex64)
    torch.manual_seed(0)
    return twin._add_receiver_noise(clean, SNR_DB, 1.0, dims) - clean


def _covariance(noise: torch.Tensor) -> torch.Tensor:
    flat = noise.permute(1, 0, 2, 3).reshape(noise.shape[1], -1).to(torch.complex128)
    return flat @ flat.mH / flat.shape[1]


def test_the_default_is_white_and_draws_exactly_what_it_drew_before() -> None:
    twin = DigitalTwinSimulator(im_size=(64, 64))
    assert twin.noise_covariance == "white" and twin._coloured_noise is None
    clean = torch.ones(2, 4, 64, 64, dtype=torch.complex64)
    torch.manual_seed(3)
    got = twin._add_receiver_noise(clean, SNR_DB, 1.0, DIMS)
    torch.manual_seed(3)
    n_re, n_im = per_sample_normal_pair(*clean.shape)
    std = 1.0 / (10 ** (SNR_DB / 20.0)) / 2**0.5
    assert torch.equal(got, clean + torch.complex(n_re, n_im) * std)


def test_committed_m4raw_noise_carries_the_measured_coupling_at_the_declared_power() -> None:
    cov = _covariance(_noise("committed_m4raw"))
    sigma = single_repetition_covariance(dtype=torch.complex128)
    expected = sigma * (0.1 / sigma.diagonal().real.mean())
    assert (cov - expected).abs().max() < 0.05 * expected.abs().max()
    assert cov.diagonal().real.mean() == pytest.approx(0.1, rel=0.05)


def test_white_noise_has_no_coil_coupling_at_the_same_power() -> None:
    cov = _covariance(_noise("white"))
    off = cov - torch.diag(cov.diagonal())
    assert off.abs().max() < 0.05 * 0.1
    assert cov.diagonal().real.mean() == pytest.approx(0.1, rel=0.05)


def test_an_unknown_value_raises_at_the_schema_and_at_the_twin() -> None:
    with pytest.raises(ValueError):
        DigitalTwinConfig(noise_covariance="pink")
    with pytest.raises(ValueError, match="unknown 'pink'"):
        DigitalTwinSimulator(im_size=(8, 8), noise_covariance="pink")


def test_the_schema_and_the_owner_name_the_same_options() -> None:
    field = DigitalTwinConfig.model_fields["noise_covariance"]
    assert get_args(field.annotation) == NOISE_COVARIANCES
    assert build_coloured_noise("white") is None


def test_the_knob_reaches_the_twin_from_config_and_the_provenance() -> None:
    dt = DigitalTwinConfig(noise_covariance="committed_m4raw")
    twin = DigitalTwinSimulator.from_config(dt, (16, 16))
    assert twin.noise_covariance == "committed_m4raw"
    assert twin.realised_levels()["noise_covariance"] == "committed_m4raw"


def test_the_wrong_coil_count_and_a_coil_less_volume_are_refused() -> None:
    with pytest.raises(ValueError, match="4-coil"):
        _noise("committed_m4raw", coils=2)
    with pytest.raises(ValueError, match="coil axis"):
        _noise("committed_m4raw", dims=(-4, -3, -2, -1))


def test_the_option_is_reachable_from_a_cold_import() -> None:
    code = (
        "from spectramr.config.schemas.physics import DigitalTwinConfig as C;"
        "print(C(noise_covariance='committed_m4raw').noise_covariance)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "committed_m4raw"


def test_a_samples_coloured_draw_does_not_depend_on_the_batch_size() -> None:
    noise = build_coloured_noise("committed_m4raw")
    torch.manual_seed(5)
    one = noise.unit(torch.zeros(1, 4, 8, 8, dtype=torch.complex64), DIMS)
    torch.manual_seed(5)
    three = noise.unit(torch.zeros(3, 4, 8, 8, dtype=torch.complex64), DIMS)
    assert torch.equal(one[0], three[0])


def test_the_coloured_draw_has_the_white_draws_mean_per_coil_power() -> None:
    noise = build_coloured_noise("committed_m4raw")
    torch.manual_seed(1)
    drawn = noise.unit(torch.zeros(2, 4, 64, 64, dtype=torch.complex64), DIMS)
    assert drawn.abs().pow(2).mean() == pytest.approx(1.0, rel=0.05)
