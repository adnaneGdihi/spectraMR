"""The declared SNR (dB) is a power SNR on every complex-AWGN path (one convention)."""

from __future__ import annotations

import math

import pytest
import torch

_DECLARED_DB = 20.0


def _signal() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.complex(
        torch.randn(1, 1, 128, 128, generator=g), torch.randn(1, 1, 128, 128, generator=g)
    )


def _twin(x: torch.Tensor) -> torch.Tensor:
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    sim = DigitalTwinSimulator(
        im_size=(128, 128), enable_motion=False, enable_b0=False, enable_b1=False
    )
    torch.manual_seed(1)
    return sim(x, snr_target=_DECLARED_DB, degradation_only=True, seed=1)[0]


def _d1(x: torch.Tensor) -> torch.Tensor:
    from spectramr.infrastructure.physics.degradations.slice2d.noise import (
        degrade_complex_gaussian_noise,
    )

    return degrade_complex_gaussian_noise(
        x, 0.0, seed=1, snr_max_db=_DECLARED_DB, snr_min_db=_DECLARED_DB
    )


@pytest.mark.parametrize("path", [_twin, _d1], ids=["twin", "d1"])
def test_realised_power_snr_within_0p2db(path) -> None:
    x = _signal()
    noise = path(x.clone()) - x
    # Ortho FFT (Parseval): image-space power ratio equals the k-space one.
    realised = 10 * math.log10(float(x.abs().pow(2).mean() / noise.abs().pow(2).mean()))
    assert abs(realised - _DECLARED_DB) < 0.2, realised


def test_complex_noise_std_is_power_convention() -> None:
    from spectramr.infrastructure.physics.snr import SNR_CONVENTION, complex_noise_std

    assert SNR_CONVENTION == "power_db"
    # 20 dB power: total noise power rms^2 / 100, split over two components.
    assert complex_noise_std(2.0, 20.0) == pytest.approx(2.0 / 10.0 / math.sqrt(2.0))
    rms = torch.tensor([1.0, 4.0])
    torch.testing.assert_close(
        complex_noise_std(rms, torch.tensor([0.0, 20.0])),
        torch.tensor([1.0, 0.4]) / math.sqrt(2.0),
    )


_PMA_ARM = "experiments/inprogress/pma/experiment_pma_01_baseline.yaml"


def _twin_snr_range(arm: str | None) -> tuple[float, float]:
    from spectramr.config.schemas.physics import DigitalTwinConfig
    from spectramr.config.settings import TrainingSettings

    if arm is None:  # an arm on the schema defaults
        dt = DigitalTwinConfig()
    else:
        dt = TrainingSettings.from_yaml(arm).physics.digital_twin
    return dt.snr_min, dt.snr_max


@pytest.mark.parametrize(
    ("arm", "old_range"), [(_PMA_ARM, (15.0, 35.0)), (None, (10.0, 25.0))], ids=["pma", "defaults"]
)
@pytest.mark.parametrize("cf", [0.0, 0.37, 1.0])
def test_migrated_twin_realises_the_pre_power_db_noise(arm, old_range, cf) -> None:
    """New formula with the migrated values draws the noise the amplitude formula drew."""
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
    from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair

    sim = DigitalTwinSimulator(
        im_size=(32, 32),
        snr_range=_twin_snr_range(arm),
        enable_motion=False,
        enable_b0=False,
        enable_b1=False,
    )
    # float64 signal: the cf=0 noise is ~1e-5 of it and float32 would cancel it away.
    k = torch.complex(torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32)).to(torch.complex128)
    torch.manual_seed(5)
    noise = sim._add_receiver_noise(k, None, cf, (-3, -2, -1)) - k

    # The pre-power_db receiver noise, drawn from the same RNG stream.
    torch.manual_seed(5)
    lo, hi = old_range
    snr = 100.0 - cf * (100.0 - (lo + torch.rand(1) * (hi - lo)))
    rms = k.abs().pow(2).mean(dim=(-3, -2, -1), keepdim=True).sqrt()
    n_re, n_im = per_sample_normal_pair(*k.shape)
    old = torch.complex(n_re, n_im) * (rms / 10 ** (snr / 20.0))
    torch.testing.assert_close(noise, old, rtol=1e-6, atol=0.0)


def test_vf_severity_token_is_unchanged_on_the_defaults() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        ConcreteVirtualFiducialStrategy,
    )

    sim = SimpleNamespace(snr_range=_twin_snr_range(None))
    vec = ConcreteVirtualFiducialStrategy._severity_vector(sim, 1, torch.device("cpu"))
    assert float(vec[0, 3]) == pytest.approx(1.0 - 10.0 / 100.0, rel=1e-6)
