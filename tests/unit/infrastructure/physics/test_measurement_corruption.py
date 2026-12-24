"""The k-space measurement corruption: SNR on acquired samples, support, layouts."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.logging import LoggingConfigSchema
from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.core.acquired_lines import acquired_lines
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.measurement_corruption import (
    acquired_support,
    corrupt_image,
    corrupt_kspace,
    from_complex,
    resolve_input_layout,
    to_complex,
)
from spectramr.infrastructure.training.strategies.simulator_builder import build_simulator

CPU = torch.device("cpu")
NOMINAL = {
    "snr_min": 6.9897,
    "snr_max": 21.9897,
    "enable_spike_noise": True,
    "spike_probability": 1e-4,
    "enable_rf_zipper": True,
    "rf_zipper_intensity": 0.05,
}


def _twin(size, seed=5, **axes):
    dt = DigitalTwinConfig(**{"enabled": True, "marker_type": "none", **axes})
    config = SimpleNamespace(
        physics=SimpleNamespace(field_strength=3.0),
        data=SimpleNamespace(
            acquisition=SimpleNamespace(phase_encode_axis=None),
            sampling=SimpleNamespace(patch_size=[8, 8]),
        ),
        logging=LoggingConfigSchema(),
    )
    sim = build_simulator(dt, config, CPU, im_size=size)
    return lambda image: sim(image, degradation_only=True, seed=seed)[0]


def _kspace(size=192, coils=4, keep=0.3, line_dim=-1, seed=0):
    gen = torch.Generator().manual_seed(seed)
    image = torch.randn(2, coils, size, size, dtype=torch.complex64, generator=gen)
    k = fft2c(image)
    lines = torch.rand(size, generator=gen) < keep
    if line_dim == -1:
        k[..., ~lines] = 0
    else:
        k[..., ~lines, :] = 0
    return k


def _realised_snr_db(k, corrupted):
    support, _fraction = acquired_support(k)
    out = []
    for b in range(k.shape[0]):
        acquired = support[b].expand_as(k[b])
        signal = k[b][acquired].abs().pow(2).mean()
        noise = (corrupted[b] - k[b])[acquired].abs().pow(2).mean()
        out.append(10 * math.log10(float(signal / noise)))
    return out


def _unreferenced(k, twin):
    """Planted: the corruption restricted to the support without the 1/sqrt(f) gain."""
    support, _ = acquired_support(k)
    return torch.where(support, fft2c(twin(ifft2c(k))), k)


def test_declared_snr_is_realised_over_the_acquired_samples() -> None:
    k = _kspace()
    twin = _twin((192, 192), snr_min=15.0, snr_max=15.0)
    for realised in _realised_snr_db(k, corrupt_kspace(k, twin)):
        assert abs(realised - 15.0) < 0.1


def test_a_planted_unmasked_reference_is_off_by_the_acquired_fraction() -> None:
    k = _kspace()
    twin = _twin((192, 192), snr_min=15.0, snr_max=15.0)
    _support, fraction = acquired_support(k)
    for b, realised in enumerate(_realised_snr_db(k, _unreferenced(k, twin))):
        offset = 10 * math.log10(1.0 / float(fraction[b]))
        assert abs(realised - 15.0) > 1.0  # the check above turns red on it
        assert abs(realised - 15.0 - offset) < 0.1


@pytest.mark.parametrize("line_dim", [-1, -2])
def test_acquired_lines_do_not_move_on_either_line_axis(line_dim) -> None:
    k = _kspace(size=64, line_dim=line_dim)
    corrupted = corrupt_kspace(k, _twin((64, 64), **NOMINAL))
    assert torch.equal(acquired_lines(corrupted, line_dim), acquired_lines(k, line_dim))
    support, _ = acquired_support(k)
    assert bool((corrupted[~support.expand_as(k)] == 0).all())
    assert not torch.equal(corrupted, k)


def test_a_fully_sampled_measurement_is_corrupted_as_its_image_is() -> None:
    k = _kspace(size=64, keep=2.0)
    twin = _twin((64, 64), **NOMINAL)
    image_path = fft2c(corrupt_image(ifft2c(k), twin))
    torch.testing.assert_close(corrupt_kspace(k, twin), image_path, rtol=1e-4, atol=1e-4)


def test_the_corruption_is_scale_equivariant() -> None:
    k = _kspace(size=64)
    twin = _twin((64, 64), **NOMINAL)
    scaled = corrupt_kspace(7.5 * k, twin)
    torch.testing.assert_close(scaled, 7.5 * corrupt_kspace(k, twin), rtol=1e-4, atol=1e-4)


def test_an_all_zero_sample_stays_zero() -> None:
    k = _kspace(size=32)
    k[1] = 0
    corrupted = corrupt_kspace(k, _twin((32, 32), **NOMINAL))
    assert bool(torch.isfinite(corrupted.abs()).all()) and bool((corrupted[1] == 0).all())


def test_real_interleaved_round_trips_in_the_loader_channel_order() -> None:
    z = torch.randn(2, 3, 8, 6, dtype=torch.complex64)
    interleaved = torch.empty(2, 6, 8, 6)
    interleaved[:, 0::2], interleaved[:, 1::2] = z.real, z.imag  # torchio_subject_builder order
    assert torch.equal(to_complex(interleaved, "real_interleaved"), z)
    assert torch.equal(from_complex(z, "real_interleaved"), interleaved)


@pytest.mark.parametrize(
    ("x", "channels", "layout"),
    [
        (torch.zeros(1, 2, 4, 4, dtype=torch.complex64), None, "complex"),
        (torch.zeros(1, 3, 4, 4), None, "magnitude"),
        (torch.zeros(1, 4, 4, 4), "real_interleaved", "real_interleaved"),
    ],
)
def test_the_layout_is_read_off_the_tensor_and_the_declared_channels(x, channels, layout) -> None:
    assert resolve_input_layout(x, channels) == layout


def test_even_real_channels_need_the_declaration_and_odd_ones_contradict_it() -> None:
    with pytest.raises(ConfigurationError, match="real/imaginary interleaved"):
        resolve_input_layout(torch.zeros(1, 4, 4, 4), "complex")
    with pytest.raises(ConfigurationError, match="declares real_interleaved"):
        resolve_input_layout(torch.zeros(1, 3, 4, 4), "real_interleaved")
