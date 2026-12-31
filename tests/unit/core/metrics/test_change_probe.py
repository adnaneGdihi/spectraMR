"""The injected change: its readout is calibrated and its information is the noise bound."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.change_probe import ChangeProbeSpec, build_probe
from spectramr.infrastructure.physics.pair_difference import outer_covariance
from tests.unit.core.metrics.change_phantom import COILS, SIGMA, repetitions

SPEC = ChangeProbeSpec()


@pytest.mark.parametrize("step", [1, 4])
def test_the_raw_readout_of_one_blob_is_the_change(step: int) -> None:
    """On full and undersampled lines the matched filter returns the change it was built for."""
    y = repetitions(2, sigma=0.0)[0]
    probe = build_probe(y, SPEC)
    measured = torch.zeros(2, 1, *y.shape[-2:])
    measured[..., ::step] = 1
    full, seen, _ = probe.energies(measured, torch.eye(COILS).expand(2, -1, -1) + 0j)
    i, j = probe.active[0].nonzero()[0].tolist()
    window = probe.rows[i][:, None] * probe.cols[j][None]
    from spectramr.infrastructure.physics.fft_ops import fft2c

    s = fft2c(window * probe.reference) * measured
    assert probe.read(s, seen)[0, i, j] == pytest.approx(1.0, rel=1e-3)
    assert (seen < full * 1.0001).all()


def test_neighbouring_blobs_barely_overlap() -> None:
    y = repetitions(2, sigma=0.0)[0]
    probe = build_probe(y, SPEC)
    ones = torch.ones_like(probe.bins)
    full, _, _ = probe.energies(ones, torch.eye(COILS).expand(2, -1, -1) + 0j)
    gain = probe.read(probe.inject(y, ones) - y, full) / SPEC.relative_change
    assert gain[probe.active > 0].sub(1).abs().max() < 0.01
    assert probe.image_energy()[probe.active > 0] == pytest.approx(full[probe.active > 0], rel=1e-3)


def test_information_predicts_the_spread_of_the_raw_difference() -> None:
    a, b, c = repetitions(24)
    probe = build_probe(c, SPEC)
    ones = torch.ones_like(probe.bins)
    covariance = outer_covariance(a, b, ones)
    _, seen, info = probe.energies(ones, covariance)
    z = (probe.read(b - a, seen) * info.sqrt())[probe.active > 0]
    assert z.numel() > 150
    assert float(z.std()) == pytest.approx(1.0, abs=0.15)
    diagonal = torch.diagonal(covariance, dim1=-2, dim2=-1).real
    assert diagonal.mean().item() == pytest.approx(SIGMA**2, rel=0.05)


def test_an_empty_slice_has_no_blob() -> None:
    probe = build_probe(torch.zeros(1, COILS, 96, 96, dtype=torch.complex64), SPEC)
    assert probe.active.sum() == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"relative_change": 0.0},
        {"blob_sigma_px": 0.0},
        {"spacing_px": 8},
        {"foreground": 1.0},
    ],
)
def test_a_bad_spec_raises(bad: dict) -> None:
    with pytest.raises(ValueError):
        ChangeProbeSpec(**bad)


def test_interleaved_input_raises() -> None:
    with pytest.raises(ValueError, match="complex"):
        build_probe(torch.zeros(1, 8, 96, 96), SPEC)
