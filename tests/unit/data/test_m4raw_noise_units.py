"""Tests for spectramr.data.m4raw_noise_units (exp 32 series-gain gate)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.h5_kspace_decode import kspace_to_complex64
from spectramr.data.m4raw_noise_units import (
    _central_slices,
    noise_power,
    noise_unit_rss,
    read_central_kspace,
    root_attrs,
)
from spectramr.data.readers import Selector, read
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.subpixel_registration import fourier_shift
from tests.utils import h5_fixture as h5fx


def _scan(sigma: float, n_avg: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    s, c, h, w = 10, 4, 32, 32
    signal = torch.zeros(s, c, h, w, dtype=torch.complex64)
    signal[..., 12:20, 12:20] = 5.0
    noise = (
        sum(
            torch.complex(
                torch.randn(s, c, h, w, generator=g), torch.randn(s, c, h, w, generator=g)
            )
            for _ in range(n_avg)
        )
        * (sigma / (2**0.5))
        / n_avg
    )
    return signal + noise


def test_noise_power_recovers_the_injected_variance() -> None:
    assert abs(noise_power(_scan(0.5)) / 0.25 - 1) < 0.15


def test_noise_units_are_invariant_to_averaging() -> None:
    """Noise units are SNR units: an averaged series is brighter in them, as it must be."""
    single, averaged = _scan(0.5, 1), _scan(0.5, 4, seed=1)
    a = noise_unit_rss(single[5], noise_power(single))
    b = noise_unit_rss(averaged[5], noise_power(averaged))
    assert b[12:20, 12:20].mean() > 1.5 * a[12:20, 12:20].mean()


def test_phase_ramp_preserves_noise_power() -> None:
    """A registered series is a phase-ramped copy; its noise estimate must not move."""
    k = _scan(0.5)
    ramp = torch.exp(1j * 2 * torch.pi * 3.3 * torch.arange(32) / 32).to(k.dtype)
    assert abs(noise_power(k * ramp) / noise_power(k) - 1) < 0.02


def _round_trip(k):
    """The zero-shift Fourier round trip a registered copy went through (un-zeroes skipped lines)."""
    shifts = torch.zeros(*k.shape[:2], 2)
    return fft2c(fourier_shift(ifft2c(k), shifts))


def test_registered_copy_keeps_its_noise_power_given_the_source_support() -> None:
    """Registration's FFT round trip un-zeroes skipped lines; the source support restores f."""
    from spectramr.data.m4raw.reads import _pe_support

    k = _scan(0.5)
    k[..., 24:] = 0  # 25 % of phase-encode columns never acquired
    registered = _round_trip(k)
    support = _pe_support(k[:8])
    ratio = noise_power(registered, support=support) / noise_power(k)
    assert abs(ratio - 1) < 0.05


@pytest.mark.parametrize("storage", ["complex", "real_imag"])
def test_facade_reads_equal_the_direct_h5py_reads(tmp_path, storage) -> None:
    """Root attributes, central slices and one slice, as the h5py reads they replaced returned them."""
    k = _scan(0.5).numpy()
    stored = k if storage == "complex" else np.stack([k.real, k.imag], -1).astype(np.float32)
    p = tmp_path / "scan.h5"
    with h5fx.File(p, "w") as f:
        f.create_dataset("kspace", data=stored, chunks=(1, *stored.shape[1:]))
        f.attrs["nex_average_count"] = 2
        f.attrs["registration_shift_px"] = np.array([0.0, 1.5, -2.0])
        f.attrs["nex_average_mode"] = "phase_aligned_mean"
    with h5fx.File(p, "r") as f:
        want_attrs = dict(f.attrs)
        ds = f["kspace"]
        want_central = kspace_to_complex64(ds[_central_slices(ds.shape[0], 4)])
        want_slice = kspace_to_complex64(ds[3])
    got_attrs = root_attrs(p)
    assert set(got_attrs) == set(want_attrs)
    for key, value in want_attrs.items():
        assert np.array_equal(got_attrs[key], value), key
    got_central = read_central_kspace(p, 4)
    assert got_central.dtype == want_central.dtype and torch.equal(got_central, want_central)
    got = kspace_to_complex64(read(p, Selector(index=(3,), key="kspace")).array.numpy())
    assert torch.equal(got, want_slice)
