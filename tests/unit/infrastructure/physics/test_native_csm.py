"""Power-iteration, calibrated and file coil maps (spectramr_io) against plain-torch references."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.coil_sensitivity import (
    estimate_csm_power_iter,
    estimate_smaps_calibrated,
    load_csm_from_file,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

_C, _N = 4, 64


def _confine_to_acs(k: torch.Tensor, acs: int) -> torch.Tensor:
    """Zero every bin outside the central ``acs`` square, keeping the grid."""
    lo = _N // 2 - acs // 2
    out = torch.zeros_like(k)
    out[:, :, lo : lo + acs, lo : lo + acs] = k[:, :, lo : lo + acs, lo : lo + acs]
    return out


def _kspace(dtype: torch.dtype = torch.complex64, device: str = "cpu") -> torch.Tensor:
    gen = torch.Generator().manual_seed(3)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _N), torch.linspace(-1, 1, _N), indexing="ij")
    centres = [(-0.7, 0.0), (0.7, 0.0), (0.0, -0.7), (0.0, 0.7)]
    sens = torch.stack(
        [
            torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) * torch.exp(1j * (k * xx))
            for k, (a, b) in enumerate(centres)
        ]
    )
    obj = ((xx**2 + yy**2) < 0.6) * (1 + 0.3 * torch.randn(_N, _N, generator=gen))
    return fft2c((sens * obj)[None]).to(dtype).to(device)


def _reference_power_iter(k: torch.Tensor, kernel: int, num_iter: int) -> torch.Tensor:
    """The owner's algorithm in complex128: seeded start, box-smoothed inner product, normalise."""
    start = torch.randn(1, 1, _N, _N, _C, dtype=k.dtype, generator=torch.Generator().manual_seed(0))
    img = ifft2c(k).permute(0, 2, 3, 1).unsqueeze(1).to(torch.complex128)
    v = start.to(torch.complex128)
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    box = torch.ones(1, 1, kernel, kernel, dtype=torch.float64) / kernel**2
    for _ in range(num_iter):
        inner = (img.conj() * v).sum(-1)
        h, w = inner.shape[-2:]
        smooth = torch.complex(
            F.conv2d(inner.real, box, padding=kernel // 2)[..., :h, :w],
            F.conv2d(inner.imag, box, padding=kernel // 2)[..., :h, :w],
        ).unsqueeze(-1)
        v = img * smooth
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    return v.squeeze(1).permute(0, 3, 1, 2)


def test_power_iteration_matches_the_complex128_reference_where_there_is_signal() -> None:
    k = _kspace()
    got = estimate_csm_power_iter(k, _C, kernel_size=7, num_iter=10).to(torch.complex128)
    ref = _reference_power_iter(k, 7, 10)
    signal = ifft2c(k).abs().pow(2).sum(1).sqrt() > 0.2 * ifft2c(k).abs().pow(2).sum(1).sqrt().max()
    assert (got - ref).abs().amax(1)[signal].max() < 1e-4


def test_calibrated_power_iteration_confines_then_normalises() -> None:
    k = _kspace()
    got = estimate_smaps_calibrated(k, log_scaled=False, kernel_size=6, acs_size=24).to(
        torch.complex128
    )
    ref = _reference_power_iter(_confine_to_acs(k, 24), 6, 10)
    ref = ref / torch.sqrt(ref.abs().pow(2).sum(1, keepdim=True) + 1e-8)
    signal = ifft2c(k).abs().pow(2).sum(1).sqrt() > 0.2 * ifft2c(k).abs().pow(2).sum(1).sqrt().max()
    assert (got - ref).abs().amax(1)[signal].max() < 1e-4
    assert torch.allclose(
        got.abs().pow(2).sum(1)[signal], torch.ones(1, dtype=torch.float64), atol=1e-5
    )


def test_a_tensor_that_requires_grad_raises_and_the_calibrated_owner_detaches() -> None:
    k = _kspace().requires_grad_()
    with pytest.raises(ValueError, match="differentiable"):
        estimate_csm_power_iter(k, _C)
    assert not estimate_smaps_calibrated(k, log_scaled=False).requires_grad


def test_a_coil_count_that_disagrees_with_the_data_raises() -> None:
    with pytest.raises(ValueError, match="coils"):
        estimate_csm_power_iter(_kspace(), _C + 1)


def test_the_complex128_power_iteration_runs_on_the_host() -> None:
    out = estimate_csm_power_iter(_kspace(torch.complex128), _C)
    assert out.dtype == torch.complex128


@pytest.mark.parametrize("suffix", [".pt", ".npy"])
def test_maps_load_back_from_a_file(tmp_path, suffix: str) -> None:
    maps = torch.randn(1, _C, 8, 8, dtype=torch.complex64)
    path = str(tmp_path / f"maps{suffix}")
    if suffix == ".pt":
        torch.save(maps, path)
    else:
        np.save(path, maps.numpy())
    got = load_csm_from_file(path, expected_shape=(1, _C, 8, 8))
    assert torch.equal(got, maps)


def test_real_maps_with_a_trailing_re_im_axis_become_complex(tmp_path) -> None:
    pair = torch.randn(1, _C, 8, 8, 2)
    path = str(tmp_path / "maps.npy")
    np.save(path, pair.numpy())
    assert torch.equal(load_csm_from_file(path), torch.view_as_complex(pair))


def test_an_unsupported_suffix_and_a_wrong_shape_raise(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_csm_from_file(str(tmp_path / "maps.txt"))
    path = str(tmp_path / "maps.npy")
    np.save(path, np.zeros((1, _C, 8, 8), dtype=np.complex64))
    with pytest.raises(ValueError, match="expected"):
        load_csm_from_file(path, expected_shape=(1, _C, 4, 4))


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["power_iter", "espirit", "rss"])
def test_the_cuda_calibrated_maps_match_the_cpu_maps(method: str) -> None:
    k = _kspace()
    cpu = estimate_smaps_calibrated(k, log_scaled=False, method=method, acs_size=24)
    gpu = estimate_smaps_calibrated(k.cuda(), log_scaled=False, method=method, acs_size=24)
    assert gpu.device.type == "cuda"
    signal = ifft2c(k).abs().pow(2).sum(1).sqrt() > 0.2 * ifft2c(k).abs().pow(2).sum(1).sqrt().max()
    # Compare modulo the per-pixel phase: the CUDA start vector is the CPU one, but reductions differ.
    ph = (cpu.conj() * gpu.cpu()).sum(1, keepdim=True)
    ph = ph / ph.abs().clamp_min(1e-12)
    assert (cpu * ph - gpu.cpu()).abs().amax(1)[signal].max() < 1e-3


@pytest.mark.parametrize("method", ["espirit", "power_iter"])
def test_the_calibrated_maps_dispatch_the_owners_coil_row(monkeypatch, method) -> None:
    from spectramr_io import dispatch

    seen: list[str] = []
    real = dispatch.op
    monkeypatch.setattr(dispatch, "op", lambda name, *t, **kw: seen.append(name) or real(name, *t, **kw))
    estimate_smaps_calibrated(_kspace(), log_scaled=False, method=method)
    assert seen == ["coils:espirit" if method == "espirit" else "coils:calibrated_maps"]


def test_espirit_subspace_type_is_the_extensions_own() -> None:
    import spectramr_io

    from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit

    generator = torch.Generator().manual_seed(0)
    kspace = torch.randn(1, 4, 48, 48, dtype=torch.complex64, generator=generator)
    for dtype in (torch.complex64, torch.complex128):  # extension path and torch path
        out = estimate_csm_espirit(kspace.to(dtype), 4, return_subspace=True)
        assert isinstance(out, spectramr_io.ESPIRiTSubspace)
        assert out.maps.shape == kspace.shape
        assert out.null_projector.shape == (1, 48, 48, 4, 4)
