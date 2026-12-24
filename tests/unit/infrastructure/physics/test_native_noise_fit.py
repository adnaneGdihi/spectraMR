"""``fit_scan_covariance`` (spectramr_io) against a plain-torch normal-equation reference."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.scan_coil_calibration import fit_scan_covariance

_C, _N = 4, 64


def _scan(device: str = "cpu", cols: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(5)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _N), torch.linspace(-1, 1, _N), indexing="ij")
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
    sens = sens * torch.exp(1j * torch.stack([k * xx for k in range(_C)]))
    sens = sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt()
    mix = torch.randn(_C, _C, generator=gen) + 1j * torch.randn(_C, _C, generator=gen)
    chol = torch.linalg.cholesky(mix @ mix.conj().T / _C + torch.eye(_C))
    noise = torch.complex(*torch.randn(2, 2, _C, _N, _N, generator=gen)) * 0.5**0.5
    k = fft2c(sens * (((xx**2 + yy**2) < 0.5) * 20.0) + torch.einsum("ij,sjhw->sihw", chol, noise))
    support = torch.zeros(_N, dtype=torch.bool)
    support[(_N - cols) // 2 : (_N + cols) // 2] = True
    return (k * support).to(torch.complex64).to(device), support


def _reference(k: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """sum_q P_q (x) conj(P_q) vec(S) = sum_q vec(P_q y_q y_q^H P_q), then / sampled fraction."""
    sub = estimate_csm_espirit(k, num_coils=_C, return_subspace=True)
    p = sub.null_projector.reshape(-1, _C, _C).to(torch.complex128)
    y = ifft2c(k).permute(0, 2, 3, 1).reshape(-1, _C, 1).to(torch.complex128)
    normal = torch.einsum("nij,nkl->ikjl", p, p.conj()).reshape(_C**2, _C**2)
    py = (p @ y).squeeze(-1)
    rhs = (py.unsqueeze(2) @ py.conj().unsqueeze(1)).sum(0).reshape(-1)
    sigma = torch.linalg.solve(normal, rhs).reshape(_C, _C)
    return (sigma + sigma.conj().T) / 2 / support.float().mean().item()


def test_it_matches_the_reference_estimator_to_float32_precision() -> None:
    k, support = _scan()
    got = fit_scan_covariance(k, support).to(torch.complex128)
    ref = _reference(k, support)
    assert (got - ref).abs().max() / ref.abs().max() < 1e-5


def test_the_covariance_is_hermitian_and_on_the_input_dtype() -> None:
    k, support = _scan()
    got = fit_scan_covariance(k, support)
    assert got.dtype == k.dtype
    torch.testing.assert_close(got, got.conj().T)


@pytest.mark.gpu
def test_the_cuda_fit_matches_the_cpu_fit() -> None:
    k, support = _scan()
    cpu = fit_scan_covariance(k, support)
    gpu = fit_scan_covariance(k.cuda(), support)
    assert gpu.device.type == "cuda"
    assert (gpu.cpu() - cpu).abs().max() / cpu.abs().max() < 1e-4
