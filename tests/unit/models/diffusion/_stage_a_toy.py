"""The Stage A toy posterior (PR-A0), copied from ``generative_reverse/toy/`` for the port check.

32 x 32, two coils, a coloured compactly supported Gaussian image prior, rung 6 (4 of 32
PE columns on dim -1), sigma 0.0283. ``evaluation_set`` replays ``stage_a_toy.simulate`` with
the same generator consumption, so the data, the posterior mean and the gate are the toy's.
The figures below are ``res_stage_a.json["stage_a_spec"]`` at full precision.
"""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

DT = torch.complex128
H = W = 32
C = 2
N = H * W
CN = C * N
LINES = [32, 24, 16, 12, 8, 6, 4, 2]
T0_RUNG = 6
SIGMA = 0.0283
SEED_EVAL, N_EVAL, N_MEMBERS = 202, 400, 4
GAP_EDGES = (1, 2, 4)
TAU = 1.0
KAPPA = {
    "mid1/gap0": 5.406476601901305,
    "mid1/gap1": 19.74664740541931,
    "mid2/gap0": 2.630671119569141,
    "mid2/gap1": 8.933379367821935,
    "mid2/gap2": 6.195515166073371,
    "high/gap0": 1.1310434089535666,
    "high/gap1": 2.030161971355617,
    "high/gap2": 2.1140699467060036,
}
SPREAD_RATIO = {"mid1": 1.0209861591902376, "mid2": 0.9435258761274419, "high": 1.055333491029514}
GATE_OPEN = {"centre": 1.0, "mid1": 1.0, "mid2": 1.0, "high": 0.555, "outer": 0.0}


def _grids() -> tuple[torch.Tensor, torch.Tensor]:
    kh = torch.arange(H, dtype=torch.float64) - H // 2
    kw = torch.arange(W, dtype=torch.float64) - W // 2
    return torch.meshgrid(kh, kw, indexing="ij")


def coil_maps() -> torch.Tensor:
    """``[C, H, W]`` smooth complex maps with unit RSS everywhere."""
    a, b = _grids()
    maps = []
    for cy, cx, ph in [(-4.0, -14.0, 0.0), (5.0, 14.0, 0.9)]:
        mag = torch.exp(-((a - cy) ** 2 + (b - cx) ** 2) / (2 * 16.0**2))
        maps.append(mag * torch.exp(1j * (ph + 0.04 * a + 0.03 * b)))
    s = torch.stack(maps).to(DT)
    return s / s.abs().pow(2).sum(0, keepdim=True).sqrt()


def _prior_factor() -> torch.Tensor:
    """``Lk [CN, N]``: k = F S (w * ifft2c(sqrt(p) * xi)), coil-major."""
    a, b = _grids()
    r = torch.sqrt(a**2 + b**2)
    p = (1.0 / (1.0 + (r / 2.0) ** 3.0)).to(DT)
    envelope = torch.exp(-(((a / 11.0) ** 2 + (b / 9.0) ** 2) ** 3)).to(DT)
    eye = torch.eye(N, dtype=DT).reshape(N, H, W)
    lx = (envelope * ifft2c(eye * p.sqrt()).to(DT)).reshape(N, N).T.contiguous()
    a_op = fft2c(coil_maps()[None] * eye[:, None]).to(DT).reshape(N, CN).T.contiguous()
    return a_op @ lx


def _noise() -> tuple[torch.Tensor, float]:
    sig = torch.tensor([[1.0, 0.4 + 0.2j], [0.4 - 0.2j, 1.3]], dtype=DT)
    ln = SIGMA * torch.kron(torch.linalg.cholesky(sig).contiguous().clone(), torch.eye(N, dtype=DT))
    return ln, float((SIGMA**2 * sig).diagonal().real.mean())


def _line_order(seed: int = 42) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    centre = [W // 2 - 1, W // 2]
    rest = [c for c in range(W) if c not in centre]
    dist = torch.tensor([abs(c - (W - 1) / 2) for c in rest])
    key = torch.rand(len(rest), generator=g) ** (1.0 / torch.exp(-dist / 6.0))
    return centre + [rest[i] for i in torch.argsort(key, descending=True).tolist()]


def _cn(shape: tuple[int, int], gen: torch.Generator) -> torch.Tensor:
    re = torch.randn(shape, generator=gen, dtype=torch.float64)
    im = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(re, im) / math.sqrt(2.0)


def _psd_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ev, u = torch.linalg.eigh(a)
    keep = ev > ev.max() * 1e-11
    return (u[:, keep] / ev[keep]) @ (u[:, keep].conj().T @ b)


def evaluation_set() -> dict[str, torch.Tensor | float | list[int]]:
    """The toy's evaluation draws as ``[ns, C, H, W]`` tensors, with mask and noise power."""
    lk = _prior_factor()
    ln, sigma_s2 = _noise()
    cols = torch.zeros(H, W, dtype=torch.bool)
    measured_cols = _line_order()[: LINES[T0_RUNG]]
    cols[:, measured_cols] = True
    b = cols.flatten().repeat(C)
    bidx = torch.nonzero(b).flatten()
    kcol = lk @ lk[bidx].conj().T  # K[:, S]
    gram = kcol[bidx] + (ln @ ln.conj().T)[bidx][:, bidx]
    w_exact = _psd_solve(gram, kcol.conj().T).conj().T
    g = torch.Generator().manual_seed(SEED_EVAL)
    k = lk @ _cn((lk.shape[1], N_EVAL), g)
    y1, ya, yb = (k + ln @ _cn((CN, N_EVAL), g) for _ in range(3))
    mu = w_exact @ y1[bidx]

    def planes(v: torch.Tensor) -> torch.Tensor:
        return v.T.reshape(N_EVAL, C, H, W).contiguous()

    return {
        "y1": planes(y1),
        "ya": planes(ya),
        "yb": planes(yb),
        "mu": planes(mu),
        "mask": cols[None, None].expand(N_EVAL, 1, H, W).to(torch.float64),
        "smaps": coil_maps()[None].expand(N_EVAL, C, H, W),
        "sigma_s2": sigma_s2,
        "measured_cols": sorted(measured_cols),
    }
