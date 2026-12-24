"""The exact Gaussian toy of the k-space generative-reverse report (REPORT section 8.2).

Copied draw for draw from ``experiments/.../generative_reverse/toy/toy_posterior.py`` (seed 0,
complex128, same operation order), so the posterior mean, the exact sample and the texture are
the report's own and its table is reproduced. 1-D k-space, n = 128; tensors are returned in the
judge's ``[B, C=1, H=1, W=n]`` layout with the toy's rings as an explicit membership.
"""

# The matrix names mirror the toy script line for line, so a reader can diff the two.
# ruff: noqa: N806

from __future__ import annotations

import functools

import torch

TOY_RINGS: tuple[str, ...] = ("low", "mid", "high", "outer")


@functools.cache
def toy_posterior(n_samples: int = 20000) -> dict[str, torch.Tensor]:
    """Truth, three repetitions, posterior mean, exact sample, texture, mask and rings."""
    torch.manual_seed(0)
    n, dt = 128, torch.complex128
    eye = torch.eye(n, dtype=dt)
    F = torch.fft.fftshift(
        torch.fft.fft(torch.fft.ifftshift(eye, dim=0), dim=0, norm="ortho"), dim=0
    )
    k = torch.arange(n) - n // 2
    amp = (1.0 + k.abs().double()) ** -1.25 * 30.0
    m = torch.zeros(n, dtype=torch.float64)
    m[n // 4 : 3 * n // 4] = 1
    A = torch.diag(m.to(dt)) @ F.conj().T @ torch.diag(amp.to(dt))
    Ck = F @ A @ A.conj().T @ F.conj().T
    Ck = (Ck + Ck.conj().T) / 2
    sig2 = 1.0
    meas = torch.zeros(n, dtype=torch.bool)
    meas[n // 2 - 6 : n // 2 + 6] = True
    meas[::4] = True
    P = eye[meas]
    G = (
        Ck
        @ P.conj().T
        @ torch.linalg.inv(P @ Ck @ P.conj().T + sig2 * torch.eye(int(meas.sum()), dtype=dt))
    )
    Sig = Ck - G @ P @ Ck
    Sig = (Sig + Sig.conj().T) / 2
    ev, U = torch.linalg.eigh(Sig)
    Lp = U @ torch.diag(ev.clamp_min(0).sqrt().to(dt))
    ev0, U0 = torch.linalg.eigh(Ck)
    L0 = U0 @ torch.diag(ev0.clamp_min(0).sqrt().to(dt))
    N = n_samples

    def cn(*s: int) -> torch.Tensor:
        return (
            torch.randn(*s, dtype=torch.float64) + 1j * torch.randn(*s, dtype=torch.float64)
        ) / 2**0.5

    x = cn(N, n) @ L0.T
    y1 = x + sig2**0.5 * cn(N, n)
    y2 = x + sig2**0.5 * cn(N, n)
    y3 = x + sig2**0.5 * cn(N, n)
    mu = (y1 @ P.T) @ G.T
    xs = mu + cn(N, n) @ Lp.T
    tgt = (y1 + y2 + y3) / 3
    unm = ~meas
    gap = ((tgt.abs() ** 2).mean(0) - (mu.abs() ** 2).mean(0)).clamp_min(0)
    tex = mu + cn(N, n) * gap.sqrt() * unm
    # Beyond the report's draws: more exact samples and textures, for multi-member scores.
    xs2 = mu + cn(N, n) @ Lp.T
    tex2 = mu + cn(N, n) * gap.sqrt() * unm
    rings = (
        k.abs() < 8,
        (k.abs() >= 8) & (k.abs() < 24),
        (k.abs() >= 24) & (k.abs() < 48),
        k.abs() >= 48,
    )

    def lay(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(N, 1, 1, n)

    return {
        "x": lay(x),
        "heldout_a": lay(y2),
        "heldout_b": lay(y3),
        "mu": lay(mu),
        "sample": lay(xs),
        "sample2": lay(xs2),
        "texture": lay(tex),
        "texture2": lay(tex2),
        "mask": meas.to(torch.float32).reshape(1, 1, 1, n).expand(N, 1, 1, n),
        "free": unm.reshape(1, 1, 1, n).expand(N, 1, 1, n),
        "membership": torch.stack(rings, dim=1).to(torch.float32),
        "noise_factor": torch.eye(1, dtype=dt) * sig2**0.5,
    }
