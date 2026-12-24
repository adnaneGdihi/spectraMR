"""On-device windows for diagnostics that are too wide to stamp every step.

A window accumulates on the device during training steps and is drained once per
logged step by the training loop (``BaseTrainingStrategy.drain_window_metrics``),
so each emitted value is the mean over the steps since the previous logged step.
Nothing here synchronises with the host: updates are ``index_add_``/``add_`` on
preallocated buffers and the drain returns 0-d device tensors that the loop moves
to the host in its single fused transfer. Windows are per rank and are not
all-reduced, like every other training-CSV value.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.metrics.diagnostic_columns import (
    KL_LATENT_SLOTS,
    kl_latent_columns,
    timestep_bin_count,
    timestep_columns,
)


def per_sample_squared_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error of each sample, in float32 (complex inputs use ``|.|^2``)."""
    if pred.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}"
        )
    dtype = torch.complex64 if pred.is_complex() or target.is_complex() else torch.float32
    diff = pred.detach().to(dtype) - target.detach().to(dtype)
    per_sample = diff[0].numel()
    # re^2 + im^2 on the real view: ~8x cheaper than abs() on CPU, which pays a hypot.
    real = torch.view_as_real(diff) if diff.is_complex() else diff
    return real.square_().flatten(1).sum(dim=1) / per_sample


def per_latent_gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q || N(0, 1)) of each latent channel (dim 1), averaged over every other dim."""
    mu32, lv32 = mu.detach().float(), logvar.detach().float()
    kl = 0.5 * (mu32.square() + lv32.exp() - lv32 - 1.0)
    return kl.transpose(0, 1).flatten(1).mean(dim=1)


class TimestepBinnedError:
    """Per-sample error binned by diffusion timestep (a cold-diffusion rung is a timestep)."""

    def __init__(self, num_timesteps: int, device: torch.device | str) -> None:
        self.num_timesteps = int(num_timesteps)
        self.num_bins = timestep_bin_count(self.num_timesteps)
        self.columns = timestep_columns(self.num_timesteps)
        self._sums = torch.zeros(self.num_bins, dtype=torch.float32, device=device)
        self._counts = torch.zeros(self.num_bins, dtype=torch.float32, device=device)
        self._bin_ids = torch.arange(self.num_bins, device=device)

    def update(self, per_sample: torch.Tensor, timesteps: torch.Tensor) -> None:
        """Add one batch; ``timesteps`` are integer, one per sample."""
        if timesteps.is_floating_point() or timesteps.is_complex():
            raise TypeError(f"timesteps must be integer, got {timesteps.dtype}")
        t = timesteps.reshape(-1).to(device=self._sums.device, dtype=torch.long)
        if t.numel() != per_sample.numel():
            raise ValueError(f"{t.numel()} timesteps for {per_sample.numel()} samples")
        bins = (t * self.num_bins).div_(self.num_timesteps, rounding_mode="floor")
        bins.clamp_(0, self.num_bins - 1)
        # A one-hot matmul rather than an atomic scatter keeps the sum order fixed run to run.
        onehot = (bins.unsqueeze(1) == self._bin_ids).float()
        self._sums.add_(per_sample.detach().reshape(-1).float() @ onehot)
        self._counts.add_(onehot.sum(dim=0))

    def drain(self) -> dict[str, torch.Tensor]:
        """Window mean per bin (NaN for a bin with no samples), then reset."""
        means = self._sums / self._counts
        self._sums.zero_()
        self._counts.zero_()
        return dict(zip(self.columns, means.unbind(0), strict=True))


class LatentKLWindow:
    """Per-latent KL, reported as ``KL_LATENT_SLOTS`` order statistics, largest first.

    A latent with at most ``KL_LATENT_SLOTS`` channels reports every channel (and NaN
    in the slots beyond it); a wider one reports evenly spaced ranks from largest to
    smallest, so the collapsed tail stays visible at a fixed CSV width.
    """

    columns = kl_latent_columns()

    def __init__(self, device: torch.device | str) -> None:
        self._device = torch.device(device)
        self._sum: torch.Tensor | None = None
        self._steps = 0

    def update(self, mu: torch.Tensor, logvar: torch.Tensor) -> None:
        per_latent = per_latent_gaussian_kl(mu, logvar)
        if self._sum is None or self._sum.shape != per_latent.shape:
            # A latent width change restarts the window rather than mixing channels.
            self._sum = torch.zeros_like(per_latent)
            self._steps = 0
        self._sum.add_(per_latent)
        self._steps += 1

    def drain(self) -> dict[str, torch.Tensor]:
        """Window mean per latent, sorted descending and subsampled to the slots; then reset."""
        if self._sum is None or self._steps == 0:
            # On the training device, so the loop's fused transfer stays one sync.
            nan = torch.full((KL_LATENT_SLOTS,), float("nan"), device=self._device)
            return dict(zip(self.columns, nan.unbind(0), strict=True))
        ranked = torch.sort(self._sum / self._steps, descending=True).values
        width = ranked.numel()
        if width > KL_LATENT_SLOTS:
            pick = torch.linspace(0, width - 1, KL_LATENT_SLOTS, device=ranked.device)
            ranked = ranked[pick.round().long()]
        elif width < KL_LATENT_SLOTS:
            pad = ranked.new_full((KL_LATENT_SLOTS - width,), float("nan"))
            ranked = torch.cat([ranked, pad])
        self._sum.zero_()
        self._steps = 0
        return dict(zip(self.columns, ranked.unbind(0), strict=True))


class CriticDiagnosticsWindow:
    """Window mean of each scalar critic diagnostic (``d_acc``, ``gp_norm``) over critic steps.

    ``columns`` are the ones the arm's adversarial family defines
    (``models/losses/critic_diagnostics.critic_diagnostic_columns``). Each column keeps its own
    count, since a step may carry one diagnostic and not the other; a column with no
    critic step in the window drains as NaN.
    """

    def __init__(self, columns: tuple[str, ...], device: torch.device | str) -> None:
        self.columns = tuple(columns)
        self._index = {name: i for i, name in enumerate(self.columns)}
        self._sums = torch.zeros(len(self.columns), dtype=torch.float32, device=device)
        self._counts = [0] * len(self.columns)

    def update(self, metrics: Mapping[str, Any]) -> None:
        """Add the 0-d diagnostics of one critic step; keys outside ``columns`` are ignored."""
        for name, value in metrics.items():
            i = self._index.get(name)
            if i is not None and torch.is_tensor(value):
                self._sums[i].add_(value.detach().float().to(self._sums.device))
                self._counts[i] += 1

    def drain(self) -> dict[str, torch.Tensor]:
        """Window mean per column (NaN where no step recorded it), then reset."""
        values = [
            self._sums[i] / n if n else self._sums.new_full((), float("nan"))
            for i, n in enumerate(self._counts)
        ]
        self._sums.zero_()
        self._counts = [0] * len(self.columns)
        return dict(zip(self.columns, values, strict=True))


__all__ = [
    "CriticDiagnosticsWindow",
    "LatentKLWindow",
    "TimestepBinnedError",
    "per_latent_gaussian_kl",
    "per_sample_squared_error",
]
