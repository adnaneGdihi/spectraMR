"""The forward degradation: q_sample and the per-sample mask cascades."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.core.device_backend import backend_for
from spectramr.core.parallel_groups import dp_rank
from spectramr.core.seeding import seeded_randperm
from spectramr.infrastructure.physics.sampling.native_spec import masks, native_spec
from spectramr.models.diffusion.acquired_line_budget import lines_to_plane
from spectramr.models.diffusion.kspace_process.reverse_noise import (
    forward_noise_levels,
    hot_noise_increment,
)

if TYPE_CHECKING:
    from torch import Tensor


def q_sample(
    self,
    x_start: Tensor,
    t: Tensor,
    noise: Tensor | None = None,
    step: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Forward diffusion: degrade k-space via nested undersampling.

    ``step`` is the training iteration that keys the dynamic training masks
    (``enable_dynamic_mask``), so a resumed run redraws the same masks. Without it
    the draws are keyed on this process's own call count, which a resume restarts.

    Returns:
        x_t: Degraded k-space [B, C, H, W] or [B, C, H, W, D]
        masks: Undersampling masks [B, 1, H, W] or [B, 1, H, W, D]
    """
    device = x_start.device
    is_5d = x_start.dim() == 5
    if is_5d:
        # upstream permutes to [B, D, C, H, W]
        B_orig, D, C, H, W = x_start.shape  # noqa: N806
        x_start = x_start.contiguous().view(B_orig * D, C, H, W)
        t_expanded = t.repeat_interleave(D)
    else:
        B_orig = x_start.shape[0]  # noqa: N806
        t_expanded = t

    B, C, H, W = x_start.shape
    # One host read on the first batch of each mode; a dict lookup after.
    self.check_line_axis(x_start, "train" if self.training else "eval")
    acquired = self.acquired_support(x_start)

    # Generate nested masks from SSOT generator
    # generate_batch_masks returns [B, 1, H, W]
    if self.enable_dynamic_mask and self.training:
        # Per-sample pattern randomisation (training only): each sample gets
        # a fresh accelerator seed → a different pattern at the same R, so the
        # model learns to invert undersampling in general rather than one
        # fixed mask. Validation/eval falls through to the fixed-seed path
        # below, keeping metrics reproducible.
        base_masks = self._generate_batch_masks_dynamic(
            B, t_expanded, (H, W), device, acquired=acquired, step=step
        )
    else:
        base_masks = self.cascade_batch_masks(t_expanded, (H, W), device, acquired=acquired)

    # Expand mask to match channels for degradation [B, C, H, W]
    channel_masks = self.mask_generator.expand_mask_to_channels(base_masks, C)

    # Apply degradation: x_t = x_0 ⊙ M_t
    x_t = x_start * channel_masks
    if self.forward_noise_sigma > 0:
        # Soft/hot forward process: noise only on the unmeasured bins, so the measured
        # bins are bit-identical. Off (sigma 0) there is no draw and no branch taken.
        level = forward_noise_levels(
            self.forward_noise_sigma,
            self.forward_noise_schedule,
            t_expanded,
            self.num_timesteps,
        )
        eps = torch.randn_like(x_t) if noise is None else noise.reshape(x_t.shape)
        x_t = x_t + hot_noise_increment(x_t, channel_masks, level.to(x_t.device), eps)

    if is_5d:
        # Reshape back to 5D [B_orig, D, C, H, W]
        x_t = x_t.view(B_orig, D, C, H, W)
        base_masks = base_masks.view(B_orig, D, 1, H, W)

    return x_t, base_masks


def cascade_batch_masks(
    self,
    timesteps: Tensor,
    image_shape: tuple[int, int],
    device: torch.device,
    acquired: Tensor | None = None,
) -> Tensor:
    """The fixed-seed cascade at ``timesteps``, ``[B, 1, H, W]``, whatever the module's mode.

    The reverse loops read their masks here and never through :meth:`q_sample`, whose
    train-mode branch draws the dynamic training masks under ``enable_dynamic_mask`` and
    would make a reconstruction depend on the module's mode (#2471).

    ``acquired`` (from :meth:`acquired_support`: ``[B, N]`` lines, or ``[B, H * W]`` bins
    for a 2-D grid family) counts each rung's R over that sample's acquired support only
    (#2160); None keeps the full-support cascade. A full support reproduces it bit for bit.
    """
    full_support = self.mask_generator.generate_batch_masks(
        batch_size=int(timesteps.shape[0]),
        timesteps=timesteps,
        image_shape=image_shape,
        pattern=self.mask_type,
    ).to(device)
    if acquired is None:
        return full_support
    key = (int(image_shape[0]), int(image_shape[1]))
    ranking = self._line_ranking(key)
    if acquired.shape[-1] != ranking.num_lines:
        raise ValueError(
            f"acquired has {acquired.shape[-1]} entries per sample; this {self.mask_type!r} "
            f"budget counts {ranking.num_lines} (take it from acquired_support)."
        )
    acquired = acquired.to(device)
    self._check_core_fits(ranking, acquired, key)
    on_device = self._ranking_on(ranking, key, device)
    lines = masks.budget_lines(
        on_device.native, timesteps.to(device), acquired, strict=ranking.strict
    )
    budget = lines_to_plane(lines, key, self.line_dim)
    # A sample that acquired its whole plane keeps the cascade itself, so a fully
    # sampled batch is bit-identical to the pre-#2160 masks for any family.
    whole = acquired.all(dim=-1).view(-1, 1, 1, 1)
    return torch.where(whole, full_support, budget.to(full_support.dtype))


def _to_device(host: Tensor, device: torch.device) -> Tensor:
    """``host`` on ``device`` without stalling the stream: a pinned, non-blocking copy on CUDA."""
    if not backend_for(device).pins_host_memory:
        return host.to(device)
    return host.pin_memory().to(device, non_blocking=True)


def _dynamic_seeds(self, batch_size: int, step: int | None) -> Tensor:
    """Per-sample accelerator seeds keyed on (mask seed, step, rank, sample).

    Drawn from a CPU generator seeded by the key, never the global RNG, so a resumed
    run redraws the same masks. The data-parallel rank keeps
    replicas on distinct draws and gives ranks that share a sample the same masks.
    """
    if step is None:
        step = self._dynamic_calls
    self._dynamic_calls += 1
    key = ((int(self.seed) * 1_000_003 + int(step)) * 4_099 + dp_rank()) % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(key)
    return torch.randint(0, 2**31 - 1, (batch_size,), generator=generator)


def _generate_batch_masks_dynamic(
    self,
    batch_size: int,
    timesteps: Tensor,
    image_shape: tuple[int, int],
    device: torch.device,
    acquired: Tensor | None = None,
    step: int | None = None,
) -> Tensor:
    """Per-sample randomised undersampling masks for dynamic-mask training.

    Every sample is draw ``seeds[i]`` of the mask seed (:meth:`_dynamic_seeds`), so each gets
    a *different* pattern at its acceleration level while the FRACTION (set by ``R(t)``) is
    untouched, and the run reproduces its masks on resume. With ``acquired``
    (:meth:`acquired_support`) each draw keeps the fixed cascade's budget at its rung over
    that sample's acquired support, ranked by the same per-sample seed (#2160).
    Returns ``[batch_size, 1, H, W]`` to match ``KSpaceMaskGenerator.generate_batch_masks``.
    """
    accelerator = self.mask_generator._get_accelerator(self.mask_type)
    seeds = self._dynamic_seeds(batch_size, step)  # host int64: a host list would upload per call
    row = timesteps.detach().reshape(-1)[:batch_size].long()
    if accelerator.native:
        spec = native_spec(accelerator.accelerator)
        draws = masks.timestep_masks(
            spec.family, spec.params, spec.schedule, row.to(device), seed=int(self.seed),
            indices=_to_device(seeds, device), shape=image_shape, device=device, dtype=torch.bool,
        )  # fmt: skip
    else:
        draws = self._dynamic_draws_torch(accelerator, row, seeds.tolist(), image_shape).to(device)
    if acquired is not None:
        draws = self._budget_dynamic_draws(draws, acquired, row, image_shape, seeds)
    return draws


def _dynamic_draws_torch(
    self, accelerator: Any, row: Tensor, seeds: list[int], image_shape: tuple[int, int]
) -> Tensor:
    """One torch-family draw per sample (radial, spiral, Poisson, multi_mask): the seed is mutated."""
    inner: Any = accelerator.accelerator
    original_seed = getattr(inner, "seed", None)
    # The first-drop map is cached on the seed, so enforcement would rebuild per sample.
    original_enforce = getattr(accelerator, "enforce_nested", False)
    steps = row.cpu().tolist()
    drawn = []
    try:
        accelerator.enforce_nested = False
        for i in range(row.shape[0]):
            inner.seed = seeds[i]
            drawn.append(
                self.mask_generator.generate_acceleration_mask(
                    steps[i], image_shape, pattern=self.mask_type
                )
            )
    finally:
        inner.seed = original_seed
        accelerator.enforce_nested = original_enforce
    return torch.stack(drawn, dim=0)


def _budget_dynamic_draws(
    self,
    draws: Tensor,
    acquired: Tensor,
    timesteps: Tensor,
    image_shape: tuple[int, int],
    seeds: Tensor,
) -> Tensor:
    """Per-sample draws ``[B, 1, H, W]`` re-ranked over their acquired support (#2160).

    A sample that acquired its whole plane keeps its draw unchanged.
    """
    key = (int(image_shape[0]), int(image_shape[1]))
    ranking = self._line_ranking(key)
    acquired = acquired.to(draws.device)
    partial = ~acquired.all(dim=-1)
    self._check_core_fits(ranking, acquired, key, rows=partial)
    if self.line_dim is None:
        drawn = (draws[:, 0] > 0).flatten(1)
    else:
        drawn = (draws[:, 0] > 0).any(dim=-2 if self.line_dim == -1 else -1)
    n = ranking.num_lines
    kept = self._ranking_on(ranking, key, draws.device).kept
    table = masks.acquired_budget(kept, acquired.sum(-1), n, strict=ranking.strict)
    budget = table.gather(1, timesteps.to(draws.device).view(-1, 1))[:, 0]
    core = self._budget_core_on(ranking, key, draws.device)
    # The per-seed shuffle is the owner's randperm: a seed fixes it whatever the device. Built on
    # the host from the host seeds and copied once, so no step reads a device value back.
    shuffle = _to_device(torch.stack([seeded_randperm(n, s) for s in seeds.tolist()]), draws.device)
    lines = masks.dynamic_lines(drawn, acquired, core, shuffle, budget)
    plane = lines_to_plane(lines, key, self.line_dim).to(draws.dtype)
    return torch.where(partial.view(-1, 1, 1, 1), plane, draws)
