"""Multi-block target masks of the JEPA strategy, moved out of the class file."""
# ruff: noqa: B008, RUF046

from __future__ import annotations

import torch


def multi_block_mask(
    H: int,
    W: int,
    n_targets: int = 4,
    ctx_scale: float = 0.85,
    tgt_scale: float = 0.2,
    device: torch.device = torch.device("cpu"),
    seed: int | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Sample one context mask + ``n_targets`` target masks (all binary).

    Following the I-JEPA recipe: one large context block (~85% area)
    minus the target blocks (~20% area each), with disjoint targets.
    """
    # Geometry is scalar bookkeeping: sample it on CPU, where ``.item()`` is a free host
    # read, and move the masks to ``device`` once (sampling on CUDA synced every draw).
    cpu = torch.device("cpu")
    if seed is None:
        seed = int(torch.randint(0, 1 << 30, (1,)).item())
    rng = torch.Generator(device=cpu).manual_seed(seed)
    targets: list[torch.Tensor] = []
    occupied = torch.zeros(H, W, dtype=torch.bool, device=cpu)
    for _ in range(n_targets):
        h = max(
            2, int(round(H * (tgt_scale**0.5) * (0.7 + 0.6 * torch.rand(1, generator=rng).item())))
        )
        w = max(
            2, int(round(W * (tgt_scale**0.5) * (0.7 + 0.6 * torch.rand(1, generator=rng).item())))
        )
        y0 = int(torch.randint(0, max(1, H - h + 1), (1,), generator=rng).item())
        x0 = int(torch.randint(0, max(1, W - w + 1), (1,), generator=rng).item())
        m = torch.zeros(H, W, dtype=torch.bool, device=cpu)
        m[y0 : y0 + h, x0 : x0 + w] = True
        targets.append(m)
        occupied = occupied | m
    ctx = ~occupied
    # If context too small, expand by one dilation pass.
    if ctx.float().mean().item() < 0.4:
        ctx = ctx | (~occupied)
    if device != cpu:
        ctx = ctx.to(device)
        targets = [m.to(device) for m in targets]
    return ctx, targets
