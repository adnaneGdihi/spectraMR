"""Step bodies of :class:`PaDNetTrainingStrategy`."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.models.generators.padnet import steady_state_mz
from spectramr.models.losses.computers.base import LossOutput


def physics_objective(
    physics_loss: Any, pred: torch.Tensor, target: torch.Tensor, **_: Any
) -> LossOutput:
    """The physics loss as the step's objective: its total weighs columns it does not log."""
    loss = physics_loss(pred, target)
    return LossOutput(
        total=loss["total"],
        components={"g_loss_mse": loss["l2_image"], "g_loss_reg": loss["regularization"]},
    )


def bloch_image(
    generator: Any,
    q_maps: torch.Tensor,
    condition: torch.Tensor,
    tr: torch.Tensor,
    te: torch.Tensor,
) -> torch.Tensor:
    """The magnitude image the generator's Bloch solver synthesises from ``q_maps``."""
    batch_size = condition.size(0)
    # 3. Bloch Simulation
    # q_maps: [B, 3, H, W] (T1, T2, PD)
    t1 = q_maps[:, 0:1]
    t2 = q_maps[:, 1:2]
    pd = q_maps[:, 2:3]

    # Prepare m0
    m0 = torch.zeros(
        batch_size,
        condition.shape[2],
        condition.shape[3],
        3,
        device=condition.device,
    )
    m0[..., 2] = steady_state_mz(pd, t1, tr).squeeze(1)

    # Update solver
    # The model's own solver, which already sits on the right device and dtype.
    solver = generator.bloch_solver
    solver.tr = tr
    # per-sample TE against [B, H, W] T2 maps
    solver.te = te.view(-1, 1, 1)  # ty: ignore[invalid-assignment]
    solver.t1 = t1.squeeze(1)
    solver.t2 = t2.squeeze(1)

    # Simulate
    # signal: [B, H, W, 2]
    signal = solver(m0)

    # Magnitude
    # signal is [B, H, W, 2], need [B, 2, H, W] for SSOT
    from spectramr.data.normalization.image_math import compute_magnitude

    signal_permuted = signal.permute(0, 3, 1, 2)
    pred_image = compute_magnitude(signal_permuted).unsqueeze(1)  # [B, 1, H, W]
    return pred_image


def magnitude_target(target: torch.Tensor) -> torch.Tensor:
    """An even-channel real target read as complex pairs, combined to magnitude."""
    if target.shape[1] % 2 == 0 and not target.is_complex():  # Complex
        b, c, h, w = target.shape
        t_reshaped = target.permute(0, 2, 3, 1).contiguous().view(b, h, w, c // 2, 2)
        t_complex = torch.view_as_complex(t_reshaped).permute(0, 3, 1, 2)
        target = torch.sqrt(torch.sum(t_complex.abs() ** 2, dim=1, keepdim=True)).unsqueeze(1)
    return target
