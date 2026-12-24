"""The Schramm-Loewner trajectory mask."""

import torch


def _generate_sle_kappa(
    self,
    shape: tuple[int, ...],
    acceleration_factor: float,
    n_points: int | None = None,
    allowed: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Schramm-Loewner Evolution multi-shot sampling at the declared acceleration.

    Unions independent SLE shots (``spectramr_io.masks.sle_budget_batch``, kappa 2) until exactly
    ``n_points`` bins are acquired (default ``round(H * W / acceleration_factor)``). An unknown
    kwarg raises; ``kappa`` other than 2 is not drawable.
    """
    from spectramr.infrastructure.physics.sampling.mask_generator.sle_trajectory import (
        build_sle_budget_mask,
    )

    kappa = kwargs.pop("kappa", 2.0)
    if kappa != 2.0 or kwargs:
        raise ValueError(f"sle_kappa draws kappa=2 with no extra options, got {kappa=}, {sorted(kwargs)}")
    h, w = (shape[1], shape[2]) if len(shape) == 3 else (shape[0], shape[1])
    if n_points is None:
        n_points = max(1, round(h * w / max(1.0, acceleration_factor)))
    mask_2d, _ = build_sle_budget_mask(
        (h, w), n_points, seed=0 if self.seed is None else int(self.seed), allowed=allowed
    )
    if len(shape) == 3:
        return mask_2d.unsqueeze(0).expand(shape[0], -1, -1).contiguous()
    return mask_2d
