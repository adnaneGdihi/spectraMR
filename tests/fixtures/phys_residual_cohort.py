"""The tiny seed-0 cohort the PR-CC characterisation golden and the operation test both run."""

import torch

from spectramr.infrastructure.physics.multi_physics_bloch import MultiPhysicsBlochLayer

SUBJECTS = ("s0", "s1", "s2", "s3")
ACQUISITION = {"TR": 3000.0, "TE": 90.0, "TI": 0.0}


def phys_residual_params() -> torch.Tensor:
    """A fixed (rho, T1, T2) map, ``[1, 3, 8, 8]``."""
    yy, xx = torch.meshgrid(torch.linspace(0.4, 1.0, 8), torch.linspace(0.5, 1.0, 8), indexing="ij")
    return torch.stack([0.6 + 0.4 * xx, 600.0 + 800.0 * yy, 60.0 + 80.0 * xx])[None]


def phys_residual_batches(params: torch.Tensor, batch_size: int) -> list[dict]:
    """4 subjects x ``4 // batch_size`` noisy re-renders of ``params``, one subject per batch."""
    layer = MultiPhysicsBlochLayer(learnable_flip_angle=False)
    gen = torch.Generator().manual_seed(0)
    batches = []
    for sid in SUBJECTS:
        for _ in range(4 // batch_size):
            p = params.expand(batch_size, -1, -1, -1)
            clean = layer(
                {"rho": p[:, 0:1], "t1": p[:, 1:2], "t2": p[:, 2:3]},
                {**ACQUISITION, "contrast_type": 0},
            )
            noise = 0.05 * torch.randn(clean.shape, generator=gen)
            batches.append(
                {
                    "input": clean,
                    "target": clean + noise,
                    "field_strength": 0.3,
                    "subject_id": [sid] * batch_size,
                }
            )
    return batches
