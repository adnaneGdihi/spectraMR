"""High-field volumes seen by the voxels of a coarser scan: affine, distortion, voxel average."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.low_field.displacement import displacement_mm

__all__ = ["half_fov_mm", "sample_on_grid"]


def half_fov_mm(affine: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Half the field of view along R, A, S of a grid aligned with them; raises on an oblique one."""
    axes = affine[:3, :3].abs()
    if (axes > 1e-3 * axes.max()).sum() != 3:
        raise ValueError("the low-field grid must be aligned with the RAS axes")
    return axes @ torch.tensor(shape, dtype=affine.dtype, device=affine.device) / 2.0


def sample_on_grid(
    sources: Sequence[tuple[torch.Tensor, torch.Tensor]],
    affine: torch.Tensor,
    shape: tuple[int, int, int],
    *,
    subsamples: tuple[int, int, int],
    average_inplane: bool = True,
    pose: torch.Tensor | None = None,
    displacement: torch.Tensor | None = None,
    slices_at_once: int = 4,
) -> torch.Tensor:
    """``[C, S, H, W]`` of every ``(volume [C, I, J, K], its affine)``, channels in order.

    ``affine`` maps ``(slice, row, column)`` to RAS mm. Each voxel is the mean of ``subsamples``
    points along its three axes. A point ``x`` of the scanner reads the source at
    ``pose (x + d(x))``. Without ``average_inplane`` the result keeps the in-plane sub-samples.
    """
    device, dtype = sources[0][0].device, torch.float32
    exact = torch.float64
    affine = affine.to(device, exact)
    half = half_fov_mm(affine, shape)
    size = torch.tensor(shape, device=device, dtype=exact)
    centre = affine[:3, :3] @ ((size - 1.0) / 2.0) + affine[:3, 3]
    s, r, c = (
        (torch.arange(n * k, device=device, dtype=exact) + 0.5) / k - 0.5
        for n, k in zip(shape, subsamples, strict=True)
    )
    pose = torch.eye(4, dtype=exact, device=device) if pose is None else pose.to(device, exact)
    to_index = [torch.linalg.inv(a.to(device, exact)) @ pose for _, a in sources]
    ks, kr, kc = subsamples
    out = []
    for chunk in s.split(slices_at_once * ks):
        index = torch.stack(torch.meshgrid(chunk, r, c, indexing="ij"), -1)
        x = index @ affine[:3, :3].T + affine[:3, 3]
        if displacement is not None:
            x = x + displacement_mm(displacement, (x - centre) / half)
        seen = []
        for (volume, _), m in zip(sources, to_index, strict=True):
            n = torch.tensor(volume.shape[1:], device=device, dtype=exact)
            q = (x @ m[:3, :3].T + m[:3, 3]) * 2.0 / (n - 1.0) - 1.0
            v = F.grid_sample(
                volume[None].to(dtype), q.flip(-1)[None].to(dtype), mode="bilinear",
                padding_mode="zeros", align_corners=True,
            )[0]  # fmt: skip
            seen.append(v)
        fine = torch.cat(seen).unflatten(1, (-1, ks)).mean(2)
        if average_inplane:
            fine = fine.unflatten(3, (-1, kc)).mean(4).unflatten(2, (-1, kr)).mean(3)
        out.append(fine)
    return torch.cat(out, 1)
