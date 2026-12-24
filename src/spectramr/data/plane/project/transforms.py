"""``NormalizeTransform`` on the native library (``kernels::norm::map``).

An ``nn.Module`` on a tensor, as the owner: ``(x - mean) / std`` in float32 or float64, each
operation rounded to the dtype as torch's scalar ops; integer and bool tensors are lifted to
float32 first, as torch promotes them. float16, bfloat16, complex, CUDA and autograd tensors are
refused with their name: the kernel computes in float32 and float64 on the CPU only.
"""

from __future__ import annotations

import torch

from spectramr.data.plane._native import native
from spectramr.data.plane_spec.physics_transform import PhysicsTransform


class NormalizeTransform(PhysicsTransform):
    def __init__(self, mean: float, std: float):
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad or x.device.type != "cpu":
            raise ValueError(
                "NormalizeTransform on the plane runs on CPU tensors without autograd, got "
                f"{x.device.type} requires_grad={x.requires_grad}"
            )
        if not (x.is_floating_point() or x.is_complex()):
            x = x.to(torch.float32)
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"NormalizeTransform on the plane reads float32 or float64, not {x.dtype}"
            )
        src = x.contiguous().numpy()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        native.map_into(src, out.numpy(), [("sub", float(self.mean)), ("div", float(self.std))])
        return out
