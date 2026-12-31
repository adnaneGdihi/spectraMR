"""Small random problems for every solver the layer differentiates, with the arrays each one needs."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

B, C, H, W = 2, 4, 20, 14
SAMPLES = 260
SLICES = 2
READOUT_S = 8e-3

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ],
    ),
]
CARTESIAN = (
    "cg_sense",
    "lsqr_sense",
    "lsmr_sense",
    "minres_sense",
    "chebyshev_sense",
    "kaczmarz_sense",
)
DIFFERENTIABLE = (*CARTESIAN, "sms_sense", "cg_sense_nufft", "cg_sense_b0")


def noise(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def coils(*lead: int, seed: int = 1) -> torch.Tensor:
    """Smooth random maps ``(*lead, C, H, W)`` of unit root sum of squares."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    basis = torch.stack([torch.ones_like(x), x, y, x * y]).to(torch.complex64)
    maps = torch.einsum("...ck,khw->...chw", noise(*lead, C, 4, seed=seed), basis)
    return maps / maps.abs().square().sum(-3, keepdim=True).sqrt()


def lines(seed: int = 2) -> torch.Tensor:
    """A mask ``(B, 1, H, W)`` of random columns, about half of them, not the same for the items."""
    keep = torch.rand(B, 1, 1, W, generator=torch.Generator().manual_seed(seed)) < 0.5
    keep[..., W // 2 - 1 : W // 2 + 1] = True
    return keep.float().expand(B, 1, H, W).contiguous()


def problem(method: str, device: str, max_iter: int = 300) -> dict[str, Any]:
    """``params`` and the tensors of a call; ``image`` is the network's."""
    params: dict[str, Any] = {"max_iter": max_iter}
    if method == "kaczmarz_sense":
        params["tol"] = 1e-6  # its default, 1e-4, is coarser than the differences compared
    image, maps, kspace = noise(B, H, W, seed=3), coils(B), noise(B, C, H, W, seed=4)
    call: dict[str, Any] = {}
    if method == "sms_sense":
        image, maps = noise(B, SLICES, H, W, seed=3), coils(B, SLICES)
        call = {"mask": lines(), "arrays": {"shifts": torch.tensor([0.0, 0.5])}}
        kspace = kspace * call["mask"]
    elif method in ("cg_sense_nufft", "cg_sense_b0"):
        g = torch.Generator().manual_seed(5)
        arrays = {"trajectory": (torch.rand(2, SAMPLES, generator=g) - 0.5) * 2 * math.pi}
        kspace = noise(B, C, SAMPLES, seed=4)
        if method == "cg_sense_b0":
            arrays["field_map"] = torch.linspace(-60, 60, W).expand(H, W).contiguous()
            arrays["sample_times"] = torch.linspace(0, READOUT_S, SAMPLES)
            params["segments"] = 8
        call = {"arrays": arrays}
    else:
        call = {"mask": lines()}
        kspace = kspace * call["mask"]
    call |= {"kspace": kspace, "image": image, "maps": maps}
    return {
        "params": params,
        **{
            k: {n: a.to(device) for n, a in v.items()} if isinstance(v, dict) else v.to(device)
            for k, v in call.items()
        },
    }


def split(p: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(params, the arguments of the call)``."""
    return p["params"], {k: v for k, v in p.items() if k != "params"}
