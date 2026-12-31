"""The strategy-owned criteria of ``GuidedSuperResolutionStrategy``, built from ``training.guided_sr``."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from spectramr.models.losses.hfen_loss import HFENLoss
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.ssim_loss import SSIMLoss

__all__ = ["GuidedSRCriteria", "build_guided_sr_criteria", "used_criteria_kwargs"]


class GuidedSRCriteria(NamedTuple):
    bce: torch.nn.Module
    ref: torch.nn.Module
    content: torch.nn.Module
    ssim: SSIMLoss
    hfen: HFENLoss


def build_guided_sr_criteria(block: Any, device: torch.device | str) -> GuidedSRCriteria:
    """Construct every criterion once, with the arguments the block declares."""
    bce_kwargs: dict[str, Any] = {"reduction": block.adv_reduction}
    for field, arg in (("adv_weight", "weight"), ("adv_pos_weight", "pos_weight")):
        if getattr(block, field) is not None:
            bce_kwargs[arg] = torch.tensor(float(getattr(block, field)))
    ssim, hfen = block.ssim, block.hfen
    return GuidedSRCriteria(
        bce=create_loss("bce_with_logits", **bce_kwargs).to(device),
        ref=create_loss("l2", reduction=block.ref_consistency_reduction),
        content=create_loss("l1", reduction=block.content_reduction),
        ssim=create_loss(
            "ssim",
            window_size=ssim.window_size,
            sigma=ssim.sigma,
            data_range=ssim.data_range,
            K1=ssim.k1,
            K2=ssim.k2,
            reduction=ssim.reduction,
            auto_range=ssim.auto_range,
        ).to(device),
        hfen=create_loss(
            "hfen",
            kernel_size=hfen.kernel_size,
            sigma=hfen.sigma,
            normalize=hfen.normalize,
            reduction=hfen.reduction,
        ).to(device),
    )


def used_criteria_kwargs(criteria: GuidedSRCriteria) -> dict[str, dict[str, Any]]:
    """Read the arguments back off the built modules, so the stamp is what ran."""
    bce = criteria.bce
    weights = {
        name: None if getattr(bce, name) is None else float(getattr(bce, name))
        for name in ("weight", "pos_weight")
    }
    ssim, hfen = criteria.ssim, criteria.hfen
    return {
        "bce_with_logits": {"reduction": bce.reduction, **weights},
        "l2_reference": {"reduction": criteria.ref.reduction},
        "l1_content": {"reduction": criteria.content.reduction},
        "ssim": {
            "window_size": ssim.window_size,
            "sigma": ssim.sigma,
            "data_range": ssim.data_range,
            "K1": ssim.K1,
            "K2": ssim.K2,
            "reduction": ssim.reduction,
            "auto_range": ssim.auto_range,
        },
        "hfen": {
            "kernel_size": hfen.kernel_size,
            "sigma": hfen.sigma,
            "normalize": hfen.normalize,
            "reduction": hfen.reduction,
        },
    }
