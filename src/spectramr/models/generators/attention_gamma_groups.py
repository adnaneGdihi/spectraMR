"""The attention residual scalars (learning-rate ratio, membership, telemetry) and group norms.

Every attention block of the k-space generator is multiplied by a zero-initialised scalar
``gamma`` (``IdentityAtInitAttention``; ``PhaseSafeDualAttention`` on the bridge), so a block
starts as the identity. At the first step ``gamma`` is the only attention tensor with a
gradient, and nothing behind it learns faster than ``gamma`` grows. At the cohort's base
learning rate that growth is slow enough that the gates behind it stayed at their initial
value for whole runs. ``category_groups.attention_gamma`` scales the learning rate of these
scalars and of nothing else; the telemetry reports their size so a block that never switches
on shows in the training log. ``parameter_norm_telemetry`` does the same for the other learnable
groups outside the trunk.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torch import nn

#: The ratio an undeclared ``category_groups.attention_gamma`` takes: no group of its own.
ATTENTION_GAMMA_LR_RATIO_DEFAULT = 1.0


def attention_gammas(model: nn.Module) -> list[nn.Parameter]:
    """The trainable residual scalar of every attention block under *model*, in module order."""
    # Function-local: the audit imports this module and must not pull in the block library.
    from spectramr.models.blocks.attention import IdentityAtInitAttention, PhaseSafeDualAttention

    return [
        m.gamma
        for m in model.modules()
        if isinstance(m, (IdentityAtInitAttention, PhaseSafeDualAttention))
        and m.gamma.requires_grad
    ]


def split_attention_gamma_group(
    groups: list[dict[str, Any]], model: nn.Module, base_lr: float, lr_ratio: float
) -> list[dict[str, Any]]:
    """Move the attention scalars into their own optimizer group at ``base_lr * lr_ratio``.

    A ratio of 1.0 returns *groups* unchanged, so an arm that does not declare the knob
    builds the optimizer it built before. A declared ratio that reaches no parameter
    raises: the arm has no attention block to scale.
    """
    if lr_ratio == ATTENTION_GAMMA_LR_RATIO_DEFAULT:
        return groups
    gammas = attention_gammas(model)
    if not gammas:
        raise ValueError(
            f"category_groups.attention_gamma.lr_multiplier={lr_ratio} is declared, but the model "
            "holds no attention residual scalar (attention_type: none, or a backbone without "
            "the attention seam)."
        )
    ids = {id(p) for p in gammas}
    weight_decay = 0.0
    kept: list[dict[str, Any]] = []
    for group in groups:
        mine = [p for p in group["params"] if id(p) in ids]
        if mine:
            weight_decay = float(group.get("weight_decay", 0.0))
        rest = [p for p in group["params"] if id(p) not in ids]
        if rest:
            kept.append({**group, "params": rest})
    kept.append(
        {
            "name": "attention_gamma",
            "params": gammas,
            "lr": base_lr * lr_ratio,
            "weight_decay": weight_decay,
        }
    )
    return kept


def attention_gamma_telemetry(model: nn.Module) -> dict[str, torch.Tensor]:
    """Mean and largest ``|gamma|`` across the attention blocks, as 0-d device tensors.

    Empty when the model has no attention block. Zero means every block is still the identity.
    """
    gammas = attention_gammas(model)
    if not gammas:
        return {}
    size = torch.stack([g.detach().float().abs().mean() for g in gammas])
    return {"attention_gamma/mean_abs": size.mean(), "attention_gamma/max_abs": size.max()}


def _l2(params: list[nn.Parameter]) -> torch.Tensor:
    # One batched norm over the tensor list rather than a Python reduction per parameter.
    norms = torch._foreach_norm([p.detach() for p in params])
    return torch.linalg.vector_norm(torch.stack(norms).float())


def parameter_norm_telemetry(model: nn.Module) -> dict[str, torch.Tensor]:
    """L2 norm of each learnable group outside the trunk, as 0-d device tensors.

    A group that is learning shows a norm that moves between log rows; one that is not
    stays at its first value. Groups: the data-consistency layer, the contrast embedding,
    and the weights inside the attention blocks (the part ``gamma`` multiplies). A group
    the model does not hold, or holds without trainable parameters, is left out.
    """
    from spectramr.models.blocks.attention import IdentityAtInitAttention, PhaseSafeDualAttention

    groups: dict[str, list[nn.Parameter]] = {
        "dc_layer": [],
        "contrast_embedding": [],
        "attention": [],
    }
    for name in ("dc_layer", "contrast_embedding"):
        module = getattr(model, name, None)
        if module is not None:
            groups[name] = [p for p in module.parameters() if p.requires_grad]
    gamma_ids = {id(g) for g in attention_gammas(model)}
    for module in model.modules():
        if isinstance(module, (IdentityAtInitAttention, PhaseSafeDualAttention)):
            groups["attention"] += [
                p for p in module.parameters() if p.requires_grad and id(p) not in gamma_ids
            ]
    return {f"param_norm/{name}": _l2(params) for name, params in groups.items() if params}


__all__ = [
    "ATTENTION_GAMMA_LR_RATIO_DEFAULT",
    "attention_gamma_telemetry",
    "attention_gammas",
    "parameter_norm_telemetry",
    "split_attention_gamma_group",
]
