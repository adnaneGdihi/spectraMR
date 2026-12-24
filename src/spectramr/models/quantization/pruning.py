"""Pruning amount rule, structured masks and the regrowth check (SPEC-LIFECYCLE-001 Q7).

Cost class: host-side validation; ``l2_filter_masks`` is one norm reduction per prunable layer,
once per run; ``apply_masks`` is one elementwise multiply per masked layer, called after each
optimiser step during the fine-tune.
"""

from collections.abc import Callable, Collection, Mapping

import torch
from torch import nn

from spectramr.core.seeding import generator_from_seed
from spectramr.models.quantization.rules import physics_module_names

SEMI_STRUCTURED_AMOUNT = 0.5
PRUNE_METHODS = ("l1_global", "l2_filter", "random", "semi_structured_2_4")
_PRUNABLE = (nn.modules.conv._ConvNd, nn.Linear)


def resolve_prune_amount(method: str, amount: float | None) -> float:
    """``semi_structured_2_4`` is fixed at 0.5 and any other amount raises ``ValueError``; an
    unknown method raises.

    SPEC-LIFECYCLE-001 Q7.
    """
    if method not in PRUNE_METHODS:
        raise ValueError(f"unknown pruning method {method!r}; use one of {list(PRUNE_METHODS)}")
    if method == "semi_structured_2_4":
        if amount not in (None, SEMI_STRUCTURED_AMOUNT):
            raise ValueError(f"semi_structured_2_4 is fixed at amount 0.5, got {amount}")
        return SEMI_STRUCTURED_AMOUNT
    if amount is None or not 0.0 < amount < 1.0:
        raise ValueError(f"pruning method {method!r} needs an amount in (0, 1), got {amount}")
    return float(amount)


def l2_filter_masks(
    model: nn.Module, amount: float, *, exclude: Collection[str] = ()
) -> dict[str, torch.Tensor]:
    """Bool masks (True = pruned) zeroing each layer's ``amount`` lowest-L2 output filters.

    SPEC-LIFECYCLE-001 Q7. Physics modules and ``exclude`` are skipped; at least one filter is
    kept per layer. Conv/Linear: filters on dim 0; ConvTranspose: dim 1.
    """
    resolve_prune_amount("l2_filter", amount)
    skip = physics_module_names(model) | set(exclude)
    masks: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if name in skip or not isinstance(module, _PRUNABLE):
            continue
        w = module.weight.detach()
        out_dim = 1 if isinstance(module, nn.modules.conv._ConvTransposeNd) else 0
        norms = w.transpose(0, out_dim).flatten(1).float().norm(dim=1)
        k = min(int(amount * norms.numel()), norms.numel() - 1)
        pruned = torch.zeros_like(norms, dtype=torch.bool)
        if k > 0:
            pruned[norms.topk(k, largest=False).indices] = True
        shape = [1] * w.dim()
        shape[out_dim] = -1
        masks[name] = pruned.view(shape).expand_as(w).clone()
    return masks


def prunable_layers(model: nn.Module, exclude: Collection[str] = ()) -> dict[str, nn.Module]:
    """Conv/Linear layers outside every physics module and ``exclude``, in ``named_modules`` order."""
    skip = physics_module_names(model) | set(exclude)
    return {n: m for n, m in model.named_modules() if n not in skip and isinstance(m, _PRUNABLE)}


def skipped_physics_layers(model: nn.Module) -> list[str]:
    """Conv/Linear layers pruning leaves alone because they sit in a physics module."""
    physics = physics_module_names(model)
    return sorted(n for n, m in model.named_modules() if n in physics and isinstance(m, _PRUNABLE))


def l1_global_masks(
    model: nn.Module, amount: float, *, exclude: Collection[str] = ()
) -> dict[str, torch.Tensor]:
    """Bool masks (True = pruned): the globally smallest-magnitude ``amount`` of all prunable weights.

    SPEC-LIFECYCLE-001 Q7. One threshold over every layer (``kthvalue``: ``quantile`` caps at 2**24
    elements); weights at or below it are pruned, as the retired ``PruningManager`` did.
    """
    resolve_prune_amount("l1_global", amount)
    layers = prunable_layers(model, exclude)
    if not layers:
        return {}
    mags = torch.cat([m.weight.detach().abs().flatten() for m in layers.values()])
    k = int(amount * mags.numel())
    if k == 0:
        return {n: torch.zeros_like(m.weight, dtype=torch.bool) for n, m in layers.items()}
    threshold = mags.float().kthvalue(k).values
    return {n: m.weight.detach().abs() <= threshold for n, m in layers.items()}


def random_masks(
    model: nn.Module, amount: float, seed: int, *, exclude: Collection[str] = ()
) -> dict[str, torch.Tensor]:
    """Bool masks (True = pruned): each weight pruned with probability ``amount``, seeded by ``seed``.

    SPEC-LIFECYCLE-001 Q7. A CPU generator, so the draw is identical on every device.
    """
    resolve_prune_amount("random", amount)
    gen = generator_from_seed(int(seed))
    return {
        n: (torch.rand(m.weight.shape, generator=gen) < amount).to(m.weight.device)
        for n, m in prunable_layers(model, exclude).items()
    }


def prune_masks(
    method: str, model: nn.Module, amount: float, *, seed: int | None = None
) -> dict[str, torch.Tensor]:
    """The masks of ``method``; an unknown method raises, ``random`` without a seed raises.

    SPEC-LIFECYCLE-001 Q7. Host-side once per run.
    """
    if method not in _MASKS:
        raise ValueError(f"unknown pruning method {method!r}; use l1_global, l2_filter or random")
    return _MASKS[method](model, amount, seed)


def _seeded_random_masks(model: nn.Module, amount: float, seed: int | None) -> dict[str, torch.Tensor]:
    if seed is None:
        raise ValueError("random pruning needs the parent's integer run seed; got none")
    return random_masks(model, amount, seed)


#: Mask builder per pruning method: (model, amount, seed) -> masks.
_MASKS: dict[str, Callable[[nn.Module, float, int | None], dict[str, torch.Tensor]]] = {
    "l1_global": lambda model, amount, _seed: l1_global_masks(model, amount),
    "l2_filter": lambda model, amount, _seed: l2_filter_masks(model, amount),
    "random": _seeded_random_masks,
}


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Mapping[str, torch.Tensor]) -> None:
    """Zero the pruned weights in place; call after every optimiser step of the fine-tune."""
    for name, mask in masks.items():
        model.get_submodule(name).weight.masked_fill_(mask, 0.0)


def pruned_weights_regrown(model: nn.Module, masks: Mapping[str, torch.Tensor]) -> list[str]:
    """Names of layers whose weight is non-zero where ``masks`` (bool, True = pruned) says zero.

    SPEC-LIFECYCLE-001 Q7; the body of the ``pruned_weights_stay_zero`` witness.
    """
    return [
        name
        for name, mask in masks.items()
        if bool((model.get_submodule(name).weight.detach()[mask] != 0).any())
    ]
