"""Which parameters a non-default scheme writes, and why every other one is left alone.

Protection is resolved by parameter identity before planning: a parameter covered by any
declaration stays protected whichever module path, or tied alias, reaches it first.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from torch import nn
from torch.nn.utils import parametrize

from .protection import init_protection, protected_type_reason
from .targets import InitTarget, init_target, is_unregistered_subclass

if TYPE_CHECKING:
    from spectramr.config.schemas.initialization import InitializationConfigSchema

__all__ = ["Plan", "Planned", "plan_initialization"]


@dataclass
class Planned:
    qualname: str
    module: nn.Module
    target: InitTarget
    weights: tuple[nn.Parameter, ...]
    biases: tuple[nn.Parameter, ...]


@dataclass
class Plan:
    items: list[Planned] = field(default_factory=list)
    skipped: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    #: qualified module name -> declared reason
    protected: dict[str, str] = field(default_factory=dict)


@dataclass
class _Cover:
    params: set[int] = field(default_factory=set)
    modules: set[int] = field(default_factory=set)


def _protected(model: nn.Module, plan: Plan) -> _Cover:
    """Every protected parameter and whole-protected module, by identity, over every path."""
    cover = _Cover()
    for qualname, module in model.named_modules(remove_duplicate=False):
        marker = init_protection(module)
        type_reason = protected_type_reason(module)
        if type_reason is not None or (marker is not None and marker[1] is None):
            plan.protected.setdefault(qualname, marker[0] if marker else type_reason)
            cover.modules.update(id(m) for m in module.modules())
            cover.params.update(id(p) for p in module.parameters())
        elif marker is not None:
            plan.protected.setdefault(qualname, marker[0])
            cover.params.update(id(module._parameters[n]) for n in marker[1])
    return cover


def _is_parametrized(module: nn.Module, target: InitTarget) -> bool:
    return any(
        parametrize.is_parametrized(module, name) or name not in module._parameters
        for name in target.weights
    )


def plan_initialization(model: nn.Module, config: InitializationConfigSchema) -> Plan:
    """The writable layers of ``model`` under ``config``; every skip is named in the plan."""
    plan = Plan()
    cover = _protected(model, plan)
    seen: set[int] = set()

    def names(prefix: str, module: nn.Module, attrs: tuple[str, ...]) -> list[str]:
        return [f"{prefix}.{a}".lstrip(".") for a in attrs if module._parameters.get(a) is not None]

    for qualname, module in model.named_modules():
        target = init_target(module)
        if id(module) in cover.modules:
            if target is not None:
                plan.skipped["protected"] += names(qualname, module, target.weights + target.biases)
            continue
        own = [f"{qualname}.{n}".lstrip(".") for n, _ in module.named_parameters(recurse=False)]
        if parametrize.is_parametrized(module) and (target or is_unregistered_subclass(module)):
            # torch swaps in a generated subclass; the parametrisation owns the value.
            plan.skipped["parametrized"] += own + [
                f"{qualname}.{k}" for k in module.parametrizations
            ]
            continue
        if target is None:
            if is_unregistered_subclass(module):
                plan.skipped["unregistered_subclass"] += own
            continue
        if target.kind not in config.targets:
            continue
        if _is_parametrized(module, target):
            plan.skipped["parametrized"] += own
            continue
        weights = _claim(qualname, module, target.weights, cover, seen, plan, joint=True)
        biases: tuple[nn.Parameter, ...] = ()
        if config.bias == "keep":
            plan.skipped["bias_kept"] += names(qualname, module, target.biases)
        else:
            biases = _claim(qualname, module, target.biases, cover, seen, plan, joint=False)
        if weights or biases:
            plan.items.append(Planned(qualname, module, target, weights, biases))
    return plan


def _claim(
    qualname: str,
    module: nn.Module,
    attrs: tuple[str, ...],
    cover: _Cover,
    seen: set[int],
    plan: Plan,
    *,
    joint: bool,
) -> tuple[nn.Parameter, ...]:
    """The writable parameters among ``attrs``; a complex weight pair is kept or skipped whole."""
    present = [(a, module._parameters[a]) for a in attrs if module._parameters.get(a) is not None]
    reasons = {
        a: "protected" if id(p) in cover.params else "frozen" if not p.requires_grad else None
        for a, p in present
    }
    if joint and any(reasons.values()):
        reason = next(r for r in reasons.values() if r)
        reasons = dict.fromkeys(reasons, reason)
    out = []
    for attr, param in present:
        if reasons[attr]:
            plan.skipped[reasons[attr]].append(f"{qualname}.{attr}".lstrip("."))
        elif id(param) not in seen:  # a tied parameter is drawn once
            if param.is_complex():
                raise ValueError(
                    f"{qualname}.{attr} is a complex tensor in a real-valued handler; "
                    "register a complex-pair handler for its layer type"
                )
            seen.add(id(param))
            out.append(param)
    return tuple(out)
