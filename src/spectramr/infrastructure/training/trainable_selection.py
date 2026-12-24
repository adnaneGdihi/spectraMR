"""The one owner of "which parameters train" (SPEC-LIFECYCLE-001 F1, F2).

Every ``requires_grad`` write for a build-time or stage-time freeze goes through this module:
``apply_trainable_selection`` (declarative, asserted), ``set_trainable`` (whole-model or
name-substring toggles for a stage) and ``freeze_lora_base_weights``. A selection never runs
inside a training step.
"""

import logging
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

from torch import nn

from spectramr.config.schemas.trainable_selection import (
    PrefixSelector,
    RegexSelector,
    RoleSelector,
    TrainableSelectionSchema,
    TrainSelector,
)
from spectramr.core.module_utils import unwrap_model
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.models.lora import LoRALayer
from spectramr.models.param_roles import resolve_param_role
from spectramr.models.physics_modules import physics_parameter_names

__all__ = [
    "TrainableReport",
    "TrainableSelectionError",
    "apply_for_optimizer",
    "apply_trainable_selection",
    "freeze_lora_base_weights",
    "select_parameter_names",
    "set_trainable",
]

logger = logging.getLogger(__name__)


class TrainableSelectionError(ValueError):
    """A selection that matches nothing, breaks an assertion or touches frozen physics."""


@dataclass(frozen=True)
class TrainableReport:
    """What a selection did: counts in elements, the checksum of everything left frozen."""

    trainable: int
    total: int
    fraction: float
    frozen_checksum: str
    selected: tuple[str, ...]


def _role_names(model: nn.Module, role: str) -> set[str]:
    classes = resolve_param_role(role)
    names: set[str] = set()
    if not classes:
        return names
    for prefix, module in model.named_modules():
        if not isinstance(module, classes):
            continue
        own = getattr(module, "ROLE_PARAMS", None)
        head = f"{prefix}." if prefix else ""
        if own is not None:
            names.update(f"{head}{n}" for n in own if n in module._parameters)
        else:
            names.update(f"{head}{n}" for n, _ in module.named_parameters())
    return names


def _matches(selector: TrainSelector, model: nn.Module, names: list[str]) -> set[str]:
    if isinstance(selector, PrefixSelector):
        p = selector.prefix
        return {n for n in names if n == p or n.startswith(f"{p}.")}
    if isinstance(selector, RegexSelector):
        try:
            rx = re.compile(selector.regex)
        except re.error as exc:
            raise TrainableSelectionError(f"invalid trainable regex {selector.regex!r}: {exc}") from exc
        return {n for n in names if rx.fullmatch(n)}
    if isinstance(selector, RoleSelector):
        return _role_names(model, selector.role) & set(names)
    raise TrainableSelectionError(f"unknown selector {selector!r}")


def _freeze_running_statistics(model: nn.Module, *, allowed: bool) -> int:
    """Pin the running statistics of every norm layer whose parameters are all frozen."""
    pinned = [
        m
        for m in model.modules()
        if isinstance(m, nn.modules.batchnorm._NormBase)
        and m.track_running_stats
        and not any(p.requires_grad for p in m.parameters(recurse=False))
    ]
    if pinned and not allowed:
        raise TrainableSelectionError(
            f"{len(pinned)} frozen norm layer(s) keep updating their running statistics; "
            "set trainable.freeze_norm_statistics: true or select them."
        )
    for m in pinned:
        m.momentum = 0.0
    return len(pinned)


def apply_trainable_selection(
    model: nn.Module,
    spec: TrainableSelectionSchema,
    *,
    frozen_physics: frozenset[str],
    allow_frozen_physics_override: bool = False,
) -> TrainableReport:
    """Set ``requires_grad`` on every parameter of ``model`` from ``spec`` and report it.

    ``mode="all"`` writes nothing: it counts, logs and asserts what the model already carries.
    Raises on a selector matching nothing, an unknown role, an ``expected_count`` or
    ``max_trainable_fraction`` violation, zero trainable parameters, a frozen-physics parameter
    selected without ``allow_frozen_physics_override`` (``model.allow_frozen_physics_override``,
    passed in), and frozen running-stat norms while ``freeze_norm_statistics`` is False. Frozen
    running-stat norms get ``momentum=0.0``.

    SPEC-LIFECYCLE-001 F1, F2. Cost class: host-side, once per run (one checksum transfer).
    """
    named = list(model.named_parameters())
    names = [n for n, _ in named]
    if spec.mode == "select":
        selected: set[str] = set()
        for selector in spec.train:
            hit = _matches(selector, model, names)
            if not hit:
                raise TrainableSelectionError(
                    f"trainable selector {selector!r} matches no parameter; "
                    f"top-level prefixes are {sorted({n.split('.')[0] for n in names})}"
                )
            selected |= hit
        physics = sorted(selected & frozen_physics)
        if physics and not allow_frozen_physics_override:
            raise TrainableSelectionError(
                f"trainable selection would train frozen physics parameter(s) {physics[:5]}"
            )
        for n, p in named:
            p.requires_grad_(n in selected)
        _freeze_running_statistics(model, allowed=spec.freeze_norm_statistics)
    total = sum(p.numel() for _, p in named)
    on = [(n, p) for n, p in named if p.requires_grad]
    trainable = sum(p.numel() for _, p in on)
    fraction = trainable / total if total else 0.0
    if trainable == 0:
        raise TrainableSelectionError(f"no trainable parameter out of {total} (mode={spec.mode!r})")
    if spec.expected_count is not None and trainable != spec.expected_count:
        raise TrainableSelectionError(
            f"trainable.expected_count={spec.expected_count} but {trainable} parameters train"
        )
    if spec.max_trainable_fraction is not None and fraction > spec.max_trainable_fraction:
        raise TrainableSelectionError(
            f"trainable fraction {fraction:.4f} exceeds trainable.max_trainable_fraction="
            f"{spec.max_trainable_fraction}"
        )
    frozen_names = [n for n, p in named if not p.requires_grad]
    report = TrainableReport(
        trainable=trainable,
        total=total,
        fraction=fraction,
        frozen_checksum=checksum_parameters(model, frozen_names),
        selected=tuple(n for n, _ in on),
    )
    logger.info("trainable parameters: %d / %d (%.2f%%), mode=%s", trainable, total, 100 * fraction, spec.mode)
    return report


def select_parameter_names(model: nn.Module, names: Iterable[str]) -> TrainableReport:
    """Train exactly the parameters called ``names``; freeze the rest (legacy-route entry)."""
    spec = TrainableSelectionSchema(mode="select", train=[PrefixSelector(prefix=n) for n in names])
    return apply_trainable_selection(
        model, spec, frozen_physics=frozenset(physics_parameter_names(model))
    )


def set_trainable(model: nn.Module, trainable: bool, *, name_contains: Collection[str] = ()) -> int:
    """Set ``requires_grad`` on every parameter, or on those whose name contains a pattern.

    For stage toggles (freeze a stage, unfreeze everything at ``finetune_epoch``). Returns the
    number of elements touched. Cost class: host-side, once per toggle.
    """
    touched = 0
    for n, p in model.named_parameters():
        if name_contains and not any(pattern in n for pattern in name_contains):
            continue
        p.requires_grad_(trainable)
        touched += p.numel()
    return touched


def freeze_lora_base_weights(model: nn.Module) -> int:
    """Freeze the pre-trained ``weight`` of every LoRA layer; its adapters and bias are untouched."""
    layers = [m for m in model.modules() if isinstance(m, LoRALayer) and getattr(m, "r", 0) > 0]
    for m in layers:
        m.weight.requires_grad_(False)
    return len(layers)


def apply_for_optimizer(model: Any, optimization: Any, *, role: str) -> TrainableReport | None:
    """Run the configured selection on the generator before its optimizer is built; stamp it.

    Raw parameter lists cannot be selected by name, so ``mode="select"`` on one raises.
    """
    spec = optimization.trainable
    if role != "generator":
        return None
    if not isinstance(model, nn.Module):
        if spec.mode == "select":
            raise TrainableSelectionError("optimization.trainable.mode='select' needs a model, got raw parameters")
        return None
    base = unwrap_model(model)
    frozen = frozenset(physics_parameter_names(base)) if spec.mode == "select" else frozenset()
    report = apply_trainable_selection(base, spec, frozen_physics=frozen)
    # Read by ``count_parameters`` (same seam as ``weight_decay_exclusion_record``).
    base.trainable_selection_record = {
        **spec.model_dump(mode="json"),
        "trainable": report.trainable,
        "total": report.total,
        "fraction": report.fraction,
        "frozen_checksum": report.frozen_checksum,
    }
    return report
