"""The attention fact: what ``attention_plan`` decides an arm's attention from, and its answer.

Read for a k-space cold-diffusion arm through ``resolve_generator_kwargs`` and
``attention_plan_args``, the reader the audit witness uses. Per declared name it records
what the k-space attention registry and the real unet vocabulary (``AttentionType``) say
of it, the facts the proven model (``construct/attention_selection``) decides from; the
plan ``attention_plan`` returns is kept beside them so the differential test can bind the
two.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "AttentionFact",
    "NameFacts",
    "attention_fact",
    "attention_inputs",
    "name_facts",
    "plan_fact",
]


@dataclass(frozen=True)
class NameFacts:
    """What the registry and ``AttentionType`` say of one declared ``attention_type``.

    ``positions`` and ``builds_block`` are empty and False for an unregistered name.
    """

    name: str
    registered: bool
    real: bool
    positions: frozenset[str] = frozenset()
    builds_block: bool = False


@dataclass(frozen=True)
class AttentionFact:
    """One arm's ``attention_plan`` arguments, its declared name's facts and the decision.

    ``plan`` is ``(attention, source, block, bottleneck, bridge, bridge_reason)``;
    ``refusal`` is the refusal's reason. ``name`` is ``None`` when ``attention_type`` is
    undeclared.
    """

    backbone_type: str = ""
    declared: Any = None
    force_pure_kspace: bool = False
    use_complex_conv: bool = False
    out_channels: int | None = None
    name: NameFacts | None = None
    plan: tuple[str, str, str, str, bool, str] | None = None
    refusal: str | None = None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "generator_kwargs.resolve_generator_kwargs",
        "kspace_cold_diffusion_generator.attention_plan_args",
        "kspace_attention_registry.registered_kspace_attention",
        "kspace_attention_registry.kspace_attention_entry",
        "unet.AttentionType",
        "attention_plan.attention_plan",
    )


def attention_inputs(settings: Any) -> dict[str, Any] | None:
    """``attention_plan``'s arguments for a k-space cold-diffusion arm; ``None`` for any other."""
    from spectramr.config.schemas.model import is_kspace_cold_diffusion

    model_type = getattr(getattr(settings, "model", None), "model_type", None)
    if not is_kspace_cold_diffusion(model_type):
        return None
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.models.generators.kspace_cold_diffusion_generator import attention_plan_args
    from spectramr.models.registry import get_model_class

    kwargs = resolve_generator_kwargs(settings, model_cls=get_model_class(model_type))
    return attention_plan_args(kwargs, settings.model.out_channels)


def name_facts(declared: Any) -> NameFacts | None:
    """The registry's and ``AttentionType``'s facts on ``declared``; ``None`` when undeclared."""
    from spectramr.models.blocks.kspace_attention_registry import (
        kspace_attention_entry,
        registered_kspace_attention,
    )
    from spectramr.models.reconstruction.unet import AttentionType

    if declared is None:
        return None
    name = str(declared)
    real = name in {e.value for e in AttentionType}
    if name not in registered_kspace_attention():
        return NameFacts(name, False, real)
    entry = kspace_attention_entry(name)
    return NameFacts(name, True, real, frozenset(entry.positions), entry.builds_block)


def plan_fact(args: Mapping[str, Any]) -> AttentionFact:
    """The fact for ``attention_plan(**args)``: the declared name's facts and the answer."""
    from spectramr.models.blocks.attention_plan import AttentionRefusal, attention_plan

    fact = AttentionFact(**args, name=name_facts(args["declared"]))
    p = attention_plan(**args)
    if isinstance(p, AttentionRefusal):
        return replace(fact, refusal=p.reason)
    return replace(
        fact, plan=(p.attention, p.source, p.block, p.bottleneck, p.bridge, p.bridge_reason)
    )


def attention_fact(settings: Any) -> AttentionFact | None:
    """The attention fact; ``None`` for an arm that builds no k-space cold-diffusion generator."""
    try:
        args = attention_inputs(settings)
    except Exception as exc:  # recorded; the build raises it itself
        return AttentionFact(errors=(("kwargs", f"{type(exc).__name__}: {exc}"),))
    return None if args is None else plan_fact(args)
