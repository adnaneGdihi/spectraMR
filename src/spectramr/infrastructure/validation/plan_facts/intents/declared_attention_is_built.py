"""The declared attention is built as declared (``construct/attention_selection``).

Applies to a k-space cold-diffusion arm that declares ``model_kwargs.attention_type``;
an arm declaring none plans the default ``none``, which is not a declaration, so the
intent is omitted. The claim is a theorem over the proven decision: proven when the
declared name is planned (at the site its registration names, which the laws pin) and
recorded as declared, refuted when it is refused (an unregistered name, a backbone
with no seam for it, a name registered at part of the down/up pair, or ``bridge_only``
below two complex coils). The bridge attention is part of the plan: a narrow bridge is
recorded, not refuted.
"""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.attention import AttentionFact
from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "declared_attention_is_built"

PRELUDE = """\
def as_built(+o: AS.Out) -> Bool:
  match o:
    case AS.Plan{+s, +bl, +bo, +br}:
      match s:
        case AS.Default{}:
          False{}
        case AS.Declared{}:
          True{}
    case AS.Refused{+w}:
      False{}
"""

_ROLES = {"none": "AS.IsNone{}", "bridge_only": "AS.BridgeOnly{}"}
_BACKBONES = {"complex_unet": "AS.ComplexUnet{}", "unet": "AS.Unet{}"}
#: Two complex coils, stated here rather than read from BRIDGE_MIN_OUT_CHANNELS, so a
#: drifted threshold disagrees with the model instead of moving both sides.
_TWO_COMPLEX_COILS = 4


def declaration(fact: AttentionFact) -> str:
    """The declared name as the model's ``Decl``, from the registry facts the fact holds."""
    n = fact.name
    if n is None:
        return "AS.Absent{}"
    if not n.registered:
        return "AS.Unregistered{}"
    flags = (
        n.real,
        "down" in n.positions,
        "up" in n.positions,
        "bottleneck" in n.positions,
        n.builds_block,
    )
    role = _ROLES.get(n.name, "AS.Plain{}")
    return f"AS.Says{{AS.Name{{{role}, {', '.join(map(bend_bool, flags))}}}}}"


def width(out_channels: int | None) -> str:
    """The bridge width class: no Fourier bridge, two or more complex coils, or fewer."""
    if out_channels is None:
        return "AS.Outside{}"
    return "AS.Wide{}" if out_channels >= _TWO_COMPLEX_COILS else "AS.Thin{}"


def decide_call(fact: AttentionFact) -> str:
    """``AS.decide`` applied to the fact."""
    backbone = _BACKBONES.get(fact.backbone_type, "AS.OtherBackbone{}")
    pure, conv = bend_bool(fact.force_pure_kspace), bend_bool(fact.use_complex_conv)
    return f"AS.decide({declaration(fact)}, {backbone}, {pure}, {conv}, {width(fact.out_channels)})"


@plan_part(NAME, alias="AS", model="construct/attention_selection/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    del i  # the model takes the name's registry facts, not an id
    f = facts.attention
    if f is None:
        return None
    if f.errors:
        return Unverified(NAME, f"the attention facts could not be read: {f.errors[0][1]}", unread=True)
    if f.declared is None:
        return None
    return Theorem(NAME, f"as_built({decide_call(f)})", PRELUDE)
