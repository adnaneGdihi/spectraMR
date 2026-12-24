"""The generator's output domain is decided by a declaration (``dispatch/output_domain``).

Applies to every arm. An arm whose ``model.target_domain`` or model registration names
the domain is a theorem over the proven decision: proven when that declaration is what
decides, refuted when it is not (a ``target_domain`` naming no domain refuses). With
neither, a legacy table, a heuristic or the image default decides; that is a guess, not
a declaration honoured, so the intent is unverified, never passed. So is a model that
registers several domains with no ``target_domain`` to pick one.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts, OutputDomainFact
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "output_domain_decided_by_declaration"

PRELUDE = """\
def od_same(+a: OD.Dom, +b: OD.Dom) -> Bool:
  match a:
    case OD.Image{}:
      match b:
        case OD.Image{}:
          True{}
        case OD.Kspace{}:
          False{}
    case OD.Kspace{}:
      match b:
        case OD.Image{}:
          False{}
        case OD.Kspace{}:
          True{}

def od_by_declaration_tier(+t: OD.Tier) -> Bool:
  match t:
    case OD.Declared{}:
      True{}
    case OD.Registered{}:
      True{}
    case OD.Listed{}:
      False{}
    case OD.PhysicsRecon{}:
      False{}
    case OD.LoaderServes{}:
      False{}
    case OD.Default{}:
      False{}

def od_by_declaration(+r: OD.Out, +d: OD.Dom) -> Bool:
  match r:
    case OD.Decided{+e, +t}:
      Bool.and(od_same(e, d), od_by_declaration_tier(t))
    case OD.Refused{}:
      False{}
"""

_DOMS = {"image": "OD.Image{}", "kspace": "OD.Kspace{}"}
_TIERS = {
    4: "a legacy model table",
    5: "physics.kspace.enable_kspace_recon",
    6: "the loader's domain",
    7: "the image default",
}


def _domain(value: Any) -> str | None:
    """The domain a declared string names, or None (undeclared or not a domain)."""
    return value.lower() if isinstance(value, str) and value.lower() in _DOMS else None


def declaration(fact: OutputDomainFact) -> str:
    """``model.target_domain`` as the model's ``Decl``: a non-string is undeclared."""
    if not isinstance(fact.target, str):
        return "OD.Undeclared{}"
    d = _domain(fact.target)
    return f"OD.Says{{{_DOMS[d]}}}" if d else "OD.Unknown{}"


def decide_call(fact: OutputDomainFact) -> str:
    """``OD.decide`` applied to the fact; the loss domain is passed so the model can ignore it."""
    reg = fact.registration
    registration = f"OD.Registers{{{_DOMS[reg]}}}" if reg in _DOMS else "OD.Absent{}"
    if reg == "ambiguous":
        registration = "OD.Ambiguous{}"
    loss = "OD.NoLoss{}" if fact.loss_domain in (None, "") else "OD.LossOther{}"
    if (d := _domain(fact.loss_domain)) is not None:
        loss = f"OD.LossSays{{{_DOMS[d]}}}"
    flags = (
        fact.listed_kspace,
        fact.listed_image,
        fact.kspace_recon,
        fact.loader_serves_kspace,
        fact.image_coil_mode,
    )
    args = ", ".join([declaration(fact), registration, *map(bend_bool, flags), loss])
    return f"OD.decide({args})"


@plan_part(NAME, alias="OD", model="dispatch/output_domain/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    f = facts.output_domain
    if f is None:
        return None
    if f.errors:
        return Unverified(NAME, f"the output-domain facts could not be read: {f.errors[0][1]}", unread=True)
    decl = declaration(f)
    if decl == "OD.Undeclared{}" and f.registration == "ambiguous":
        return Unverified(
            NAME,
            "the model registers no single output domain and model.target_domain is "
            f"undeclared; {_TIERS.get(f.tier or 0, 'a later tier')} decides {f.domain!r}",
        )
    if decl == "OD.Undeclared{}" and f.registration not in _DOMS:
        return Unverified(
            NAME,
            f"nothing declares the output domain; {_TIERS.get(f.tier or 0, 'a later tier')} "
            f"decides {f.domain!r}",
        )
    expected = _domain(f.target) or _domain(f.registration) or "image"
    return Theorem(NAME, f"od_by_declaration({decide_call(f)}, {_DOMS[expected]})", PRELUDE)
