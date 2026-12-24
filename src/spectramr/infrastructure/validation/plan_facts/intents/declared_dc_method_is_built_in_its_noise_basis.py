"""The declared DC method is the layer built, in its source's noise basis (``construct/dc_selection``).

A k-space cold-diffusion arm only; any other arm has no DC fact and the intent is omitted.
The off-grid method ``nufft_sample`` is built only on an off-grid forward process; the model
refuses it on a grid process, and every grid method on an off-grid one.
The target is the declaration (the schema default only when nothing is declared), and
the prelude derives the expected basis from it; the plan Python returned is never the target.
"""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.dc import DCFact
from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "declared_dc_method_is_built_in_its_noise_basis"

#: ``dc_method`` -> model constructor; any other declared value is ``Unknown``.
METHODS = {
    "hard": "Hard",
    "soft": "Soft",
    "noise_adjusted": "NoiseAdjusted",
    "adaptive": "Adaptive",
    "kan_adaptive": "KanAdaptive",
    "noise_adaptive": "NoiseAdaptive",
    "wiener_gain": "WienerGain",
    "target_aware_fsdc": "TargetAware",
    "whitened_guard": "Guard",
    "nufft_sample": "NufftSample",
}
#: ``noise_sigma_source`` -> model constructor; any other value is ``BadSrc``.
SOURCES = {"estimate": "Estimate", "committed": "Committed", "whitened": "Whitened"}

_ORDER = (*METHODS.values(), "Unknown")
_PLANS = ("ByBackbone", "Off", "BadSource", "BadMethod", "NeedsLogState", "NotHard",
          "GuardNoSigma", "GuardNoRadius", "GuardLogged", "NoTarget", "BetaNotBool", "BetaUnread",
          "OffGridOnGrid", "GridOnOffGrid")  # fmt: skip


def _plan_is(name: str, ctor: str) -> str:
    rows = [f"    case DCS.Builds{{+m, +b}}:\n      {'True{}' if ctor == 'Builds' else 'False{}'}"]
    rows += [f"    case DCS.{c}{{}}:\n      {'True{}' if c == ctor else 'False{}'}" for c in _PLANS]
    return f"def {name}(p: DCS.Plan) -> Bool:\n  match p:\n" + "\n".join(rows) + "\n"


PRELUDE = (
    "def dcs_midx(m: DCS.Method) -> U32:\n  match m:\n"
    + "\n".join(f"    case DCS.{c}{{}}:\n      {i}" for i, c in enumerate(_ORDER))
    + "\n\ndef dcs_bidx(b: DCS.Basis) -> U32:\n  match b:\n"
    "    case DCS.NoBasis{}:\n      0\n    case DCS.CommittedBasis{}:\n      1\n"
    "    case DCS.IdentityBasis{}:\n      2\n\n"
    "def dcs_guard_basis(s: DCS.Src) -> DCS.Basis:\n  match s:\n"
    "    case DCS.Committed{}:\n      DCS.CommittedBasis{}\n    case DCS.Whitened{}:\n"
    "      DCS.IdentityBasis{}\n    case DCS.Estimate{}:\n      DCS.NoBasis{}\n"
    "    case DCS.BadSrc{}:\n      DCS.NoBasis{}\n\n"
    "def dcs_built(p: DCS.Plan, +m: U32, +b: U32) -> Bool:\n  match p:\n"
    "    case DCS.Builds{+pm, +pb}:\n"
    "      Bool.and(U32.is_eq(dcs_midx(pm), m), U32.is_eq(dcs_bidx(pb), b))\n"
    + "\n".join(f"    case DCS.{c}{{}}:\n      False{{}}" for c in _PLANS)
    + "\n\n"
    + _plan_is("dcs_off", "Off")
    + "\n"
    + _plan_is("dcs_by_backbone", "ByBackbone")
)


def method_ctor(method: str | None) -> str:
    return f"DCS.{METHODS.get(str(method), 'Unknown')}{{}}"


def source_ctor(source: str | None) -> str:
    return f"DCS.{SOURCES.get(str(source), 'BadSrc')}{{}}"


def plan_call(f: DCFact) -> str:
    """``DCS.plan(...)`` over the fact's classified inputs."""
    if not f.has_declaration:
        decl = "DCS.Undeclared{}"
    elif f.disabled_spelling:
        decl = "DCS.NoDc{}"
    else:
        decl = f"DCS.Declared{{{method_ctor(f.declared)}}}"
    log = {None: "DCS.LogUnset{}", True: "DCS.Logged{}", False: "DCS.Linear{}"}[f.log_scaled]
    beta = f.wiener_learnable_beta
    wb = "WbAbsent" if beta is None else "WbBool" if isinstance(beta, bool) else "WbBad"
    return (
        f"DCS.plan({source_ctor(f.sigma_source)}, {bend_bool(bool(f.use_dc))}, {decl}, "
        f"{method_ctor(f.default)}, {bend_bool(bool(f.backbone_owns_dc))}, {log}, "
        f"{bend_bool(f.guard_radius_declared)}, {bend_bool(f.target_channels_known)}, DCS.{wb}{{}}, "
        f"{bend_bool(f.off_grid)})"
    )


@plan_part(NAME, alias="DCS", model="construct/dc_selection/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    del i  # no interned names: every input is a constructor
    f = facts.dc
    if f is None:
        return None
    if f.errors:
        return Unverified(NAME, f"the DC fact could not be read: {dict(f.errors)}", unread=True)
    call = plan_call(f)
    if not f.use_dc or f.disabled_spelling:
        return Theorem(NAME, f"dcs_off({call})", PRELUDE)
    if f.backbone_owns_dc:
        return Theorem(
            NAME,
            f"dcs_by_backbone({call})",
            PRELUDE,
            partial="the backbone's own hard data consistency is outside the model",
        )
    method = f.declared if f.has_declaration else f.default
    m = METHODS.get(str(method))
    midx = _ORDER.index(m) if m else len(_ORDER) - 1
    # The expected basis is the guard's for its declared source, else none.
    basis = f"dcs_bidx(dcs_guard_basis({source_ctor(f.sigma_source)}))" if m == "Guard" else "0"
    return Theorem(NAME, f"dcs_built({call}, {midx}, {basis})", PRELUDE)
