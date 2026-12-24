"""Cases, the Python observation and the Bend program for the checkpoint load guards.

Each production guard runs on a synthetic state dict and a stub that carries only the
attributes it reads, over every marker state (absent, one equal to the build's value, one
different, several) crossed with every declaration state of ``legacy_checkpoint_markers``
(none, another fact only, this fact equal to the build's, this fact different), against the
build's values (read from the live tables where they exist). The verdict is read off the
call: it returns (Load) or raises, and the message names the refusal. A load under a
declaration must also leave the expected marker in the state dict, so strict loading passes.
The Bend model decides over the *relation* of each marker and declaration to the build; the
numbers and strings are compared here.
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from spectramr.models.blocks.noise_unit_encoding import NETWORK_KSPACE_UNITS
from spectramr.models.blocks.timestep_embedding import VALID_TIMESTEP_SCALES
from spectramr.models.generators import kspace_geometry_stamp as gs
from spectramr.models.generators import kspace_horizon_stamp as hz
from spectramr.models.generators.kspace_cold_diffusion import checkpoint_guards as cg
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _T_SCALE_MARKER_PREFIX,
    KSPACE_GENERATOR_ARCH_VERSION_KEY,
    NETWORK_UNITS_MARKER_PREFIX,
    OUTPUT_RESIDUAL_INPUT_KEY,
    OUTPUT_RESIDUAL_NONE_KEY,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
    ARCH_VERSION,
    GEOMETRY_RULE,
    NETWORK_UNITS,
    OUTPUT_RESIDUAL,
    TIMESTEP_SCALE,
)
from spectramr.models.generators.kspace_legacy_declaration import LEGACY_MARKERS_ATTR

WHY = ["KArch", "KPredates", "KResidual", "KBoth", "KUnits", "KScale", "KScaleMany",
       "KLegacyRecord", "KNoEvidence", "KOtherLadder", "KRule", "KUnmarkedArch",
       "KUnmarkedResidual", "KUnmarkedUnits", "KUnmarkedScale", "KUnmarkedRule"]  # fmt: skip
B = (True, False)
PREFIXES = ("", "module.")
DECLS = ("NoDecl", "OtherDecl", "DeclEq", "DeclNe")
#: A phrase of each refusal message; the unmarked messages come first, they quote the others.
MESSAGES = {
    "carries no arch_version marker": "KUnmarkedArch",
    "carries no output_residual marker": "KUnmarkedResidual",
    "carries no network_kspace_units marker": "KUnmarkedUnits",
    "carries no timestep_embedding_scale marker": "KUnmarkedScale",
    "carries no geometry_rule marker": "KUnmarkedRule",
    "predates output_residual": "KPredates",
    "carries both output_residual markers": "KBoth",
    "was trained with output_residual": "KResidual",
    "more than one timestep-scale": "KScaleMany",
    "was trained with timestep_embedding_scale": "KScale",
    "was trained with network_kspace_units": "KUnits",
    "asserts the checkpoint's ladder": "KLegacyRecord",
    "stamp and no run record": "KNoEvidence",
    "was trained on a T=": "KOtherLadder",
    "architecture v": "KArch",
    "pe_gap geometry plane": "KRule",
}  # fmt: skip
#: For each fact, a declaration of some other fact: it must never stand in for this one.
OTHER = {
    ARCH_VERSION: {GEOMETRY_RULE: "column"},
    OUTPUT_RESIDUAL: {NETWORK_UNITS: "none"},
    NETWORK_UNITS: {TIMESTEP_SCALE: "unit_interval"},
    TIMESTEP_SCALE: {OUTPUT_RESIDUAL: "none"},
    GEOMETRY_RULE: {ARCH_VERSION: 1},
}


def declaration(fact: str, state: str, equal: Any, unlike: Any) -> dict:
    """The ``legacy_checkpoint_markers`` mapping a declaration state stands for."""
    return {
        "NoDecl": {},
        "OtherDecl": OTHER[fact],
        "DeclEq": {fact: equal},
        "DeclNe": {fact: unlike},
    }[state]


def stub(markers: dict, **attrs: Any) -> SimpleNamespace:
    return SimpleNamespace(**{LEGACY_MARKERS_ATTR: markers}, **attrs)


def verdict(
    call, state: dict | None = None, key: str | None = None, built: Any = None, wrote=()
) -> int:
    """0 when the guard returns; else 1 + the index of the refusal it names.

    A load that should have put a marker into the state dict and did not reads 97; the
    horizon guard rewrites its stamp on a load, and another stamp surviving reads 98.
    """
    try:
        call()
    except Exception as err:  # a mutant that crashes disagrees too
        msg = str(err)
        for phrase, why in MESSAGES.items():
            if phrase in msg:
                return 1 + WHY.index(why)
        return 99
    if state is not None and key is not None and int(state[key]) != built:
        return 98
    if state is not None and not all(k in state for k in wrote):
        return 97
    return 0


def rel(marker: Any, built: Any) -> str:
    return "NoMark" if marker is None else "AtBuild" if marker == built else "OffBuild"


@contextmanager
def constant(fn, name: str, value: Any):
    """Set a module constant a guard reads, in the namespace that guard runs in."""
    space = fn.__globals__
    old = space[name]
    space[name] = value
    try:
        yield
    finally:
        space[name] = old


def arch_cases():
    return list(itertools.product((1, 2, 3), (None, 1, 2, 3), PREFIXES, DECLS))


def arch_obs(case, fn=cg._refuse_other_arch_version) -> int:
    built, marker, prefix, decl = case
    state = (
        {} if marker is None else {prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY: torch.tensor(marker)}
    )
    me = stub(declaration(ARCH_VERSION, decl, built, built % 3 + 1))
    key = prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY
    with constant(fn, "KSPACE_GENERATOR_ARCH_VERSION", built):
        return verdict(lambda: fn(me, nn.Module(), state, prefix), state, wrote=(key,))


def arch_facts(case) -> tuple:
    built, marker, _, decl = case
    return ("arch", rel(marker, built), decl)


def residual_cases():
    return [
        (*f, b, d) for f in itertools.product(B, B, B) for b in ("input", "none") for d in DECLS
    ]


def residual_obs(case, fn=cg._refuse_other_output_residual) -> int:
    has_input, has_none, marked, built, decl = case
    prefix = "module."
    state = {}
    if has_input:
        state[prefix + OUTPUT_RESIDUAL_INPUT_KEY] = torch.ones(1)
    if has_none:
        state[prefix + OUTPUT_RESIDUAL_NONE_KEY] = torch.ones(1)
    unlike = "none" if built == "input" else "input"
    me = stub(
        declaration(OUTPUT_RESIDUAL, decl, built, unlike),
        _residual_owner_marked=marked,
        output_residual=built,
    )
    keys = (prefix + (OUTPUT_RESIDUAL_INPUT_KEY if built == "input" else OUTPUT_RESIDUAL_NONE_KEY),)
    return verdict(lambda: fn(me, nn.Module(), state, prefix), state, wrote=keys)


def residual_facts(case) -> tuple:
    return ("residual", *case[:3], case[3] == "input", case[4])


def _stt(markers: list[str], built: str) -> str:
    if len(markers) > 1:
        return "Many"
    return "NoMarker" if not markers else "OneEq" if markers[0] == built else "OneNe"


def units_cases():
    names = sorted(NETWORK_KSPACE_UNITS)
    out = []
    for built in names:
        other = next(n for n in names if n != built)
        for markers in ([], [built], [other], [built, other], ["zz_unit.weight"]):
            out.extend((built, tuple(markers), d) for d in DECLS)
    return out


def units_obs(case, fn=cg._refuse_other_network_units) -> int:
    built, markers, decl = case
    state = {NETWORK_UNITS_MARKER_PREFIX + m: torch.ones(1) for m in markers}
    plan = () if built == "none" else (built,)
    unlike = next(n for n in sorted(NETWORK_KSPACE_UNITS) if n != built)
    me = stub(
        declaration(NETWORK_UNITS, decl, built, unlike), seat_plan=plan, network_kspace_units=built
    )
    return verdict(
        lambda: fn(me, nn.Module(), state, ""), state, wrote=(NETWORK_UNITS_MARKER_PREFIX + built,)
    )


def units_facts(case) -> tuple:
    built, markers, decl = case
    real = [m for m in markers if "." not in m]  # a dotted key is a parameter, not a marker
    return ("units", _stt(real, built), decl)


def scale_cases():
    scales = sorted(VALID_TIMESTEP_SCALES)
    out = []
    for built in scales:
        other = next(n for n in scales if n != built)
        for markers in ([], [built], [other], [built, other], [f"{other}.weight"]):
            out.extend((built, tuple(markers), d) for d in DECLS)
    return out


def scale_obs(case, fn=cg._refuse_mismatched_timestep_scale) -> int:
    built, markers, decl = case
    state = {_T_SCALE_MARKER_PREFIX + m: torch.ones(1) for m in markers}
    unlike = next(n for n in sorted(VALID_TIMESTEP_SCALES) if n != built)
    me = stub(declaration(TIMESTEP_SCALE, decl, built, unlike), _timestep_embedding_scale=built)
    return verdict(
        lambda: fn(me, nn.Module(), state, ""), state, wrote=(_T_SCALE_MARKER_PREFIX + built,)
    )


def scale_facts(case) -> tuple:
    built, markers, decl = case
    real = [m for m in markers if "." not in m]  # a dotted key is a parameter, not a marker
    return ("scale", _stt(real, built), decl)


LADDERS = (None, 29, 35)


def horizon_cases():
    return list(itertools.product((29, 35), LADDERS, LADDERS, LADDERS, B, B))


def horizon_obs(case, fn=hz._refuse_other_horizon) -> int:
    built, found, legacy, recorded, resume, allow = case
    module = nn.Module()
    module._horizon_timesteps = built
    module._legacy_checkpoint_timesteps = legacy
    module._cross_horizon_weights = "allow" if allow else "refuse"
    state = {} if found is None else {hz.HORIZON_KEY: torch.tensor(found)}
    scope = nullcontext()
    if recorded is not None or resume:
        scope = hz.horizon_load_scope(recorded, "run_record.json", resume=resume)
    with scope:
        return verdict(lambda: fn(module, state, ""), state, hz.HORIZON_KEY, built)


def horizon_facts(case) -> tuple:
    built, found, legacy, recorded, resume, allow = case
    lr = legacy is not None and legacy == recorded
    return (
        "horizon",
        rel(found, built),
        rel(legacy, built),
        rel(recorded, built),
        lr,
        resume,
        allow,
    )


def rule_cases():
    return list(itertools.product((None, 1, 2, 3), (1, 2, 3), ("family", "column"), DECLS))


def rule_obs(case, fn=gs._refuse_other_rule) -> int:
    saved, built, setting, decl = case
    module = nn.Module()
    module._pe_gap_rule, module._pe_gap_rule_setting = built, setting
    names = {v: k for k, v in gs.GEOMETRY_RULE_VALUES.items()}
    unlike = names[built % 3 + 1]
    setattr(module, LEGACY_MARKERS_ATTR, declaration(GEOMETRY_RULE, decl, names[built], unlike))
    state = {} if saved is None else {gs.GEOMETRY_RULE_KEY: torch.tensor(saved)}
    return verdict(lambda: fn(module, state, ""), state, wrote=(gs.GEOMETRY_RULE_KEY,))


def rule_facts(case) -> tuple:
    saved, built, _, decl = case
    return ("rule", rel(saved, built), decl)


GUARDS = {
    "arch": (arch_cases, arch_obs, arch_facts),
    "residual": (residual_cases, residual_obs, residual_facts),
    "units": (units_cases, units_obs, units_facts),
    "scale": (scale_cases, scale_obs, scale_facts),
    "horizon": (horizon_cases, horizon_obs, horizon_facts),
    "rule": (rule_cases, rule_obs, rule_facts),
}


def b(x: bool) -> str:
    return "True{}" if x else "False{}"


def call(facts: tuple) -> str:
    name, *a = facts
    args = [b(x) if isinstance(x, bool) else f"M.{x}{{}}" for x in a]
    return f"code(M.{name}({', '.join(args)}))"


DEFS = (
    "def why(k: M.Why) -> U32:\n  match k:\n"
    + "".join(f"    case M.{w}{{}}:\n      {i + 1}\n" for i, w in enumerate(WHY))
    + "\ndef code(v: M.V) -> U32:\n  match v:\n    case M.Load{}:\n      0\n"
    "    case M.Refuse{+k}:\n      why(k)\n\n"
)
