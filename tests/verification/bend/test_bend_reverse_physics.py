"""``resolve_reverse_physics`` matches the proven construct/reverse_physics model.

Modes come from the live ``VALID_REVERSE_MODES``; knob values from the live ``VALID_*``
sets plus absent values and misspellings. A seeded sample plus every one-knob-engaged
case runs through both sides; one planted mutant per refusal must disagree.
"""

from __future__ import annotations

import itertools
import random

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, cases_program, plant

from spectramr.infrastructure.physics import data_consistency as dcm
from spectramr.models.diffusion import reverse_physics as rp
from spectramr.models.diffusion import reverse_physics_constants as rpc
from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "reverse_physics" / "model.bend"

#: Which loop family each mode is in (stated here, and checked against the live sets).
MODE_CLASS = {
    "additive": "Additive",
    "replace_freeze": "Pinned",
    "replace_freeze_dc": "Unconstrainable",
    "replace_freeze_dc_t0": "Unconstrainable",
    "support_ordered_dc": "Support",
    "additive_normalized": "Hooked",
    "reveal_refine_dc": "Hooked",
    "single_call_dc": "Hooked",
}
#: Every live ``dc_method`` plus the disabled one, each classified for the model: the three
#: the checks name, and every other method as ``OtherDc`` (all of them are alike to the checks).
DC = {"hard": "Hard", "none": "NoDc", "noise_adaptive": "NoiseAdaptive", "soft": "OtherDc",
      "wiener_gain": "OtherDc", "whitened_guard": "OtherDc", "noise_adjusted": "OtherDc",
      "adaptive": "OtherDc", "kan_adaptive": "OtherDc", "target_aware_fsdc": "OtherDc"}  # fmt: skip
#: knob -> {value: Bend class}; ``None`` is the knob left absent. Every knob but the envelope
#: is Default (absent or its default), Engaged (another valid value) or Bad.
KNOBS = {
    "decay_envelope": {None: "EnvOff", "off": "EnvOff", "per_sample": "EnvLine",
                       "batch_pooled": "EnvLine", "per_sample_directional": "EnvRadial",
                       "per_sample_radial": "EnvRadial",
                       "batch_pooled_radial": "EnvRadial", "persample": "EnvBad", 1: "EnvBad"},
    "projection": {None: "Default", "none": "Default", "spirit": "Engaged",
                   "joint_tv": "Engaged", "SPIRIT": "Bad"},
    "dc_trust": {None: "Default", "measured": "Default", "fitted_decay": "Engaged",
                 "fitted": "Bad"},
    "support_radius": {None: "Default", 3: "Engaged", 0: "Bad", True: "Bad"},
    "reverse_dc": {None: "Default", "per_step": "Default", "unconstrained": "Engaged",
                   "free": "Bad"},
    "observed_input": {None: "Default", "state": "Default", "measurement": "Engaged",
                       "meas": "Bad"},
    "noise_order": {None: "Default", "before_bound": "Default", "after_bound": "Engaged",
                    "after": "Bad"},
}  # fmt: skip
OUTS = ["Ok", "BadValue", "RadiusUnread", "RadiusMissing", "RadiusBad", "ObservedUnread",
        "ObservedInert", "DcNoneConstrained", "UnconstrainedUnread", "UnconstrainedTrust",
        "HooksUnread", "PinnedReadsNoDc", "TrustNeedsNoiseAdaptive", "TrustNeedsEnvelope",
        "TrustNeedsLineEnvelope"]  # fmt: skip
CRASH = -1


def _cases() -> list[tuple]:
    """Every case with at most one knob away from absent, plus a seeded sample."""
    absent = dict.fromkeys(KNOBS)
    out = []
    for mode, dc in itertools.product(MODE_CLASS, DC):
        out.append((mode, dc, dict(absent)))
        for knob, values in KNOBS.items():
            out += [(mode, dc, {**absent, knob: v}) for v in values if v is not None]
    rng = random.Random(4100)
    for _ in range(3000):
        knobs = {k: rng.choice(list(v)) for k, v in KNOBS.items()}
        out.append((rng.choice(list(MODE_CLASS)), rng.choice(list(DC)), knobs))
    # Reach the trust checks: a hooked mode, noise_adaptive or not, every envelope.
    for dc, env in itertools.product(DC, KNOBS["decay_envelope"]):
        out.append(
            ("reveal_refine_dc", dc, {**absent, "dc_trust": "fitted_decay", "decay_envelope": env})
        )
    return out


CASES = _cases()


def python_side(case, resolve=rp.resolve_reverse_physics) -> int:
    mode, dc, knobs = case
    try:
        resolve(mode, dc, **knobs)
    except ValueError as err:  # a planted copy raises its own ReversePhysicsError class
        return OUTS.index(_CODES[err.code])
    except (KeyError, AttributeError):
        return CRASH
    return OUTS.index("Ok")


_CODES = {
    "bad_value": "BadValue", "radius_unread": "RadiusUnread", "radius_missing": "RadiusMissing",
    "radius_bad": "RadiusBad", "observed_unread": "ObservedUnread",
    "observed_inert": "ObservedInert", "dc_none_constrained": "DcNoneConstrained",
    "unconstrained_unread": "UnconstrainedUnread", "unconstrained_trust": "UnconstrainedTrust",
    "hooks_unread": "HooksUnread", "pinned_reads_no_dc": "PinnedReadsNoDc",
    "trust_needs_noise_adaptive": "TrustNeedsNoiseAdaptive",
    "trust_needs_envelope": "TrustNeedsEnvelope",
    "trust_needs_line_envelope": "TrustNeedsLineEnvelope",
}  # fmt: skip

_OUT = "def out(x: M.Out) -> U32:\n  match x:\n" + "".join(
    f"    case M.{n}{{}}:\n      {i}\n" for i, n in enumerate(OUTS)
)


def _call(case) -> str:
    mode, dc, knobs = case
    args = [MODE_CLASS[mode], DC[dc], *(KNOBS[k][knobs[k]] for k in KNOBS)]
    m, d, env, proj, trust, rad, rdc, obs, noise = (f"M.{a}{{}}" for a in args)
    return f"out(M.resolve({m}, {d}, {env}, {proj}, {trust}, {rad}, {rdc}, {obs}, {noise}))"


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [_call(c) for c in CASES]
    chunks = [cases_program(calls[i : i + 1500], defs=_OUT) for i in range(0, len(calls), 1500)]
    return bend_cases("reverse_physics", chunks, model=MODEL)


def check_dc_vocabulary(live: frozenset[str]) -> None:
    """The cases' ``dc_method`` set is exactly the live valid set plus the disabled method."""
    want = set(live) | {dcm.DISABLED_DC_METHOD}
    assert set(DC) == want, (
        f"classify {sorted(want - set(DC))} and drop {sorted(set(DC) - want)} in DC"
    )


def test_the_dc_vocabulary_is_the_live_one() -> None:
    check_dc_vocabulary(dcm.VALID_DC_METHODS)


def test_a_dc_method_added_in_python_turns_the_vocabulary_red(monkeypatch) -> None:
    grown = dcm.VALID_DC_METHODS | {"brand_new_dc"}
    monkeypatch.setattr(dcm, "VALID_DC_METHODS", grown)
    with pytest.raises(AssertionError, match="brand_new_dc"):
        check_dc_vocabulary(dcm.VALID_DC_METHODS)


def test_the_model_vocabulary_is_the_live_one() -> None:
    assert set(MODE_CLASS) == set(VALID_REVERSE_MODES)
    for mode, cls in MODE_CLASS.items():
        assert (mode in rpc.UNCONSTRAINABLE_REVERSE_MODES) == (cls == "Unconstrainable"), mode
        assert (mode in rpc.HOOKED_REVERSE_MODES) == (
            cls in ("Unconstrainable", "Support", "Hooked")
        )
        assert (mode == rpc.SUPPORT_ORDERED_REVERSE_MODE) == (cls == "Support"), mode
        assert (mode == rpc.HARD_PINNED_REVERSE_MODE) == (cls == "Pinned"), mode
    live = {
        "decay_envelope": rpc.VALID_DECAY_ENVELOPES, "projection": rpc.VALID_PROJECTIONS,
        "dc_trust": rpc.VALID_DC_TRUST, "reverse_dc": rpc.VALID_REVERSE_DC,
        "observed_input": rpc.VALID_OBSERVED_INPUT, "noise_order": rpc.VALID_NOISE_ORDERS,
    }  # fmt: skip
    for knob, valid in live.items():
        assert valid <= set(KNOBS[knob]), (knob, valid - set(KNOBS[knob]))
    assert set(_CODES.values()) == set(OUTS) - {"Ok"}


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side, range(len(OUTS)), "outcome")


MUTANTS = {
    "bad_value": ("    if not isinstance(value, str) or value not in valid:", "    if False:"),
    "hooks_unread": ("    if engaged and reverse_mode not in HOOKED_REVERSE_MODES:", "    if False:"),
    "radius_unread": ("        if value is not None:\n            raise ReversePhysicsError(",
                      "        if False:\n            raise ReversePhysicsError("),
    "radius_missing": ("    if value is None:\n        raise ReversePhysicsError(",
                       "    if False:\n        raise ReversePhysicsError("),
    "unconstrained_unread": ("        if reverse_mode not in UNCONSTRAINABLE_REVERSE_MODES:\n",
                             "        if False:\n"),
    "observed_unread": (
        '    if resolved.observed_input != "state" and reverse_mode not in UNCONSTRAINABLE_REVERSE_MODES:',
        "    if False:"),
    "observed_inert": ('        and dc_method == "hard"\n', "        and False\n"),
    "dc_none": ('    if dc_method == DISABLED_DC_METHOD and resolved.reverse_dc != "unconstrained":',
                "    if False:"),
    "pinned": ('    if reverse_mode == HARD_PINNED_REVERSE_MODE and dc_method != "hard":', "    if False:"),
    "pinned_admits_adaptive": (
        '    if reverse_mode == HARD_PINNED_REVERSE_MODE and dc_method != "hard":',
        '    if reverse_mode == HARD_PINNED_REVERSE_MODE and dc_method not in ("hard", "adaptive"):'),
    "trust_admits_noise_adjusted": (
        '        if dc_method != "noise_adaptive":',
        '        if dc_method not in ("noise_adaptive", "noise_adjusted"):'),
    "trust_dc": ('        if dc_method != "noise_adaptive":', "        if False:"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutation_is_caught(name: str, bend_side) -> None:
    mutant = plant(rp, *MUTANTS[name], "resolve_reverse_physics")
    assert [python_side(c, resolve=mutant) for c in CASES] != bend_side
