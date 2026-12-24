"""``bridge_seat_plan`` matches the proven seat model on every point of its finite fact space.

The inputs are five unit values (one unregistered), four Booleans and six backbone seat
facts, so all 5120 combinations are enumerated, impossible backbones included: the
decision is defined over the facts, not over today's backbone names. Each live
registered backbone's facts are asserted to sit in that space, and the generator's read
path (``network_seat_plan``) is held to the model over every live backbone, with each fact
read from the production set that owns it rather than from ``bridge_seat_facts``.
"""

from __future__ import annotations

import itertools
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.models.blocks import noise_unit_encoding
from spectramr.models.generators import bridge_seats
from spectramr.models.generators.bridge_seats import BackboneSeatFacts, SeatRefusedError

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "network_seat" / "model.bend"
UNITS = {"none": "UNone", "noise": "UNoise", "noise_log1p": "ULog1p", "noise_asinh": "UAsinh"}
UNKNOWN = "noise_log"
SEATS = ["noise", "noise_log1p", "noise_asinh", "log1p", "image_ifft"]
RULES = [
    "LogcBackbone",
    "UnknownUnits",
    "BentNotPure",
    "NoSigma",
    "TwoOwners",
    "LoaderLog",
    "NoBridge",
    "Solver",
    "RawReader",
    "ScorePrior",
    "BentBackbone",
    "LogcLoader",
]
FACTS = ["unet", "solver", "reads_raw", "score_prior", "kspace_features", "log_compress_host"]
REFUSED = 99
BOOLS = (False, True)
CASES = list(itertools.product([*UNITS, UNKNOWN], BOOLS, BOOLS, BOOLS, BOOLS, *[BOOLS] * 6))


def _encoded(decide) -> list[int]:
    try:
        seats = decide()
    except SeatRefusedError as exc:
        return [REFUSED, *(RULES.index(r) for r in exc.rules)]
    return [SEATS.index(s) if s in SEATS else -1 for s in seats]


def _python_side(case, plan=bridge_seats.bridge_seat_plan) -> list[int]:
    units, pure, lc, ld, sigma, *facts = case
    backbone = BackboneSeatFacts("b", **dict(zip(FACTS, facts, strict=True)))
    return _encoded(lambda: plan(units, pure, lc, ld, sigma, backbone, sigma_source="s"))


_b = bend_bool


def _call(case) -> str:
    units, pure, lc, ld, sigma, *facts = case
    backbone = "M.Backbone{" + ", ".join(_b(f) for f in facts) + "}"
    u = f"M.{UNITS.get(units, 'UUnknown')}{{}}"
    return f"out(M.decide({u}, {_b(pure)}, {_b(lc)}, {_b(ld)}, {_b(sigma)}, {backbone}))"


def _bend_program(cases) -> str:
    seat = "".join(
        f"    case M.{c}{{}}:\n      {i}\n"
        for i, c in enumerate(["SNoise", "SNoiseLog1p", "SNoiseAsinh", "SLog1p", "SImage"])
    )
    rule = "".join(f"    case M.{r}{{}}:\n      {i}\n" for i, r in enumerate(RULES))
    defs = (
        f"def seat(s: M.Seat) -> U32:\n  match s:\n{seat}\n"
        f"def rule(r: M.Rule) -> U32:\n  match r:\n{rule}\n"
        "def seats(xs: +List<M.Seat>) -> +List<U32>:\n  match xs:\n    case Nil{}:\n      []\n"
        "    case Con{+h, +t}:\n      seat(h) <> seats(t)\n\n"
        "def rules(xs: +List<M.Rule>) -> +List<U32>:\n  match xs:\n    case Nil{}:\n      []\n"
        "    case Con{+h, +t}:\n      rule(h) <> rules(t)\n\n"
        "def out(p: M.Plan) -> +List<U32>:\n  match p:\n    case M.Seats{+ss}:\n      seats(ss)\n"
        f"    case M.Refused{{+rs}}:\n      {REFUSED} <> rules(rs)\n"
    )
    return cases_program(map(_call, cases), defs=defs, returns="List<+List<U32>>")


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[list[int]]:
    # One literal of all 5120 calls can overflow the evaluator's stack; 512 per run does not.
    chunks = (_bend_program(CASES[i : i + 512]) for i in range(0, len(CASES), 512))
    return bend_cases("network_seat", chunks, model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def check_units_vocabulary() -> None:
    """The cases' registered units are exactly the live ``NETWORK_KSPACE_UNITS``."""
    live = set(noise_unit_encoding.NETWORK_KSPACE_UNITS)
    assert set(UNITS) == live, f"classify {sorted(live - set(UNITS))}, drop {sorted(set(UNITS) - live)}"


def test_the_units_vocabulary_is_the_live_one() -> None:
    check_units_vocabulary()


def test_a_unit_added_in_python_turns_the_vocabulary_and_the_differential_red(
    monkeypatch, bend_side
) -> None:
    monkeypatch.setitem(noise_unit_encoding.NETWORK_KSPACE_UNITS, "brand_new", None)
    with pytest.raises(AssertionError, match="brand_new"):
        check_units_vocabulary()
    # The model reads an unregistered unit as refused; the grown registry now admits it.
    case = (UNKNOWN, False, False, False, True, *[False] * 6)
    grown = ("brand_new", *case[1:])
    assert _python_side(grown) != bend_side[CASES.index(case)]


def test_cases_cover_every_route_with_both_outcomes(bend_side) -> None:
    refused = Counter(r for out in bend_side if out[:1] == [REFUSED] for r in out[1:])
    opened = Counter(tuple(out) for out in bend_side if out[:1] != [REFUSED])
    assert set(refused) == set(range(len(RULES))), refused
    assert {s for plan in opened for s in plan} == set(range(len(SEATS))), opened
    assert () in opened and (SEATS.index("image_ifft"),) in opened


def test_the_live_backbones_take_every_fact_both_ways() -> None:
    """An emptied or renamed production set leaves a fact constant over the registry."""
    from spectramr.models.generators.backbone_builders import registered_backbone_names
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
        bridge_seat_facts,
    )

    live = [bridge_seat_facts(n) for n in {*registered_backbone_names(), "unet", "complex_unet"}]
    for fact in FACTS:
        assert {getattr(f, fact) for f in live} == {False, True}, fact


def _live_facts() -> dict[str, tuple[bool, ...]]:
    """Each live backbone's seat facts in ``FACTS`` order, each read from its owning set."""
    from spectramr.models.generators.backbone_builders import registered_backbone_names
    from spectramr.models.generators.backbone_capabilities import (
        backbone_capabilities,
        score_prior_backbones,
    )
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    raw = KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES
    out = {}
    for name in sorted({*registered_backbone_names(), "unet", "complex_unet"}):
        caps = backbone_capabilities(name)
        out[name] = (
            name == "unet",  # PureKSpaceUNet, built without the bridge
            name == "classical_sense",  # the solver
            name in raw or (caps is not None and caps.reads_measurement),
            name in score_prior_backbones(),
            name in bridge_seats.COMPRESSING_UNIT_BACKBONES,
            name == "complex_unet",  # the only network_log_compress host
        )
    return out


def test_the_generator_read_path_matches_the_proven_model(bend_side) -> None:
    """``network_seat_plan`` over every live backbone, unit, boundary and sigma source."""
    from spectramr.config.schemas.child_node import DEFAULT_BACKBONE_TYPE
    from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE
    from spectramr.infrastructure.physics.coil_basis import NOISE_SIGMA_SOURCES
    from spectramr.models.blocks.noise_unit_encoding import SIGMA_SOURCES
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
        network_seat_plan,
    )

    decided = dict(zip(CASES, bend_side, strict=True))
    facts = _live_facts()
    sources = [*sorted(NOISE_SIGMA_SOURCES), "unregistered_source"]
    bad = []
    for name, fact in facts.items():
        for units, pure, lc, ld, source in itertools.product(
            [*UNITS, UNKNOWN], BOOLS, BOOLS, BOOLS, sources
        ):
            kw = {
                "backbone": {"type": name},
                "network_kspace_units": units,
                "force_pure_kspace": pure,
                "network_log_compress": lc,
                "kspace_log_scaled": ld,
                "dc_noise_sigma_source": source,
            }
            want = decided[(units, pure, lc, ld, source in SIGMA_SOURCES, *fact)]
            got = _encoded(lambda kw=kw: network_seat_plan(kw))
            if got != want:
                bad.append((kw, got, want))
            elif got[:1] != [REFUSED]:
                plan = network_seat_plan(kw)
                # The plan accessors the generator branches on name the declared seat.
                assert bridge_seats.noise_seat(plan) == units, kw
                assert bridge_seats.needs_noise_sigma(plan) == (units != "none"), kw
    assert not bad, bad[:5]
    # Nothing declared: the defaults the read path assumes, on the default backbone.
    default = facts[DEFAULT_BACKBONE_TYPE]
    sigma = DEFAULT_DC_NOISE_SIGMA_SOURCE in SIGMA_SOURCES
    assert _encoded(lambda: network_seat_plan({})) == decided[
        ("none", False, False, False, sigma, *default)
    ]


# One Python mutant per route: each rewrites bridge_seats.py once and must disagree.
_PY_MUTANTS: dict[str, tuple[str, str]] = {
    "log_compress_on_any_backbone": ("and not (pure and b.log_compress_host)", "and False"),
    "log_compressed_twice": ("if log_compress and loader_log:", "if False:"),
    "unknown_units_read_as_none": ("units not in NETWORK_KSPACE_UNITS:", "units == 'x':"),
    "bent_modulus_in_image_domain": (
        '("BentNotPure", bent and not pure)',
        '("BentNotPure", False)',
    ),
    "units_without_sigma": ('("NoSigma", not sigma)', '("NoSigma", False)'),
    "units_and_log_compress": ('("TwoOwners", log_compress)', '("TwoOwners", False)'),
    "units_on_loader_log": ('("LoaderLog", loader_log)', '("LoaderLog", False)'),
    "units_without_a_bridge": ('("NoBridge", b.unet and pure)', '("NoBridge", False)'),
    "units_on_a_solver": ('("Solver", b.solver)', '("Solver", False)'),
    "units_on_a_raw_reader": ('("RawReader", b.reads_raw)', '("RawReader", False)'),
    "units_on_a_score_prior": ('("ScorePrior", b.score_prior)', '("ScorePrior", False)'),
    "bent_modulus_on_a_token_backbone": (
        '("BentBackbone", bent and not b.kspace_features)',
        '("BentBackbone", False)',
    ),
    "image_seat_dropped": ("SEAT_IMAGE if not pure else inner", "inner"),
    "log1p_seat_dropped": ("SEAT_LOG1P if log_compress else None", "None"),
    "unit_seat_dropped": ('(units if units != "none" else None,', "(None,"),
}


def _mutant(old: str, new: str):
    src = Path(bridge_seats.__file__).read_text()
    assert src.count(old) == 1, f"the mutant no longer applies once: {old!r}"
    mod = types.ModuleType("bridge_seats_mutant")
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, new), mod.__name__, "exec"), mod.__dict__)
    finally:
        del sys.modules[mod.__name__]
    return mod


@pytest.mark.parametrize("name", sorted(_PY_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side) -> None:
    mod = _mutant(*_PY_MUTANTS[name])
    plan = mod.bridge_seat_plan

    def run(case):
        try:
            return _python_side(case, plan=plan)
        except mod.SeatRefusedError as exc:
            return [REFUSED, *(RULES.index(r) for r in exc.rules)]

    assert [run(c) for c in CASES] != bend_side
