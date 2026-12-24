"""Time and contrast routing match ``construct/time_conditioning`` (the ladder: ``_ladder``).

Every registered and chain backbone, its declared capabilities read from production,
against ``backbone_reads_timestep``, ``_conditioning_defects``,
``contrast_conditioning_mode`` and ``contrast_index_route``.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool, caught

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators import backbone_capabilities as bc
from spectramr.models.generators.backbone_builders import registered_backbone_names
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals import conditioning

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "time_conditioning" / "model.bend"
NAMES = sorted(registered_backbone_names())
TIME = ["Delivered", "Withheld", "RungBlind"]
CONTRAST = ["Off", "Embeds", "Ignored", "TooFew", "ChainBlind", "NoIndex", "StrayIndex"]
COUNTS = {0: "NoContrast", 1: "OneContrast", 2: "Contrasts", 3: "Contrasts"}


def python_time(name: str) -> int:
    if any("rungs apart" in d for d in conditioning._conditioning_defects(name, {})):
        return TIME.index("RungBlind")
    return TIME.index("Delivered" if bc.backbone_reads_timestep(name) else "Withheld")


def python_contrast(case, mode_fn=None, route_fn=None) -> int:
    name, n, has = case
    mode_fn = mode_fn or conditioning.contrast_conditioning_mode
    route_fn = route_fn or conditioning.contrast_index_route
    defects = conditioning._conditioning_defects(name, {"num_contrasts": n})
    if any("at least two contrasts" in d for d in defects):
        return CONTRAST.index("TooFew")
    if any("ignores the contrast embedding" in d for d in defects):
        return CONTRAST.index("ChainBlind")
    mode = mode_fn(name, n)
    try:
        route = route_fn(mode, has, n)
    except ConfigurationError as exc:
        return CONTRAST.index("NoIndex" if "no contrast_idx" in str(exc) else "StrayIndex")
    if route == "embed":
        return CONTRAST.index("Embeds")
    return CONTRAST.index("Ignored" if mode == "ignored_by_backbone" else "Off")


def _facts(name: str):
    caps = bc.declared_capabilities(name)
    assert caps is not None, name
    return caps


TIME_CASES = NAMES
# Contrast routing is judged only where the time route admits the backbone.
CONTRAST_CASES = [
    (name, n, has)
    for name, n, has in itertools.product(NAMES, COUNTS, [False, True])
    if bc.backbone_reads_timestep(name) or _facts(name).reads_mask
]


def _time_call(name: str) -> str:
    caps = _facts(name)
    return f"tcode(M.time_route({bend_bool(caps.reads_timestep)}, {bend_bool(caps.reads_mask)}))"


def _contrast_call(case) -> str:
    name, n, has = case
    caps = _facts(name)
    chain = caps.refuses_ignored_contrast
    return (
        f"ccode(M.contrast_route(M.{COUNTS[n]}{{}}, {bend_bool(caps.reads_contrast)}, "
        f"{bend_bool(chain)}, {bend_bool(has)}))"
    )


DEFS = (
    "def tcode(r: M.TRoute) -> U32:\n  match r:\n"
    + "".join(f"    case M.{c}{{}}:\n      {i}\n" for i, c in enumerate(TIME))
    + "\ndef ccode(r: M.CRoute) -> U32:\n  match r:\n"
    + "".join(f"    case M.{c}{{}}:\n      {i}\n" for i, c in enumerate(CONTRAST))
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> tuple[list[int], list[int]]:
    calls = [_time_call(n) for n in TIME_CASES] + [_contrast_call(c) for c in CONTRAST_CASES]
    chunks = [calls[i : i + 200] for i in range(0, len(calls), 200)]
    program = (
        "import Base\nimport ./model.bend as M\n\n"
        + DEFS
        + "".join(
            f"\ndef part{k}() -> List<U32>:\n  [" + ", ".join(chunk) + "]\n"
            for k, chunk in enumerate(chunks)
        )
        + "\ndef main() -> List<List<U32>>:\n  ["
        + ", ".join(f"part{k}()" for k in range(len(chunks)))
        + "]\n"
    )
    out = [x for part in bend_cases("time_conditioning", program, model=MODEL) for x in part]
    return out[: len(TIME_CASES)], out[len(TIME_CASES) :]


def test_time_routing_matches_the_proven_model(bend_side) -> None:
    assert_agrees(TIME_CASES, python_time, bend_side[0])
    assert_covers(bend_side[0], range(len(TIME)), "time route")


def test_contrast_routing_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CONTRAST_CASES, python_contrast, bend_side[1])
    assert_covers(bend_side[1], range(len(CONTRAST)), "contrast route")


def _wrap_route(when, result):
    def route(mode, has, n):
        return result if when(mode, has) else conditioning.contrast_index_route(mode, has, n)

    return route


CONTRAST_MUTANTS = {
    "Off": {"route_fn": _wrap_route(lambda m, h: m == "off" and not h, "embed")},
    "StrayIndex": {"route_fn": _wrap_route(lambda m, h: m == "off" and h, "none")},
    "Embeds": {"route_fn": _wrap_route(lambda m, h: m == "embedding" and h, "none")},
    "NoIndex": {"route_fn": _wrap_route(lambda m, h: m == "embedding" and not h, "none")},
    "Ignored": {"mode_fn": lambda b, n: "embedding" if conditioning.contrast_conditioning_mode(b, n)
                == "ignored_by_backbone" else conditioning.contrast_conditioning_mode(b, n)},
}  # fmt: skip


@pytest.mark.parametrize("route", sorted(CONTRAST_MUTANTS))
def test_planted_contrast_mutant_is_caught(route, bend_side) -> None:
    kw = CONTRAST_MUTANTS[route]
    assert caught(python_contrast, zip(CONTRAST_CASES, bend_side[1], strict=True), **kw)


_MODE = conditioning.contrast_conditioning_mode


def _single_contrast_admitted(b, n):
    return _MODE(b, 2) if n == 1 else _MODE(b, n)


def test_planted_single_contrast_admitted_is_caught(bend_side, monkeypatch) -> None:  # TooFew
    calls = []

    def mode(b, n):
        calls.append((b, n))
        return _single_contrast_admitted(b, n)

    monkeypatch.setattr(conditioning, "contrast_conditioning_mode", mode)
    assert caught(python_contrast, zip(CONTRAST_CASES, bend_side[1], strict=True), mode_fn=mode)
    assert calls, "the planted mode lookup was never reached"


def test_planted_chain_refusal_dropped_is_caught(bend_side, monkeypatch) -> None:  # ChainBlind
    seen = []

    def mutant(n):
        seen.append(n)
        return replace(bc.declared_capabilities(n), refuses_ignored_contrast=False)

    monkeypatch.setattr(conditioning, "declared_capabilities", mutant)
    assert caught(python_contrast, zip(CONTRAST_CASES, bend_side[1], strict=True))
    assert seen, "the planted capability lookup was never reached"


def test_planted_chain_records_dropped_is_caught(bend_side, monkeypatch) -> None:  # Delivered
    real = bc.declared_capabilities
    monkeypatch.setattr(bc, "declared_capabilities", lambda n: replace(real(n), reads_timestep=False))
    assert caught(python_time, zip(TIME_CASES, bend_side[0], strict=True))


def test_planted_mask_read_as_time_is_caught(bend_side, monkeypatch) -> None:  # Withheld
    real = bc.backbone_reads_timestep

    def mutant(name: str) -> bool:
        return real(name) or _facts(name).reads_mask

    monkeypatch.setattr(bc, "backbone_reads_timestep", mutant)
    monkeypatch.setattr(conditioning, "backbone_reads_timestep", mutant)
    assert caught(python_time, zip(TIME_CASES, bend_side[0], strict=True))


def test_planted_rung_check_dropped_is_caught(bend_side, monkeypatch) -> None:  # RungBlind
    real = bc.declared_capabilities
    seen = []

    def mutant(n):
        seen.append(n)
        return replace(real(n), reads_mask=True)

    monkeypatch.setattr(conditioning, "declared_capabilities", mutant)
    assert caught(python_time, zip(TIME_CASES, bend_side[0], strict=True))
    assert seen, "the planted capability lookup was never reached"
