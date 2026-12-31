"""Sampling names build one family on both mask paths, as ``dispatch/mask_family_resolution`` decides.

Every name ``SamplingPatternRegistry.list_accepted()`` returns, every ``MaskType`` value and
a few unknown names go through ``KSpaceMaskGenerator._get_accelerator`` (resolve, then the
public ``create_kspace_accelerator``) and ``KSpaceMaskGenerator.generate_mask``; the Bend
model decides the same names from facts read off the live tables and the factory.
"""

from __future__ import annotations

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool

from spectramr.infrastructure.physics.sampling import (
    MaskType,
    create_kspace_accelerator,
    family_required_kwargs,
)
from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry as S
from spectramr.infrastructure.training.utils import kspace_masks
from spectramr.infrastructure.training.utils.kspace_masks import KSpaceMaskGenerator

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "mask_family_resolution" / "model.bend"
KINDS = ["Refused", "AccelOnly", "StaticOnly", "Both", "Split"]
T = 4
#: Names no surface accepts; asserted unknown below, so a later registration is noticed.
UNKNOWN = ("cartesian_1d", "vd_poisson", "uniform_random", "golden")
NAMES = sorted({*S.list_accepted(), *(m.value for m in MaskType), *UNKNOWN})
NAME_ID = {n: i for i, n in enumerate(NAMES)}
#: The planted table: ``gaussian`` re-aimed at another family names two families.
TWO_FAMILIES = {"gaussian": "variable_density"}


#: What a family refuses to be built without (a mask file, read only at the draw): the subject
#: here is the name, so both sides declare it.
NEEDS = {n: dict.fromkeys(family_required_kwargs(n), "mask.npy") for n in S.list_canonical()}


def _cls(name: str) -> str:
    built = create_kspace_accelerator(name, num_timesteps=T, **NEEDS[name])
    return type(built.accelerator).__qualname__


CLASSES = sorted({_cls(c) for c in S.list_canonical()})
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}


def _accel(name: str) -> str | None:
    """The class the accelerator path builds for ``name``, or None when it refuses."""
    try:
        acc = KSpaceMaskGenerator(num_timesteps=T, pattern_overrides=NEEDS)._get_accelerator(name)
    except (ValueError, KeyError):
        return None
    return type(acc.accelerator).__qualname__


def _static(name: str) -> str | None:
    """The MaskType value the static path renders ``name`` as, or None when it refuses."""
    seen: list[str] = []

    def record(self, mask_type, shape, **kw):
        seen.append(MaskType(mask_type).value)
        raise LookupError

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kspace_masks.MaskGenerator, "generate_mask", record)
        try:
            KSpaceMaskGenerator(num_timesteps=T).generate_mask((1, 8, 8), pattern=name)
        except LookupError:
            return seen[0]
        except ValueError:
            return None
    raise AssertionError(f"generate_mask({name!r}) neither rendered nor refused")


def python_family(name: str) -> tuple[int, int, int]:
    """``(kind, class id, mask id)`` from the two production paths."""
    a, s = _accel(name), _static(name)
    c, m = CLASS_ID.get(a, 0) if a else 0, NAME_ID[s] if s else 0
    if a is None:
        return (KINDS.index("StaticOnly" if s else "Refused"), 0, m)
    if s is None:
        return (KINDS.index("AccelOnly"), c, 0)
    return (KINDS.index("Both" if _static(S.resolve(name)) == s else "Split"), c, m)


def _facts(name: str) -> str:
    """The model's arguments for ``name``, read from the live tables and the factory."""
    canon, masks = set(S.list_canonical()), {m.value for m in MaskType}
    target = S.ALIASES.get(name)

    def some(v: int | None) -> str:
        return "None{}" if v is None else f"Some{{{v}}}"

    def cls(n: str | None) -> str:
        return some(CLASS_ID[_cls(n)] if n in canon else None)

    def twin(n: str | None) -> str:
        member = kspace_masks.ACCELERATOR_TO_MASK_TYPE.get(n) if n else None
        return some(NAME_ID[member.value] if member else None)

    return ", ".join(
        [
            str(NAME_ID[name]),
            bend_bool(name in masks),
            bend_bool(target in masks),
            cls(name),
            some(NAME_ID[target] if target else None),
            cls(target),
            twin(name),
            twin(target),
        ]
    )


DEFS = (
    "def enc(o: M.Out) -> U32:\n  match o:\n"
    "    case M.Refused{}:\n      0\n"
    "    case M.AccelOnly{c}:\n      (1000000 + c * 1000 : U32)\n"
    "    case M.StaticOnly{m}:\n      (2000000 + m : U32)\n"
    "    case M.Both{c, m}:\n      (3000000 + c * 1000 + m : U32)\n"
    "    case M.Split{c, m}:\n      (4000000 + c * 1000 + m : U32)\n"
)


def _decode(v: int) -> tuple[int, int, int]:
    return (v // 1000000, v // 1000 % 1000, v % 1000)


@pytest.fixture(scope="module")
def sides(bend_cases) -> dict[str, list]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(S, "ALIASES", {**S.ALIASES, **TWO_FAMILIES})
        planted_facts = [_facts(n) for n in TWO_FAMILIES]
        planted_python = [python_family(n) for n in TWO_FAMILIES]
    calls = [f"enc(M.family({_facts(n)}))" for n in NAMES]
    calls += [f"enc(M.family({f}))" for f in planted_facts]
    program = (
        "import Base\nimport ./model.bend as M\n\n" + DEFS
        + "\ndef main() -> List<U32>:\n  [" + ", ".join(calls) + "]\n"
    )  # fmt: skip
    out = [_decode(v) for v in bend_cases("mask_family", program, model=MODEL)]
    return {
        "live": out[: len(NAMES)],
        "planted": out[len(NAMES) :],
        "planted_python": planted_python,
    }


def test_unknown_names_are_unknown() -> None:
    accepted = {*S.list_accepted(), *(m.value for m in MaskType)}
    assert not set(UNKNOWN) & accepted


def test_both_paths_match_the_proven_model(sides) -> None:
    assert_agrees(NAMES, python_family, sides["live"])
    assert_covers([k for k, _, _ in sides["live"]], range(4), "family route")


def test_no_live_name_names_two_families(sides) -> None:
    split = [n for n, (k, _, _) in zip(NAMES, sides["live"], strict=True) if KINDS[k] == "Split"]
    assert not split, split


def test_a_two_family_alias_is_split_on_both_sides(sides) -> None:
    assert sides["planted"] == sides["planted_python"]
    assert_covers([k for k, _, _ in sides["planted"]], [KINDS.index("Split")], "family route")


def _caught(sides) -> bool:
    return any(python_family(n) != b for n, b in zip(NAMES, sides["live"], strict=True))


def test_planted_alias_naming_two_families_is_caught(sides, monkeypatch) -> None:  # Split
    monkeypatch.setattr(S, "ALIASES", {**S.ALIASES, **TWO_FAMILIES})
    assert _caught(sides)


def test_planted_silent_fallback_is_caught(sides, monkeypatch) -> None:  # Refused
    real = S.resolve.__func__

    def fallback(cls, name: str) -> str:
        try:
            return real(cls, name)
        except ValueError:
            return "variable_density"

    monkeypatch.setattr(S, "resolve", classmethod(fallback))
    assert _caught(sides)


def test_planted_dropped_family_is_caught(sides, monkeypatch) -> None:  # Both
    real = kspace_masks.create_kspace_accelerator

    def without_spiral(acceleration_type: str, **kw):
        if acceleration_type == "spiral":
            raise ValueError("Unknown acceleration type: spiral")
        return real(acceleration_type, **kw)

    monkeypatch.setattr(kspace_masks, "create_kspace_accelerator", without_spiral)
    assert _caught(sides)


class _UniformFallback(dict):
    def get(self, key, default=None):
        return super().get(key, MaskType.UNIFORM_CARTESIAN)


def test_planted_accelerator_only_rendered_uniform_is_caught(sides, monkeypatch) -> None:
    # AccelOnly: an accelerator-only family degraded to uniform sampling (pitfall 9).
    monkeypatch.setattr(
        kspace_masks,
        "ACCELERATOR_TO_MASK_TYPE",
        _UniformFallback(kspace_masks.ACCELERATOR_TO_MASK_TYPE),
    )
    assert _caught(sides)


def test_planted_static_only_pattern_built_as_an_accelerator_is_caught(sides, monkeypatch) -> None:
    # StaticOnly: a static-only pattern silently built as uniform Cartesian lines.
    monkeypatch.setattr(S, "ALIASES", {**S.ALIASES, "cartesian_lines": "uniform_cartesian"})
    assert _caught(sides)
