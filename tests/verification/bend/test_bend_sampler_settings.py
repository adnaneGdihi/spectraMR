"""``_sampler_kwargs`` hands each build-validated generator setting to the sampler unchanged.

The production function runs bound to a stub carrying the attributes of each case, with the
production ``_dc_noise_kwargs`` deciding what the DC noise source provides, over every
registered sampler and a domain where each setting takes its default, a non-default value
and (for the ten settings read directly) no attribute at all, which refuses. Bend sees each setting's class
and returns, per case, one code per kwarg (0 not sent, 1 the setting's default value, 2 its
other value) or a refusal. ``clip_reference`` is owned by ``construct/clip_reference_default``
and only checked to be the one kwarg outside this model.
"""

from __future__ import annotations

import inspect
import json

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, cases_program, plant
from sampler_settings_harness import (
    ABSENT_CLASS,
    ASSIGNED,
    BASE_KWARGS,
    CLIP,
    FIELDS,
    KWARGS,
    SLOTS,
    UNMODELLED,
    Case,
    baseline,
    bend_call,
    case_domain,
    observe,
)

from spectramr.models.diffusion.cold_mri_sampler import ColdMRISampler
from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion
from spectramr.models.generators.kspace_cold_diffusion import sampler_kwargs

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "sampler_settings" / "model.bend"
CASES = case_domain()
_CHUNK = 60


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[list[int]]:
    calls = [bend_call(c) for c in CASES]
    programs = [
        cases_program(calls[i : i + _CHUNK], returns="List<List<U32>>")
        for i in range(0, len(calls), _CHUNK)
    ]
    return bend_cases("sampler_settings", programs, model=MODEL)


def test_the_hand_over_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, observe, bend_side)


def test_the_absent_settings_are_the_classes_the_model_claims() -> None:
    """dc_method and dc_weight are read for every sampler, eight more only for cold_mri;
    clip_reference takes the default ``construct/clip_reference_default`` owns."""
    expected = {f: "shared" if f in ("dm", "dw") else "cold" for f in SLOTS} | {CLIP[0]: "none"}
    assert expected == ABSENT_CLASS
    assert len(SLOTS) == 10


@pytest.mark.parametrize("f", SLOTS)
def test_an_absent_setting_raises_naming_the_attribute(f: str) -> None:
    from sampler_settings_harness import FIELDS, make_stub

    attr = next(x[4] for x in FIELDS if x[0] == f)
    stub = make_stub(
        {**baseline(), f: "Absent"}, "Dflt", "NoNoise", 0, sampler_kwargs._sampler_kwargs
    )
    with pytest.raises(AttributeError, match=rf"{attr} is not set.*not fully constructed"):
        stub._sampler_kwargs("cold_mri", None, None, 2)


def test_the_sampler_takes_exactly_the_kwargs_the_model_claims() -> None:
    """A parameter the sampler gains, or a kwarg claimed that it lacks, turns this red."""
    for ctor in (ColdMRISampler, PhysicsInformedColdDiffusion):
        params = set(inspect.signature(ctor.__init__).parameters) - {"self"}
        assert params == set(KWARGS) | UNMODELLED, sorted(params ^ (set(KWARGS) | UNMODELLED))


def _kind(case: Case) -> tuple[str, str, str]:
    return ("cold" if case[0] == "cold_mri" else "other", case[2], case[3])


def test_cases_cover_every_route_with_both_outcomes(bend_side) -> None:
    by = {}
    for case, out in zip(CASES, bend_side, strict=True):
        if all(case[1][f] != "Absent" for f in SLOTS):  # absence refuses on its own, below
            by.setdefault(_kind(case), set()).add(out == [9])
    # kspace_log_scaled: refused when unset, built when supplied.
    assert by[("cold", "Unset", "NoNoise")] == {True} and by[("cold", "Dflt", "NoNoise")] == {False}
    # a noise source that cannot supply its sigma refuses under every sampler
    assert by[("cold", "Dflt", "Refused")] == {True} and by[("other", "Dflt", "Refused")] == {True}
    # a sigma reaches cold_mri, and is refused by any other sampler
    assert by[("cold", "Dflt", "HasA")] == {False} and by[("other", "Dflt", "HasA")] == {True}
    assert by[("other", "Dflt", "NoNoise")] == {False}
    built = [(c, o) for c, o in zip(CASES, bend_side, strict=True) if o != [9]]
    for i, key in enumerate(KWARGS):
        cold = {o[i] for c, o in built if c[0] == "cold_mri"}
        assert cold >= ({1} if key == "model" else {1, 2}) | (
            {0} if key == "measurement_noise_sigma" else set()
        ), (key, cold)
        other = {o[i] for c, o in built if c[0] != "cold_mri"}
        assert (other == {0}) == (key not in BASE_KWARGS), (key, other)
    for f in FIELDS:  # every setting is run absent, default and other-valued
        states = {c[1][f[0]] for c in CASES if c[0] == "cold_mri"}
        assert states >= ({"Absent", "Default", "Other"} if f[3] == "S" else {"Dflt"}), f[0]
    assert {c[1][CLIP[0]] for c in CASES if c[0] == "cold_mri"} >= {"Absent", "Default"}
    # an absent setting refuses where it is read: a shared one under every sampler, a
    # cold_mri-only one under cold_mri alone, and the other samplers still build
    for f in ASSIGNED:
        for case, out in zip(CASES, bend_side, strict=True):
            only = {k for k in ASSIGNED if case[1][k] == "Absent"}
            if only != {f} or case[2:4] != ("Dflt", "NoNoise"):
                continue
            expect_refused = ABSENT_CLASS[f] == "shared" or (
                case[0] == "cold_mri" and ABSENT_CLASS[f] == "cold"
            )
            assert (out == [9]) == expect_refused, (f, case[0])
    assert len({c[0] for c in CASES} - {"cold_mri"}) >= 2, "no registered non-cold_mri sampler"


# ---- planted Python mutants: one per way the hand-over can break --------------------------


def _lit(value) -> str:
    return json.dumps(value) if isinstance(value, str) else repr(value)


_DEFAULT = {f[4]: _lit(f[5]) for f in FIELDS if f[3] == "S"}
_MUTANTS: dict[str, tuple[str, str]] = {
    "a_setting_is_dropped": (
        '        sampler_kwargs["refine_alpha"] = _built(self, "_refine_alpha")\n',
        "",
    ),
    "refine_alpha_forwarded_as_freeze_from_acceleration": (
        '_built(self, "_refine_alpha")',
        '_built(self, "_freeze_from_acceleration")',
    ),
    "dc_weight_forwarded_as_dc_method": (
        '"dc_weight": _built(self, "_dc_weight")',
        '"dc_weight": _built(self, "_dc_method")',
    ),
    "physics_fields_swapped": (
        'sampler_kwargs["decay_envelope"] = physics.decay_envelope',
        'sampler_kwargs["decay_envelope"] = physics.projection',
    ),
    "max_acceleration_read_from_the_centre_fraction": (
        '"max_acceleration": self.kspace_process.max_accel,',
        '"max_acceleration": self.kspace_process.center_fraction,',
    ),
    "num_timesteps_hard_coded": ('"num_timesteps": self.num_timesteps,', '"num_timesteps": 1000,'),
    # The sampler's own default stands in for the value the generator holds.
    "a_non_default_dc_weight_is_replaced_by_the_default": (
        '_built(self, "_dc_weight")',
        _DEFAULT["_dc_weight"],
    ),
    "a_non_default_clip_ratio_is_replaced_by_the_default": (
        '_built(self, "_reverse_clip_ratio")',
        _DEFAULT["_reverse_clip_ratio"],
    ),
    # Absence is defaulted instead of refused, at the one helper every read goes through.
    "an_absent_setting_is_read_as_none": (
        "        return getattr(self, name)\n",
        "        return getattr(self, name, None)\n",
    ),
    "log_scaled_refusal_removed": ("if self._kspace_log_scaled is None:", "if False:"),
    "log_scaled_value_replaced": (
        'sampler_kwargs["kspace_log_scaled"] = self._kspace_log_scaled',
        'sampler_kwargs["kspace_log_scaled"] = False',
    ),
    "noise_kwarg_forwarded_unconditionally": (
        '        if noise_kw:\n            sampler_kwargs["measurement_noise_sigma"] = noise_kw["noise_sigma"]\n',
        '        sampler_kwargs["measurement_noise_sigma"] = noise_kw.get(\n'
        '            "noise_sigma", __import__("torch").zeros(batch)\n        )\n',
    ),
    "noise_kwarg_dropped_when_supplied": ("        if noise_kw:\n", "        if False:\n"),
    "noise_sigma_accepted_by_another_sampler": (
        "    elif self._dc_noise_kwargs(noise_sigma, batch):",
        "    elif False:",
    ),
    "cold_only_kwargs_leak_to_another_sampler": ('if sampler_name == "cold_mri":', "if True:"),
    "a_shared_kwarg_is_withheld": (
        '        "dc_method": _built(self, "_dc_method"),\n',
        "",
    ),
    "an_extra_kwarg_is_forwarded": (
        '        "sampling_steps": steps,\n',
        '        "sampling_steps": steps,\n        "guidance_scale": 1.0,\n',
    ),
}
for _attr, _dflt in _DEFAULT.items():  # one per setting: its absence takes a default
    _MUTANTS[f"absent{_attr}_takes_a_default"] = (
        f'_built(self, "{_attr}")',
        f'getattr(self, "{_attr}", {_dflt})',
    )
for _kwarg in KWARGS:
    if _kwarg not in ("sampler_sigma",):
        _MUTANTS[f"kwarg_{_kwarg}_misspelled"] = (f'"{_kwarg}"', f'"{_kwarg}_"')
_MUTANTS["kwarg_sampler_sigma_misspelled"] = ('"sampler_sigma"', '"sampler_sigmaa"')


def _disagrees(fn, bend_side) -> bool:
    return any(observe(c, fn) != b for c, b in zip(CASES, bend_side, strict=True))


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutant_is_caught(name: str, bend_side) -> None:
    old, new = _MUTANTS[name]
    mutant = plant(sampler_kwargs, old, new, "_sampler_kwargs")
    assert _disagrees(mutant, bend_side), name
