"""Each checkpoint load guard matches the proven execute/checkpoint_load_guards model.

The six production guards run on synthetic state dicts and stubs over every marker state
against the build values; one planted Python mutant per route must disagree with the model,
and the built generator must carry each guard as a load hook.
"""

from __future__ import annotations

import checkpoint_load_guards_harness as h
import pytest
import torch
from bend_toolchain import BEND_ROOT, assert_covers, cases_program, plant
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators import kspace_cold_diffusion_generator as kcd
from spectramr.models.generators import kspace_geometry_stamp as gs
from spectramr.models.generators import kspace_horizon_stamp as hz
from spectramr.models.generators.kspace_cold_diffusion import checkpoint_guards as cg
from spectramr.models.generators.kspace_cold_diffusion import constants as kcd_constants
from spectramr.models.generators.kspace_cold_diffusion import legacy_markers
from spectramr.models.generators.kspace_cold_diffusion.init_stages import (
    backbone,
    plan,
    reverse_config,
    sampling_stamps,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import stamp_legacy_markers

pytestmark = pytest.mark.formal

#: Whether a case's facts carry no marker at all, per guard that reads a declaration.
ABSENT = {
    "arch": lambda f: f[1] == "NoMark",
    "residual": lambda f: not any(f[1:4]),
    "units": lambda f: f[1] == "NoMarker",
    "scale": lambda f: f[1] == "NoMarker",
    "rule": lambda f: f[1] == "NoMark",
}

MODEL = BEND_ROOT / "execute" / "checkpoint_load_guards" / "model.bend"


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[tuple, int]:
    facts = sorted({f(c) for _, (cases, _, f) in h.GUARDS.items() for c in cases()}, key=repr)
    got = bend_cases(
        "checkpoint_load_guards",
        cases_program([h.call(f) for f in facts], defs=h.DEFS),
        model=MODEL,
    )
    return dict(zip(facts, got, strict=True))


def _rows(guard: str, bend_side, impl=None) -> list[tuple]:
    cases, obs, facts = h.GUARDS[guard]
    return [(c, obs(c, impl) if impl else obs(c), bend_side[facts(c)]) for c in cases()]


@pytest.mark.parametrize("guard", sorted(h.GUARDS))
def test_python_matches_the_proven_model(guard: str, bend_side) -> None:
    bad = [r for r in _rows(guard, bend_side) if r[1] != r[2]]
    assert not bad, f"{guard}: {len(bad)} disagree: {bad[:5]}"


def test_cases_cover_every_route(bend_side) -> None:
    for guard in h.GUARDS:
        seen = [r[2] for r in _rows(guard, bend_side)]
        assert 0 in seen and any(s > 0 for s in seen), f"{guard} reaches only one outcome"
    kinds = {r[2] for g in h.GUARDS for r in _rows(g, bend_side)}
    assert_covers(kinds, range(len(h.WHY) + 1), "outcome")


@pytest.mark.parametrize("guard", sorted(ABSENT))
def test_an_absent_marker_refuses_unless_declared(guard: str, bend_side) -> None:
    _, _, facts = h.GUARDS[guard]
    rows = [(facts(c)[-1], bd) for c, _, bd in _rows(guard, bend_side) if ABSENT[guard](facts(c))]
    plain = {bd == 0 for d, bd in rows if d in ("NoDecl", "OtherDecl")}
    declared = {bd == 0 for d, bd in rows if d in ("DeclEq", "DeclNe")}
    assert plain == {False}, f"{guard}: an unmarked state without a declaration reaches {plain}"
    assert declared == {True, False}, f"{guard}: an unmarked state under a declaration: {declared}"


def test_the_horizon_guard_loads_and_refuses_without_a_stamp(bend_side) -> None:
    _, _, facts = h.GUARDS["horizon"]
    outs = {bd == 0 for c, _, bd in _rows("horizon", bend_side) if facts(c)[1:4] == ("NoMark",) * 3}
    assert outs == {True, False}, f"horizon: no stamp, no record, no declaration reaches {outs}"


_ARCH = (cg, "_refuse_other_arch_version")
_RES = (cg, "_refuse_other_output_residual")
_UNITS = (cg, "_refuse_other_network_units")
_SCALE = (cg, "_refuse_mismatched_timestep_scale")
_HZ = (hz, "_refuse_other_horizon")
#: The marker reader both guards call; its mutant is patched into the guards' module.
_MARKERS = (legacy_markers, "fact_markers")
_RULE = (gs, "_refuse_other_rule")

#: Read whichever fact is declared, as a guard that looks its fact up wrongly would.
_ANY = 'next(iter((getattr(self, "_legacy_checkpoint_markers", None) or {}).values()), None)'

#: name -> (guard, (module, function), old, new): one edit of a production guard per route.
MUTANTS = {
    "arch_absent_loads_without_a_declaration": ("arch", _ARCH, "declared = declared_marker(self, ARCH_VERSION)", "declared = declared_marker(self, ARCH_VERSION) or KSPACE_GENERATOR_ARCH_VERSION"),
    "arch_another_facts_declaration_is_read": ("arch", _ARCH, "declared = declared_marker(self, ARCH_VERSION)", f"declared = {_ANY}"),
    "arch_a_declared_value_unlike_the_build_loads": ("arch", _ARCH, "found = torch.tensor(int(declared), dtype=torch.long)", "found = torch.tensor(KSPACE_GENERATOR_ARCH_VERSION, dtype=torch.long)"),
    "arch_the_stamp_does_not_win": ("arch", _ARCH, "    if found is None:\n        declared = declared_marker(self, ARCH_VERSION)", "    if found is None or declared_marker(self, ARCH_VERSION) is not None:\n        declared = declared_marker(self, ARCH_VERSION)"),
    "arch_a_declared_load_writes_no_marker": ("arch", _ARCH, "state_dict[prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY] = found", "None"),
    "arch_comparison_inverted": ("arch", _ARCH, "if int(found) != KSPACE_GENERATOR_ARCH_VERSION:", "if int(found) == KSPACE_GENERATOR_ARCH_VERSION:"),
    "residual_absent_loads_without_a_declaration": ("residual", _RES, "saved = declared_marker(self, OUTPUT_RESIDUAL)", "saved = declared_marker(self, OUTPUT_RESIDUAL) or self.output_residual"),
    "residual_another_facts_declaration_is_read": ("residual", _RES, "saved = declared_marker(self, OUTPUT_RESIDUAL)", f"saved = {_ANY}"),
    "residual_a_declared_value_unlike_the_build_loads": ("residual", _RES, "        key = OUTPUT_RESIDUAL_INPUT_KEY if saved", "        saved = self.output_residual\n        key = OUTPUT_RESIDUAL_INPUT_KEY if saved"),
    "residual_the_stamp_does_not_win": ("residual", _RES, "\n    if not has_input and not has_none:\n        saved = declared_marker(self, OUTPUT_RESIDUAL)", "\n    if (not has_input and not has_none) or declared_marker(self, OUTPUT_RESIDUAL) is not None:\n        saved = declared_marker(self, OUTPUT_RESIDUAL)"),
    "residual_a_declared_load_writes_no_marker": ("residual", _RES, "state_dict[prefix + key] = torch.ones(1)", "None"),
    "residual_comparison_inverted": ("residual", _RES, "if saved != self.output_residual:", "if saved == self.output_residual:"),
    "residual_owner_check_dropped": ("residual", _RES, "if self._residual_owner_marked and not has_input and not has_none:", "if False:"),
    "residual_both_markers_not_refused": ("residual", _RES, "if has_input and prefix + OUTPUT_RESIDUAL_NONE_KEY in state_dict:", "if False:"),
    "units_absent_loads_without_a_declaration": ("units", _UNITS, "saved = declared_marker(self, NETWORK_UNITS)", "saved = declared_marker(self, NETWORK_UNITS) or noise_seat(self.seat_plan)"),
    "units_another_facts_declaration_is_read": ("units", _UNITS, "saved = declared_marker(self, NETWORK_UNITS)", f"saved = {_ANY}"),
    "units_a_declared_value_unlike_the_build_loads": ("units", _UNITS, "        state_dict[prefix + NETWORK_UNITS_MARKER_PREFIX + saved]", "        saved = noise_seat(self.seat_plan)\n        state_dict[prefix + NETWORK_UNITS_MARKER_PREFIX + saved]"),
    "units_the_stamp_does_not_win": ("units", _UNITS, "    if not found:\n        saved = declared_marker(self, NETWORK_UNITS)", "    if not found or declared_marker(self, NETWORK_UNITS) is not None:\n        saved = declared_marker(self, NETWORK_UNITS)"),
    "units_a_declared_load_writes_no_marker": ("units", _UNITS, "state_dict[prefix + NETWORK_UNITS_MARKER_PREFIX + saved] = torch.ones(1)", "None"),
    "units_comparison_inverted": ("units", _UNITS, "if saved != noise_seat(self.seat_plan):", "if saved == noise_seat(self.seat_plan):"),
    "units_several_markers_first_wins": ("units", _UNITS, "found[0] if len(found) == 1 else str(found)", "found[0]"),
    "units_a_dotted_key_counts_as_a_marker": ("units", _MARKERS, 'if k.startswith(start) and "." not in k[len(start) :]', "if k.startswith(start)"),
    "scale_absent_loads_without_a_declaration": ("scale", _SCALE, "saved = declared_marker(self, TIMESTEP_SCALE)", "saved = declared_marker(self, TIMESTEP_SCALE) or self._timestep_embedding_scale"),
    "scale_another_facts_declaration_is_read": ("scale", _SCALE, "saved = declared_marker(self, TIMESTEP_SCALE)", f"saved = {_ANY}"),
    "scale_a_declared_value_unlike_the_build_loads": ("scale", _SCALE, "        state_dict[prefix + _T_SCALE_MARKER_PREFIX + saved]", "        saved = self._timestep_embedding_scale\n        state_dict[prefix + _T_SCALE_MARKER_PREFIX + saved]"),
    "scale_the_stamp_does_not_win": ("scale", _SCALE, "    if found:\n        saved = found[0]", "    if found and declared_marker(self, TIMESTEP_SCALE) is None:\n        saved = found[0]"),
    "scale_a_declared_load_writes_no_marker": ("scale", _SCALE, "state_dict[prefix + _T_SCALE_MARKER_PREFIX + saved] = torch.ones(1)", "None"),
    "scale_comparison_inverted": ("scale", _SCALE, "if saved != self._timestep_embedding_scale:", "if saved == self._timestep_embedding_scale:"),
    "scale_several_markers_pass": ("scale", _SCALE, "if len(found) > 1:", "if False:"),
    "scale_a_dotted_key_counts_as_a_marker": ("scale", _MARKERS, 'if k.startswith(start) and "." not in k[len(start) :]', "if k.startswith(start)"),
    "rule_absent_loads_without_a_declaration": ("rule", _RULE, 'declared = declared_marker(module, "geometry_rule")', 'declared = declared_marker(module, "geometry_rule") or next(k for k, v in GEOMETRY_RULE_VALUES.items() if v == built)'),
    "rule_another_facts_declaration_is_read": ("rule", _RULE, 'declared = declared_marker(module, "geometry_rule")', 'declared = next(iter((getattr(module, "_legacy_checkpoint_markers", None) or {}).values()), None)'),
    "rule_a_declared_value_unlike_the_build_loads": ("rule", _RULE, "found = torch.tensor(GEOMETRY_RULE_VALUES[declared], dtype=torch.long)", "found = torch.tensor(built, dtype=torch.long)"),
    "rule_the_stamp_does_not_win": ("rule", _RULE, '    if found is None:\n        declared = declared_marker(module, "geometry_rule")', '    if found is None or declared_marker(module, "geometry_rule") is not None:\n        declared = declared_marker(module, "geometry_rule")'),
    "rule_a_declared_load_writes_no_marker": ("rule", _RULE, "state_dict[prefix + GEOMETRY_RULE_KEY] = found", "None"),
    "rule_comparison_inverted": ("rule", _RULE, "    if saved == built:", "    if saved != built:"),
    "horizon_no_evidence_matches_anything": ("horizon", _HZ, "(recorded if recorded is not None else legacy)", "(recorded if recorded is not None else (legacy if legacy is not None else built))"),
    "horizon_cross_ladder_on_a_resume": ("horizon", _HZ, 'if getattr(module, _CROSS_ATTR) == "allow" and not resume:', 'if getattr(module, _CROSS_ATTR) == "allow":'),
    "horizon_comparison_inverted": ("horizon", _HZ, "if source == built:", "if source != built:"),
    "horizon_contradicted_declaration_passes": ("horizon", _HZ, "if found is None and legacy is not None and recorded is not None and legacy != recorded:", "if False:"),
    "horizon_declaration_outranks_the_record": ("horizon", _HZ, "(recorded if recorded is not None else legacy)", "(legacy if legacy is not None else recorded)"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name: str, bend_side, monkeypatch) -> None:
    guard, (module, fn), old, new = MUTANTS[name]
    mutant = plant(module, old, new, fn)
    if module is legacy_markers:
        monkeypatch.setattr(cg, fn, mutant)
        mutant = None
    assert any(py != bd for _, py, bd in _rows(guard, bend_side, mutant)), (
        f"{name} agrees with the proven model"
    )


def _hooks(model) -> set:
    return {getattr(w.hook, "__func__", w.hook) for w in model._load_state_dict_pre_hooks.values()}


def _build(**kwargs) -> kcd.KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return kcd.KSpaceColdDiffusionGenerator(
        in_channels=2, out_channels=2, base_channels=8, num_layers=2,
        backbone={"type": "complex_unet"}, force_pure_kspace=True,
        timesteps=8, sampling_steps=8, attention_type="none", **kwargs,
    )  # fmt: skip


def test_the_built_generator_carries_every_guard_as_a_load_hook() -> None:
    expected = {
        cg._refuse_other_arch_version, cg._refuse_other_output_residual,
        cg._refuse_other_network_units, cg._refuse_mismatched_timestep_scale,
        hz._refuse_other_horizon, gs._refuse_other_rule,
    }  # fmt: skip
    model = _build()
    assert expected <= _hooks(model)
    model._load_state_dict_pre_hooks.clear()  # the planted violation: a build that registers none
    assert not expected <= _hooks(model)


#: The five facts a default build stamps, as the state-dict keys that carry them.
FACT_KEYS = {
    "arch_version": "kspace_generator_arch_version",
    "output_residual": "output_residual_none",
    "network_kspace_units": "network_kspace_units_none",
    "timestep_embedding_scale": "timestep_embedding_scale_unit_interval",
    "geometry_rule": gs.GEOMETRY_RULE_KEY,
}


def _marked(model) -> set[str]:
    return {name for name, key in FACT_KEYS.items() if key in model.state_dict()}


def test_a_default_build_stamps_every_fact() -> None:
    assert _marked(_build()) == set(FACT_KEYS)


def _planted_stage(stage, fn: str, old: str, new: str):
    """``fn`` of an init-stage module with one source edit, for a monkeypatch."""
    return plant(stage, old, new, fn)


#: fact -> (stage module, function, old, new): the build stage writes the marker only off the default.
_STAMP_PLANTS = {
    "arch_version": (
        sampling_stamps, "build_sampling_stamps",
        "    self.register_buffer(\n        KSPACE_GENERATOR_ARCH_VERSION_KEY,\n        torch.tensor(KSPACE_GENERATOR_ARCH_VERSION, dtype=torch.long),\n    )",
        "    pass",
    ),
    "output_residual": (
        reverse_config, "build_reverse_config",
        '    self.register_buffer(\n        OUTPUT_RESIDUAL_INPUT_KEY if self.output_residual == "input" else OUTPUT_RESIDUAL_NONE_KEY,\n        torch.ones(1),\n    )',
        '    if self.output_residual == "input":\n        self.register_buffer(OUTPUT_RESIDUAL_INPUT_KEY, torch.ones(1))',
    ),
    "network_kspace_units": (
        plan, "build_plan",
        "    self.register_buffer(NETWORK_UNITS_MARKER_PREFIX + self.network_kspace_units, torch.ones(1))",
        '    if self.network_kspace_units != "none":\n        self.register_buffer(NETWORK_UNITS_MARKER_PREFIX + self.network_kspace_units, torch.ones(1))',
    ),
    "timestep_embedding_scale": (
        sampling_stamps, "build_sampling_stamps",
        "    self.register_buffer(_T_SCALE_MARKER_PREFIX + self._timestep_embedding_scale, torch.ones(1))",
        "    if self._timestep_embedding_scale != _DEFAULT_T_SCALE:\n        self.register_buffer(_T_SCALE_MARKER_PREFIX + self._timestep_embedding_scale, torch.ones(1))",
    ),
}  # fmt: skip


@pytest.mark.parametrize("fact", sorted(_STAMP_PLANTS))
def test_a_build_that_skips_a_default_marker_is_caught(fact: str, monkeypatch) -> None:
    stage, fn, old, new = _STAMP_PLANTS[fact]
    monkeypatch.setattr(stage, fn, _planted_stage(stage, fn, old, new))
    assert _marked(_build()) == set(FACT_KEYS) - {fact}


def test_a_build_that_skips_the_column_rule_stamp_is_caught(monkeypatch) -> None:
    column = {"kspace_pe_gap_rule": "column"}  # the rule that once wrote no stamp
    assert "geometry_rule" in _marked(_build(**column))
    old = "    module.register_buffer(GEOMETRY_RULE_KEY, torch.tensor(rule, dtype=torch.long))"
    new = (
        "    if rule != _COLUMN_CODE:\n"
        "        module.register_buffer(GEOMETRY_RULE_KEY, torch.tensor(rule, dtype=torch.long))"
    )
    monkeypatch.setattr(backbone, "stamp_geometry_rule", plant(gs, old, new, "stamp_geometry_rule"))
    assert "geometry_rule" not in _marked(_build(**column))


def _declaring(model) -> dict:
    names = {v: k for k, v in gs.GEOMETRY_RULE_VALUES.items()}
    return {
        "arch_version": kcd_constants.KSPACE_GENERATOR_ARCH_VERSION,
        "output_residual": model.output_residual,
        "network_kspace_units": model.network_kspace_units,
        "timestep_embedding_scale": model._timestep_embedding_scale,
        "geometry_rule": names[model._pe_gap_rule],
    }


def _strip(state: dict) -> dict:
    return {k: v for k, v in state.items() if k not in FACT_KEYS.values()}


def test_a_built_state_dict_loads_and_an_unmarked_one_needs_its_declaration() -> None:
    model = _build()
    model.load_state_dict(model.state_dict())
    unmarked = _strip(model.state_dict())
    with pytest.raises(ConfigurationError, match="carries no"):
        _build().load_state_dict(dict(unmarked))
    declared = _build(legacy_checkpoint_markers=_declaring(model))
    declared.load_state_dict(dict(unmarked))
    assert _marked(declared) == set(FACT_KEYS)


def test_a_stamped_marker_beats_a_declaration_that_contradicts_it() -> None:
    model = _build()
    wrong = _declaring(model) | {"output_residual": "input", "timestep_embedding_scale": "integer"}
    _build(legacy_checkpoint_markers=wrong).load_state_dict(model.state_dict())


#: A declaration the validator must refuse, with the backbone it is declared for.
_ILLEGAL = [
    ({"no_such_fact": "x"}, None),
    ({"output_residual": "sideways"}, None),
    ({"network_kspace_units": "zz"}, None),
    ({"timestep_embedding_scale": 3}, None),
    ({"geometry_rule": "diagonal"}, None),
    ({"arch_version": 0}, None),
    ({"arch_version": True}, None),
    (["output_residual"], None),
    ({"output_residual": "none"}, "kspace_former"),
]


def _unrefused(stamp) -> list:
    out = []
    for value, backbone_type in _ILLEGAL:
        try:
            stamp(nn.Module(), value, backbone_type)
        except ConfigurationError:
            continue
        except Exception:
            pass
        out.append(value)
    return out


def test_the_declaration_is_validated_at_build() -> None:
    assert not _unrefused(stamp_legacy_markers)
    stamp_legacy_markers(nn.Module(), {"output_residual": "none", "geometry_rule": "row"}, None)
    with pytest.raises(ConfigurationError):
        _build(legacy_checkpoint_markers={"no_such_fact": "x"})


def test_a_validator_that_lets_a_declaration_through_is_caught() -> None:
    old = "    if defects:\n        raise ConfigurationError(defects[0])"
    mutant = plant(legacy_markers, old, "    if False:\n        pass", "stamp_legacy_markers")
    assert _unrefused(mutant) == [v for v, _ in _ILLEGAL]
