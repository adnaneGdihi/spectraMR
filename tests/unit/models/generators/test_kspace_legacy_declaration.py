"""Every build records the five checkpoint facts; an unmarked checkpoint loads only when
``legacy_checkpoint_markers`` declares the fact's value."""

import copy

import pytest
import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
    FACT_VALUES,
    legacy_markers_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from spectramr.models.generators.kspace_geometry_stamp import GEOMETRY_RULE_KEY
from spectramr.models.generators.kspace_legacy_declaration import (
    LEGACY_MARKERS_KNOB,
    declared_marker,
)

_KW = {
    "in_channels": 2,
    "out_channels": 2,
    "base_channels": 8,
    "num_layers": 2,
    "attention_type": "none",
    "backbone": {"type": "complex_unet"},
    "force_pure_kspace": True,
    "condition_with_smaps": False,
    "timesteps": 8,
    "kspace_log_scaled": False,
    "dc_method": "none",
    "reverse_dc": "unconstrained",
    "reverse_sampling_mode": "replace_freeze_dc",
    "dc_noise_sigma_source": "whitened",
}


def _gen(**extra) -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(**{**_KW, **extra})


#: fact -> (default build kwargs, default marker key, other build kwargs, other marker key,
#:          default value, other value); the keys are the names checkpoints already use.
_FACTS = {
    "output_residual": (
        {}, "output_residual_none", {"output_residual": "input"}, "output_residual_input",
        "none", "input",
    ),
    "network_kspace_units": (
        {}, "network_kspace_units_none", {"network_kspace_units": "noise"},
        "network_kspace_units_noise", "none", "noise",
    ),
    "timestep_embedding_scale": (
        {}, "timestep_embedding_scale_unit_interval", {"timestep_embedding_scale": "integer"},
        "timestep_embedding_scale_integer", "unit_interval", "integer",
    ),
}  # fmt: skip
_CASES = [(fact, *row) for fact, row in _FACTS.items()]
_IDS = list(_FACTS)


def _arch_key() -> str:
    from spectramr.models.generators.kspace_cold_diffusion.constants import (
        KSPACE_GENERATOR_ARCH_VERSION_KEY,
    )

    return KSPACE_GENERATOR_ARCH_VERSION_KEY


@pytest.mark.parametrize(
    ("fact", "build", "key", "other", "other_key", "value", "other_value"), _CASES, ids=_IDS
)
class TestEachFact:
    def test_the_default_and_the_other_build_carry_their_marker(
        self, fact, build, key, other, other_key, value, other_value
    ):
        assert key in _gen(**build).state_dict()
        state = _gen(**other).state_dict()
        assert other_key in state
        assert key not in state

    def test_new_checkpoints_resume_for_the_default_and_the_other_value(
        self, fact, build, key, other, other_key, value, other_value
    ):
        for kwargs in (build, other):
            _gen(**kwargs).load_state_dict(_gen(**kwargs).state_dict(), strict=True)

    def test_an_unmarked_checkpoint_is_refused_naming_the_fact_and_the_setting(
        self, fact, build, key, other, other_key, value, other_value
    ):
        state = _gen(**build).state_dict()
        del state[key]
        for strict in (True, False):
            with pytest.raises(
                ConfigurationError,
                match=rf"no {fact} marker.*before that marker existed.*{LEGACY_MARKERS_KNOB}",
            ):
                _gen(**build).load_state_dict(state, strict=strict)

    @pytest.mark.parametrize("use_other", [False, True], ids=["default", "other"])
    def test_an_unmarked_checkpoint_loads_strictly_under_the_matching_declaration(
        self, fact, build, key, other, other_key, value, other_value, use_other
    ):
        kwargs, k, v = (other, other_key, other_value) if use_other else (build, key, value)
        state = _gen(**kwargs).state_dict()
        del state[k]
        _gen(**kwargs, **{LEGACY_MARKERS_KNOB: {fact: v}}).load_state_dict(state, strict=True)

    def test_an_unmarked_checkpoint_is_refused_under_a_mismatching_declaration(
        self, fact, build, key, other, other_key, value, other_value
    ):
        state = _gen(**build).state_dict()
        del state[key]
        model = _gen(**build, **{LEGACY_MARKERS_KNOB: {fact: other_value}})
        with pytest.raises(
            (ConfigurationError, ValueError), match=rf"trained with .*{other_value}"
        ):
            model.load_state_dict(state, strict=True)

    def test_a_marker_wins_over_a_contradicting_declaration(
        self, fact, build, key, other, other_key, value, other_value
    ):
        model = _gen(**build, **{LEGACY_MARKERS_KNOB: {fact: other_value}})
        model.load_state_dict(_gen(**build).state_dict(), strict=True)
        with pytest.raises(Exception, match=other_value):
            model.load_state_dict(_gen(**other).state_dict())

    def test_the_hook_keeps_working_under_a_prefix_ema_and_deepcopy(
        self, fact, build, key, other, other_key, value, other_value
    ):
        outer = nn.ModuleDict({"net": _gen(**build)})
        state = outer.state_dict()
        del state[f"net.{key}"]
        with pytest.raises(ConfigurationError, match=f"no {fact} marker"):
            outer.load_state_dict(state)
        declared = nn.ModuleDict({"net": _gen(**build, **{LEGACY_MARKERS_KNOB: {fact: value}})})
        declared.load_state_dict(state, strict=True)
        clone = copy.deepcopy(declared)
        clone.load_state_dict(state, strict=True)


def test_the_arch_version_is_refused_unmarked_and_loads_under_the_current_declaration():
    state = _gen().state_dict()
    del state[_arch_key()]
    with pytest.raises(ConfigurationError, match="no arch_version marker"):
        _gen().load_state_dict(state)
    _gen(**{LEGACY_MARKERS_KNOB: {"arch_version": 2}}).load_state_dict(state, strict=True)


_FIVE = (
    "arch_version",
    "output_residual",
    "network_kspace_units",
    "timestep_embedding_scale",
    "geometry_rule",
)


def _pre_marker_state() -> dict:
    state = _gen().state_dict()
    for key in (
        _arch_key(),
        "output_residual_none",
        "network_kspace_units_none",
        "timestep_embedding_scale_unit_interval",
        GEOMETRY_RULE_KEY,
    ):
        del state[key]
    return state


def test_the_first_refusal_of_a_pre_marker_checkpoint_names_every_unmarked_fact():
    with pytest.raises(ConfigurationError) as raised:
        _gen().load_state_dict(_pre_marker_state())
    message = str(raised.value)
    assert all(fact in message for fact in _FIVE)
    assert f"{LEGACY_MARKERS_KNOB}: {{arch_version: <a positive integer>" in message
    assert "output_residual: <none|input>" in message


def test_declared_facts_leave_the_refusal_and_the_remaining_are_named():
    declared = {"arch_version": 2, "geometry_rule": "column"}
    with pytest.raises(ConfigurationError) as raised:
        _gen(**{LEGACY_MARKERS_KNOB: declared}).load_state_dict(_pre_marker_state())
    message = str(raised.value)
    assert "3 facts: output_residual, network_kspace_units, timestep_embedding_scale" in message
    assert "arch_version:" not in message and "geometry_rule:" not in message


def test_a_provenance_record_of_a_generator_without_the_declaration_does_not_crash():
    gen = _gen()
    del gen.__dict__["_legacy_checkpoint_markers"]
    getattr(gen.backbone, "backbone", gen.backbone).mechanism_record = {}
    assert gen.mechanism_record["generator"][LEGACY_MARKERS_KNOB] is None


def test_a_kspace_former_unmarked_residual_is_never_declarable():
    former = {"backbone": {"type": "kspace_former"}, "force_pure_kspace": False}
    with pytest.raises(ConfigurationError, match="kspace_former"):
        _gen(**former, **{LEGACY_MARKERS_KNOB: {"output_residual": "none"}})


def test_every_new_checkpoint_gains_exactly_the_markers_it_lacked():
    assert {"output_residual_none", "network_kspace_units_none"} <= set(_gen().state_dict())
    assert {"timestep_embedding_scale_unit_interval", GEOMETRY_RULE_KEY} <= set(_gen().state_dict())


# --- the knob ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        {"nonsense": "none"},
        {"output_residual": "sideways"},
        {"network_kspace_units": "kilo"},
        {"timestep_embedding_scale": "weekly"},
        {"geometry_rule": "family"},
        {"arch_version": 0},
        {"arch_version": True},
        "output_residual",
    ],
)
def test_an_unknown_fact_or_illegal_value_raises_at_build_and_in_the_audit(value):
    assert backbone_kwargs_defects(
        {"backbone": {"type": "complex_unet"}, LEGACY_MARKERS_KNOB: value}
    )
    with pytest.raises((ConfigurationError, ValueError), match=LEGACY_MARKERS_KNOB):
        _gen(**{LEGACY_MARKERS_KNOB: value})


def test_the_legal_values_come_from_the_owners_the_guards_use():
    assert FACT_VALUES["output_residual"] == ("none", "input")
    assert "noise_log1p" in FACT_VALUES["network_kspace_units"]
    assert "horizon_band" in FACT_VALUES["timestep_embedding_scale"]
    assert legacy_markers_defects(None) == []
    assert legacy_markers_defects({"arch_version": 2, "geometry_rule": "city_block"}) == []


def test_the_declaration_is_stamped_into_the_mechanism_record_and_the_provenance():
    declared = {"output_residual": "none", "timestep_embedding_scale": "integer"}
    model = _gen(**{LEGACY_MARKERS_KNOB: declared})
    assert declared_marker(model, "output_residual") == "none"
    for gen, expected in ((model, declared), (_gen(), {})):
        # complex_unet publishes no backbone record; a stub one shows the generator half.
        getattr(gen.backbone, "backbone", gen.backbone).mechanism_record = {}
        assert gen.mechanism_record["generator"][LEGACY_MARKERS_KNOB] == expected
