"""The diffusion-horizon stamp: a checkpoint from another ladder, or one that cannot prove its ladder, is refused."""

import pytest
import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.kspace_grid_positions import ATTENTION_ARCH_VERSION_KEY
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    KSPACE_GENERATOR_ARCH_VERSION_KEY,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from spectramr.models.generators.kspace_horizon_stamp import (
    CROSS_HORIZON_KNOB,
    HORIZON_KEY,
    LEGACY_TIMESTEPS_KNOB,
    legacy_timesteps_defects,
    model_kwargs_horizon,
)
from spectramr.models.generators.kspace_legacy_declaration import LEGACY_MARKERS_KNOB


def _gen(T: int, **extra) -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        backbone={"type": "complex_unet"},
        force_pure_kspace=True,
        timesteps=T,
        sampling_steps=T,
        **{"attention_type": "none", **extra},
    )


def _unstamped(T: int) -> dict:
    state = _gen(T).state_dict()
    del state[HORIZON_KEY]
    return state


def test_the_horizon_is_a_buffer_in_the_state_dict_and_no_parameter():
    a, b = _gen(29), _gen(35)
    assert int(a.state_dict()[HORIZON_KEY]) == 29
    assert HORIZON_KEY not in dict(a.named_parameters())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


@pytest.mark.parametrize("strict", [True, False])
def test_a_same_ladder_reload_passes(strict):
    _gen(35).load_state_dict(_gen(35).state_dict(), strict=strict)


@pytest.mark.parametrize("strict", [True, False])
def test_a_t29_checkpoint_is_refused_by_a_t35_model_naming_both(strict):
    with pytest.raises(ConfigurationError, match=r"T=29 ladder; this arm declares T=35"):
        _gen(35).load_state_dict(_gen(29).state_dict(), strict=strict)


def test_a_prefixed_state_dict_is_matched_under_the_wrapper_prefix():
    """DDP/DeepSpeed load the generator under ``module.``."""
    old, new = nn.Module(), nn.Module()
    old.module, new.module = _gen(29), _gen(35)
    state = old.state_dict()
    assert f"module.{HORIZON_KEY}" in state
    with pytest.raises(ConfigurationError, match="T=29 ladder"):
        new.load_state_dict(state)
    new.load_state_dict(new.state_dict())


@pytest.mark.parametrize("strict", [True, False])
def test_an_unstamped_checkpoint_is_refused_without_the_declaration(strict):
    with pytest.raises(
        ConfigurationError,
        match=rf"no '{HORIZON_KEY}' stamp.*{LEGACY_TIMESTEPS_KNOB}: 29.*--legacy-checkpoint-timesteps 29",
    ):
        _gen(29).load_state_dict(_unstamped(29), strict=strict)


@pytest.mark.parametrize("strict", [True, False])
def test_an_unstamped_checkpoint_loads_under_the_declaration_and_is_stamped(strict):
    model = _gen(29, **{LEGACY_TIMESTEPS_KNOB: 29})
    model.load_state_dict(_unstamped(29), strict=strict)
    assert int(model.state_dict()[HORIZON_KEY]) == 29


def _unversioned(T: int) -> dict:
    state = _gen(T).state_dict()
    del state[KSPACE_GENERATOR_ARCH_VERSION_KEY]
    return state


def test_a_checkpoint_without_the_version_stamp_is_refused_as_unmarked():
    with pytest.raises(ConfigurationError, match=r"no arch_version marker.*before that marker"):
        _gen(29).load_state_dict(_unversioned(29))


def test_an_unversioned_checkpoint_loads_strictly_under_the_current_version_declaration():
    _gen(29, **{LEGACY_MARKERS_KNOB: {"arch_version": 2}}).load_state_dict(
        _unversioned(29), strict=True
    )


@pytest.mark.parametrize("declared", [1, 3])
def test_a_declared_other_version_keeps_the_retrain_message(declared):
    model = _gen(29, **{LEGACY_MARKERS_KNOB: {"arch_version": declared}})
    with pytest.raises(ConfigurationError, match=rf"architecture v{declared}.*retrain the arm"):
        model.load_state_dict(_unversioned(29), strict=True)


def test_a_stamped_other_version_is_refused_whatever_is_declared():
    state = _gen(29).state_dict()
    state[KSPACE_GENERATOR_ARCH_VERSION_KEY] = torch.tensor(1)
    model = _gen(29, **{LEGACY_MARKERS_KNOB: {"arch_version": 2}})
    with pytest.raises(ConfigurationError, match=r"architecture v1.*retrain the arm"):
        model.load_state_dict(state, strict=True)


def test_a_stamped_current_version_wins_over_a_contradicting_declaration():
    _gen(29, **{LEGACY_MARKERS_KNOB: {"arch_version": 1}}).load_state_dict(
        _gen(29).state_dict(), strict=True
    )


@pytest.mark.parametrize("value", [35, 0, -1, True, 29.0, "29"])
def test_an_illegal_or_mismatched_declaration_raises_at_build(value):
    with pytest.raises(ConfigurationError, match=LEGACY_TIMESTEPS_KNOB):
        _gen(29, **{LEGACY_TIMESTEPS_KNOB: value})


def test_the_audit_sees_the_declaration_through_the_one_defects_owner():
    assert backbone_kwargs_defects({LEGACY_TIMESTEPS_KNOB: 29, "timesteps": 29}) == []
    assert any(
        LEGACY_TIMESTEPS_KNOB in d
        for d in backbone_kwargs_defects({LEGACY_TIMESTEPS_KNOB: 29, "timesteps": 35})
    )
    assert legacy_timesteps_defects(None, 35) == []
    assert model_kwargs_horizon({"num_timesteps": 35}) == 35
    assert model_kwargs_horizon({}) is None


def test_the_ema_shadow_refuses_another_ladder():
    from spectramr.infrastructure.optimization.ema import ModelEma

    ema = ModelEma(_gen(35), warmup=False)
    with pytest.raises(ConfigurationError, match="T=29 ladder"):
        ema.load_shadow_state_dict(_gen(29).state_dict())
    with pytest.raises(ConfigurationError, match="T=29 ladder"):
        ema.load_state_dict({f"module.{k}": v for k, v in _gen(29).state_dict().items()})
    ema.load_shadow_state_dict(_gen(35).state_dict())


def test_a_retired_attention_checkpoint_gets_the_retrain_verdict_before_the_ladder_hint():
    model = _gen(29, attention_type="self")
    state = model.state_dict()
    retired = [k for k in state if k.endswith(ATTENTION_ARCH_VERSION_KEY)]
    assert retired, "attention_type: self must stamp its blocks"
    for key in [*retired, HORIZON_KEY]:
        del state[key]
    with pytest.raises(ConfigurationError, match=r"attention architecture v1.*retrain the arm"):
        model.load_state_dict(state)


@pytest.mark.parametrize("value", ["yes", True, 1])
def test_an_unknown_cross_horizon_policy_raises_at_build_and_in_the_audit(value):
    with pytest.raises(ConfigurationError, match=CROSS_HORIZON_KNOB):
        _gen(29, **{CROSS_HORIZON_KNOB: value})
    assert any(
        CROSS_HORIZON_KNOB in d for d in backbone_kwargs_defects({CROSS_HORIZON_KNOB: value})
    )


def test_the_cross_horizon_policy_is_stamped_in_the_mechanism_record():
    assert backbone_kwargs_defects({CROSS_HORIZON_KNOB: "allow"}) == []
    model = _gen(29, **{CROSS_HORIZON_KNOB: "allow"})
    inner = getattr(model.backbone, "backbone", model.backbone)
    inner.mechanism_record = {}  # complex_unet keeps no record of its own
    assert model.mechanism_record["generator"][CROSS_HORIZON_KNOB] == "allow"
    assert _gen(29)._cross_horizon_weights == "refuse"


def test_allow_loads_an_unstamped_other_ladder_outside_a_resume_and_keeps_its_own_stamp():
    model = _gen(35, **{CROSS_HORIZON_KNOB: "allow"})
    model.load_state_dict(_unstamped(29))
    assert int(model.state_dict()[HORIZON_KEY]) == 35
