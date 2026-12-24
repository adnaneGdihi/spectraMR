"""``--reverse-mode`` / ``--reverse-observed-input``: checked by the build's rules, then applied."""

from __future__ import annotations

import pytest

from spectramr.core.run_artifacts import reverse_override_from_lines
from spectramr.infrastructure.validation.reverse_override import (
    OBSERVED_INPUT_KNOB,
    REVERSE_MODE_KNOB,
    reverse_override_defects,
    reverse_overrides,
    with_reverse_override,
)

pytestmark = pytest.mark.unit


def _settings(tmp_path, dc_method="noise_adaptive", undersampling=None, sampler="cold_mri", **kw):
    """A cold-diffusion arm from the reference YAML; DC declared in ``physics.data_consistency``."""
    import pathlib

    import yaml

    import spectramr.config.schemas as schemas
    from spectramr.config.settings import TrainingSettings

    ref = pathlib.Path(schemas.__file__).parent / "templates" / "v1.0_reference.yaml"
    raw = yaml.safe_load(ref.read_text())
    raw["model"]["model_type"] = kw.pop("model_type", "kspace_cold_diffusion")
    raw["model"]["model_kwargs"] = {"reverse_sampling_mode": "additive", **kw}
    raw.setdefault("physics", {}).setdefault("data_consistency", {})["method"] = dc_method
    raw["training"]["diffusion"]["sampler"] = sampler
    raw["undersampling"].update(undersampling or {})
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(path))


def test_the_cli_choices_and_knobs_are_the_generators():
    from spectramr.cli.inference_dispatch_reverse import (
        REVERSE_MODE_CHOICES,
        REVERSE_OBSERVED_INPUT_CHOICES,
    )
    from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES
    from spectramr.models.diffusion.reverse_physics_constants import (
        REVERSE_PHYSICS_KEYS,
        VALID_OBSERVED_INPUT,
    )

    assert set(REVERSE_MODE_CHOICES) == VALID_REVERSE_MODES
    assert set(REVERSE_OBSERVED_INPUT_CHOICES) == VALID_OBSERVED_INPUT
    assert REVERSE_PHYSICS_KEYS["observed_input"] == OBSERVED_INPUT_KNOB


def test_an_unknown_mode_raises(tmp_path):
    """Planted: a programmatic caller bypasses argparse's choices."""
    assert "is not one of" in reverse_override_defects(_settings(tmp_path), "bogus", None)[0]


def test_measurement_under_single_call_dc_raises(tmp_path):
    """Planted: ``reverse_physics.resolve_reverse_physics`` refuses it (the loop rewrites nothing)."""
    (defect,) = reverse_override_defects(_settings(tmp_path), "single_call_dc", "measurement")
    assert "reverse_observed_input='measurement' is read only by" in defect


def test_dc_method_is_read_from_the_physics_block(tmp_path):
    """A model_kwargs-only lookup would see 'hard' and refuse a legal Wiener-DC arm."""
    assert reverse_override_defects(_settings(tmp_path), "replace_freeze_dc", "measurement") == []
    (defect,) = reverse_override_defects(
        _settings(tmp_path, "hard"), "replace_freeze_dc", "measurement"
    )
    assert "changes nothing under dc_method='hard'" in defect


@pytest.mark.parametrize(
    ("arm", "mode", "obs", "match"),
    [
        ({"reverse_refine_alpha": 0.5}, "replace_freeze_dc", None, "reverse_refine_alpha"),
        ({}, "support_ordered_dc", None, "requires reverse_support_radius"),
        ({"model_type": "standard_unet"}, "replace_freeze_dc", None, "runs none"),
        ({}, None, "state", "needs --reverse-mode"),
    ],
    ids=[
        "leftover_refine_alpha",
        "missing_support_radius",
        "not_cold_diffusion",
        "obs_without_mode",
    ],
)
def test_the_arm_s_other_reverse_keys_are_checked_against_the_new_mode(
    tmp_path, arm, mode, obs, match
):
    (defect,) = reverse_override_defects(_settings(tmp_path, **arm), mode, obs)
    assert match in defect


def test_a_t0_terminal_mode_on_a_ladder_floored_at_one_raises(tmp_path):
    """Planted: the sampler constructor's floor rule, run before any model loads."""
    floored = _settings(tmp_path, undersampling={"base_acceleration": 1.0})
    (defect,) = reverse_override_defects(floored, "replace_freeze_dc_t0", None)
    assert "floors the schedule at t=1" in defect
    opened = _settings(
        tmp_path, undersampling={"base_acceleration": 1.0, "train_identity_rung": True}
    )
    assert reverse_override_defects(opened, "replace_freeze_dc_t0", None) == []
    assert reverse_override_defects(_settings(tmp_path), "replace_freeze_dc_t0", None) == []


_POINT_MASK = {"acceleration_type": "variable_density"}


@pytest.mark.parametrize(
    ("mode", "arm", "undersampling", "match"),
    [
        ("support_ordered_dc", {"reverse_support_radius": 3}, _POINT_MASK, "no line axis"),
        ("replace_freeze_dc_t0", {}, {"base_acceleration": 1.0}, "floors the schedule at t=1"),
    ],
)
def test_the_audit_refuses_a_mode_its_process_cannot_run(tmp_path, mode, arm, undersampling, match):
    """Planted: only the sampler, first built at the first validation, used to notice."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    check = ConfigHealthChecker().check_reverse_sampling_declaration
    bad = _settings(tmp_path, undersampling=undersampling, reverse_sampling_mode=mode, **arm)
    result = check(bad)
    assert not result.passed and match in result.message
    lines = {"acceleration_type": "equispaced"}
    assert check(_settings(tmp_path, undersampling=lines, reverse_sampling_mode=mode, **arm)).passed


def test_the_override_refuses_support_order_on_a_point_mask(tmp_path):
    plain = _settings(tmp_path, undersampling=_POINT_MASK, reverse_support_radius=3)
    (defect,) = reverse_override_defects(plain, "support_ordered_dc", None)
    assert "no line axis" in defect


def test_the_floor_rule_has_one_owner():
    """The sampler constructor calls ``terminal_floor_defect``, as the override does."""
    import inspect

    from spectramr.models.diffusion import kspace_process

    source = inspect.getsource(kspace_process.PhysicsInformedColdDiffusion.__init__)
    assert "terminal_floor_defect(" in source and "min_meaningful_timestep" not in source


def test_a_score_prior_backbone_refuses_a_multi_step_loop(tmp_path):
    """Planted: a score prior runs its own chain, so only single_call_dc may call it."""
    from spectramr.models.generators.backbone_capabilities import score_prior_backbones

    arm = _settings(tmp_path, backbone={"type": sorted(score_prior_backbones())[0]})
    (defect,) = reverse_override_defects(arm, "replace_freeze_dc", None)
    assert "Declare model_kwargs.reverse_sampling_mode: single_call_dc" in defect


@pytest.mark.parametrize(
    ("sampler", "kwargs"),
    [("ddpm", {}), ("cold_mri", {"inference_sampler": "ddim"})],
    ids=["declared_training_sampler", "model_kwargs_sampler"],
)
def test_a_sampler_that_never_reads_the_mode_is_refused(tmp_path, sampler, kwargs):
    """Planted: only cold_mri receives reverse_mode, so another sampler would run its own loop."""
    arm = _settings(tmp_path, sampler=sampler, **kwargs)
    (defect,) = reverse_override_defects(arm, "replace_freeze_dc", None)
    assert "read only by the cold_mri sampler" in defect


def test_no_flag_is_no_defect_and_no_override(tmp_path):
    assert reverse_override_defects(_settings(tmp_path), None, None) == []
    assert reverse_overrides(None, None) == []


def test_the_overrides_round_trip_through_a_frozen_list():
    lines = reverse_overrides("replace_freeze_dc_t0", "measurement")
    assert lines == [
        f"model.model_kwargs.{REVERSE_MODE_KNOB}=replace_freeze_dc_t0",
        f"model.model_kwargs.{OBSERVED_INPUT_KNOB}=measurement",
    ]
    tokens = ["--override", "training.output_dir=/x"]
    for line in lines:
        tokens += ["--override", line]
    assert reverse_override_from_lines(tokens) == ("replace_freeze_dc_t0", "measurement")
    assert reverse_override_from_lines(["--override", "training.output_dir=/x"]) == (None, None)


def test_the_override_reaches_the_frozen_settings(tmp_path):
    settings = _settings(tmp_path)
    out = with_reverse_override(settings, "replace_freeze_dc_t0", "measurement")
    assert out.model.model_kwargs[REVERSE_MODE_KNOB] == "replace_freeze_dc_t0"
    assert out.model.model_kwargs[OBSERVED_INPUT_KNOB] == "measurement"
    assert settings.model.model_kwargs[REVERSE_MODE_KNOB] == "additive"
    assert with_reverse_override(settings, None, None) is settings


def test_an_illegal_override_raises_before_any_model_loads(tmp_path):
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="is not one of"):
        with_reverse_override(_settings(tmp_path), "bogus", None)
    with pytest.raises(ConfigurationError, match="is read only by"):
        with_reverse_override(_settings(tmp_path), "single_call_dc", "measurement")
