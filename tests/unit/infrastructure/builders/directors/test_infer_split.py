"""The inference loader points both halves at the synthesized index and refuses a chain mismatch."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.acceleration import AccelerationConfigSchema
from spectramr.config.schemas.data import DataModesSchema, ModeConfigSchema
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.infrastructure.builders.directors.infer_split import (
    MASKING_TRANSFORMS,
    config_for_inference,
    masking_transforms,
)

INDEX = "/tmp/synth/inference_index.json"


@pytest.fixture(scope="module")
def arm():
    from tests.fixtures.self_supervised_batches import load_arm

    return load_arm("ei_multicoil_m4raw_r4")


def _with_sampling(config, sampling):
    modes = DataModesSchema(infer=ModeConfigSchema(input_sampling=sampling)) if sampling else None
    return config.model_copy(update={"data": config.data.model_copy(update={"modes": modes})})


def _undersampled(config, acceleration: float):
    block = AccelerationConfigSchema(base_acceleration=acceleration)
    return config.model_copy(update={"undersampling": block})


def test_config_for_inference_points_both_halves_at_synth_index(arm):
    cfg = config_for_inference(_with_sampling(arm, "acquired"), INDEX)
    source = cfg.data.source
    assert source.index_path == INDEX
    assert source.validation_index_path == INDEX
    assert source.test_index_path is None
    assert cfg.data.enable_test_split is False
    assert (cfg.validation.loader.num_batches, cfg.validation.loader.num_samples) == (None, None)


def test_the_inference_copy_reads_the_inputs_in_place(arm):
    """No node-local staging: the coverage check compares served paths with the listed inputs."""
    assert arm.data.staging.mode != "off", "the fixture arm stages; the test needs that"
    cfg = config_for_inference(_with_sampling(arm, "acquired"), INDEX)
    assert cfg.data.staging.mode == "off"
    assert arm.data.staging.mode != "off"


def test_the_original_config_is_untouched(arm):
    before = arm.data.source.model_dump()
    config_for_inference(_with_sampling(arm, "acquired"), INDEX)
    assert arm.data.source.model_dump() == before


def test_undeclared_input_sampling_raises(arm):
    with pytest.raises(ValueError, match="input_sampling"):
        config_for_inference(_with_sampling(arm, None), INDEX)


def _without_masking_transforms(config):
    processing = config.data.processing
    kept = [t for t in (processing.transforms or []) if t.name not in MASKING_TRANSFORMS]
    data = config.data.model_copy(
        update={"processing": processing.model_copy(update={"transforms": kept})}
    )
    return config.model_copy(update={"data": data})


def test_retrospective_needs_an_undersampling_factor(arm):
    with pytest.raises(ValueError, match="retrospective"):
        config_for_inference(
            _with_sampling(_without_masking_transforms(arm), "retrospective"), INDEX
        )


def test_acquired_drops_every_mask_from_the_inference_copy(arm):
    cfg = config_for_inference(_with_sampling(_undersampled(arm, 4.0), "acquired"), INDEX)
    assert cfg.undersampling.base_acceleration == 1.0
    assert not masking_transforms(cfg)


def test_acquired_clears_the_loader_mask_pattern_so_the_chain_builds(arm):
    block = AccelerationConfigSchema(
        base_acceleration=4.0, mask_direction="phase", sampling_pattern="variable_density_1d"
    )
    data = arm.data.model_copy(update={"trajectory": "cartesian"})
    config = _with_sampling(arm.model_copy(update={"undersampling": block, "data": data}), "acquired")
    copy = config_for_inference(config, INDEX)
    chain = chain_config_from_settings(copy)
    assert (chain.acceleration, chain.sampling_pattern) == (1.0, None)
    assert config.undersampling.sampling_pattern == "variable_density_1d"


def test_retrospective_accepts_an_undersampled_arm(arm):
    cfg = config_for_inference(_with_sampling(_undersampled(arm, 4.0), "retrospective"), INDEX)
    assert cfg.data.source.index_path == INDEX


def test_acquired_refuses_a_target_scale_on_a_non_invariant_domain(arm):
    processing = arm.data.processing.model_copy(
        update={"kspace_scale_domain": "kspace", "kspace_scale_reference": "target"}
    )
    cfg = arm.model_copy(update={"data": arm.data.model_copy(update={"processing": processing})})
    with pytest.raises(ValueError, match="kspace_scale_reference"):
        config_for_inference(_with_sampling(cfg, "acquired"), INDEX)


def _keeping_measurement(config):
    coils = config.data.coils.model_copy(update={"keep_measurement": "validation"})
    return config.model_copy(update={"data": config.data.model_copy(update={"coils": coils})})


def test_acquired_keeps_the_file_measurement(arm):
    # Rewritten on purpose: the refusal became the acquired-input route (prospective-scan branch).
    config = _with_sampling(_undersampled(_keeping_measurement(arm), 4.0), "acquired")
    copy = config_for_inference(config, INDEX)
    assert copy.data.coils.keep_measurement == "acquired"
    assert copy.undersampling.base_acceleration == 1.0
    assert config.data.coils.keep_measurement == "validation", "the caller's config was edited"


def test_acquired_without_a_kept_measurement_stays_off(arm):
    copy = config_for_inference(_with_sampling(_undersampled(arm, 4.0), "acquired"), INDEX)
    assert copy.data.coils.keep_measurement == "off"


def _with_twin_transform(config):
    twin = config.physics.digital_twin.model_copy(update={"apply_as_transform": True})
    physics = config.physics.model_copy(update={"digital_twin": twin})
    return config.model_copy(update={"physics": physics})


@pytest.mark.parametrize("keep", [False, True], ids=["off", "kept"])
def test_acquired_refuses_the_digital_twin_degradation(arm, keep):
    config = _keeping_measurement(arm) if keep else arm
    with pytest.raises(ValueError, match="apply_as_transform"):
        config_for_inference(_with_sampling(_with_twin_transform(config), "acquired"), INDEX)


@pytest.mark.parametrize("trajectory", ["radial", "spiral"])
def test_acquired_refuses_a_simulated_non_cartesian_trajectory(arm, trajectory):
    data = arm.data.model_copy(update={"trajectory": trajectory})
    config = arm.model_copy(update={"data": data})
    with pytest.raises(ValueError, match=f"trajectory={trajectory!r}"):
        config_for_inference(_with_sampling(config, "acquired"), INDEX)


def test_a_retrospective_input_cannot_carry_the_acquired_value(arm):
    coils = arm.data.coils.model_copy(update={"keep_measurement": "acquired"})
    config = arm.model_copy(update={"data": arm.data.model_copy(update={"coils": coils})})
    with pytest.raises(ValueError, match="retrospective"):
        config_for_inference(_with_sampling(_undersampled(config, 4.0), "retrospective"), INDEX)


def test_retrospective_keeps_a_kept_measurement(arm):
    config = _with_sampling(_undersampled(_keeping_measurement(arm), 4.0), "retrospective")
    assert config_for_inference(config, INDEX).data.coils.keep_measurement == "validation"
