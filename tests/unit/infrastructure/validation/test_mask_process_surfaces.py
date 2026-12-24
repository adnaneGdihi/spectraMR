"""The undersampling blocks an arm resolves into a mask process."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.validation.mask_process_surfaces import (
    KSPACE_GENERATOR_MODEL_TYPES,
    mask_process_surfaces,
)


def _settings(model_type: str, *, ladder=None, model_kwargs=None):
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs=model_kwargs),
        undersampling="block",
        training=SimpleNamespace(scoring_ladder=ladder),
    )


def test_the_model_types_are_the_registered_names_of_the_kspace_generator():
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    names = {
        name
        for name, entry in MODEL_REGISTRY.items()
        if isinstance(entry.get("class"), type)
        and issubclass(entry["class"], KSpaceColdDiffusionGenerator)
    }
    assert names == KSPACE_GENERATOR_MODEL_TYPES


def test_the_generator_resolves_undersampling_with_its_model_kwargs():
    got = mask_process_surfaces(_settings("kspace_cold_diffusion", model_kwargs={"seed": 1}))
    assert got == [("undersampling", "block", {"seed": 1})]


def test_a_ladder_baseline_resolves_only_its_ladder_block():
    ladder = SimpleNamespace(undersampling="ladder_block")
    got = mask_process_surfaces(_settings("fdb_baseline", ladder=ladder))
    assert got == [("training.scoring_ladder.undersampling", "ladder_block", None)]


def test_an_arm_that_builds_no_mask_process_has_no_surface():
    assert mask_process_surfaces(_settings("score_field_unet")) == []
