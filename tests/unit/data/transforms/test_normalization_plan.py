"""``NormalizationPlan``: one resolution read by the chain, the audit and the run record."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.normalization.strategy import NormalizationStrategy
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.chain.stages import StagePlacement
from spectramr.infrastructure.validation.config_health.normalization import (
    NormalizationHealthChecks,
)


def _data(dataset_type: str = "m4raw", coil: str = "none", **processing) -> DataConfigSchema:
    return DataConfigSchema(
        dataset_type=dataset_type,
        processing=processing,
        coils={"processing_mode": coil},
        acquisition={"phase_encode_axis": -1, "acquired_pe_lines": 32},
    )


def test_kspace_normalization_is_placed_before_the_mask_and_wins_over_image() -> None:
    plan = NormalizationPlan.from_config(
        _data(enable_kspace_normalization=True, normalization_type="minmax", kspace_percentile=0.95)
    )
    assert plan.domain == "kspace"
    assert plan.placement is StagePlacement.MASK
    assert plan.image is None
    assert plan.kspace.percentile == 0.95


def test_image_normalization_sits_in_its_own_slot() -> None:
    plan = NormalizationPlan.from_config(_data("nifti", normalization_type="robust_percentile"))
    assert plan.domain == "image"
    assert plan.placement is StagePlacement.IMAGE_NORMALIZE
    assert plan.image.config.strategy is NormalizationStrategy.PERCENTILE


@pytest.mark.parametrize(
    ("flag", "strategy"),
    [("enable_image_normalization", "zscore"), ("enable_image_rescale", "minmax")],
)
def test_a_legacy_flag_folds_to_its_type(flag, strategy) -> None:
    plan = NormalizationPlan.from_config(_data("nifti", **{flag: True}))
    assert plan.image.config.strategy.value == strategy
    assert plan.image_type in ("standard", "minmax")


def test_both_legacy_flags_without_a_type_raise() -> None:
    data = _data("nifti", enable_image_normalization=True, enable_image_rescale=True)
    with pytest.raises(ValueError, match="Multiple image normalization"):
        NormalizationPlan.from_config(data)


def test_a_declared_type_overrides_a_legacy_flag() -> None:
    plan = NormalizationPlan.from_config(
        _data("nifti", normalization_type="percentile", enable_image_rescale=True)
    )
    assert plan.image_type == "percentile"


def test_an_unknown_type_raises() -> None:
    data = _data("nifti")
    processing = data.processing.model_copy(update={"normalization_type": "scalar"})
    config = SimpleNamespace(
        dataset_type="nifti", processing=processing, coils=data.coils, acquisition=data.acquisition
    )
    with pytest.raises(ValueError, match="Unknown normalization_type"):
        NormalizationPlan.from_config(config)


def test_the_chain_reads_the_same_plan_the_config_resolves() -> None:
    data = _data(enable_kspace_normalization=True, enable_log_scaling=True)
    assert chain_config_from_settings(data).normalization == NormalizationPlan.from_config(data)


def test_provenance_separates_declared_from_defaulted_and_is_json() -> None:
    data = _data("nifti", enable_kspace_normalization=True)
    stamp = NormalizationPlan.from_config(data).provenance()
    json.dumps(stamp)
    assert stamp["declared"] == ["enable_kspace_normalization"]
    assert "kspace_percentile" in stamp["defaulted"]
    assert stamp["before_mask"] and stamp["placement"] == "mask"
    assert stamp["roles"] == {"train": "kspace", "val": "kspace", "infer": "kspace"}


@pytest.mark.parametrize("flag", ["enable_image_normalization", "enable_image_rescale"])
def test_the_audit_refuses_what_the_chain_refuses_for_a_legacy_flag(flag) -> None:
    """The audit used to resolve the unfolded type and pass arms the chain refused."""
    data = _data("m4raw", "none", enable_kspace_normalization=False, **{flag: True})
    with pytest.raises(ValueError, match="would run on complex k-space"):
        chain_config_from_settings(data).normalization  # noqa: B018
    result = NormalizationHealthChecks().check_normalization_kspace_compatibility(
        SimpleNamespace(data=data)
    )
    assert not result.passed and result.severity == "error"


def test_a_dumped_dict_resolves_the_same_specs_but_refuses_to_stamp_provenance() -> None:
    """A dump carries every default, so it cannot say what was declared; no stamp is guessed."""
    data = _data("nifti", enable_kspace_normalization=True)
    from_dict = NormalizationPlan.from_config({"data": data.model_dump()})
    assert from_dict.kspace == NormalizationPlan.from_config(data).kspace
    assert from_dict.declared is None
    with pytest.raises(ValueError, match="model_dump"):
        from_dict.provenance()


def test_dataset_normalization_options_use_the_chain_names():
    from types import SimpleNamespace

    from spectramr.data.chain.normalization_plan import dataset_normalization_options

    processing = SimpleNamespace(
        enable_kspace_normalization=True, kspace_percentile=0.9, enable_log_scaling=False
    )
    assert dataset_normalization_options(processing) == {
        "normalize_kspace": True,
        "kspace_percentile": 0.9,
        "log_scaling": False,
    }


def test_enabled_kspace_spec_is_enabled():
    from spectramr.data.chain.normalization_plan import enabled_kspace_spec
    from spectramr.data.normalization import kspace_spec

    assert enabled_kspace_spec(percentile=0.95).enabled
    assert enabled_kspace_spec is kspace_spec.enabled_kspace_spec
