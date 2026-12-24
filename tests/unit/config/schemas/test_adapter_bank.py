"""SPEC-LIFECYCLE-001 F11: ``inference.adapter_bank`` declarations, over a green characterization of today."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas import adapter_bank as ab
from spectramr.config.schemas.adapter_bank import ADAPTER_KEY_FIELD, AdapterBankConfig, AdapterKey
from spectramr.config.schemas.adapters import AdaptersConfigSchema
from spectramr.config.schemas.enums import GroupAxis

pytestmark = pytest.mark.unit

# --- green: what exists today ---------------------------------------------------------------


def test_the_top_level_adapters_key_is_the_shape_adapter_schema():
    from spectramr.config.settings import TrainingSettings

    assert set(AdaptersConfigSchema.model_fields) == {
        "pre_model",
        "post_model",
        "pre_loss_target",
        "pre_metric",
    }
    assert TrainingSettings.model_fields["adapters"].annotation in (
        AdaptersConfigSchema,
        AdaptersConfigSchema | None,
    )


def test_neither_existing_adapter_registry_selects_on_scan_metadata():
    import pathlib

    import spectramr.data.adapters.registry as data_reg
    import spectramr.models.blocks.adapters as block_pkg

    for path in (
        pathlib.Path(data_reg.__file__),
        *pathlib.Path(block_pkg.__file__).parent.glob("*.py"),
    ):
        text = path.read_text().lower()
        assert not any(w in text for w in ("scan_meta", "field_strength", "vendor")), path


def test_training_settings_has_no_inference_block_to_mount_the_bank_on():
    from spectramr.config.settings import TrainingSettings

    assert "inference" not in TrainingSettings.model_fields


# --- green: declarations --------------------------------------------------------------------


def test_the_key_fields_are_the_d12_tuple_fields():
    from spectramr.data.splits.group_labels import GroupTuple

    assert tuple(AdapterKey.model_fields) == GroupTuple._fields
    assert dict(ADAPTER_KEY_FIELD) == dict(zip(GroupAxis, GroupTuple._fields, strict=True))


def test_the_bank_config_is_frozen_and_closed():
    cfg = AdapterBankConfig(path="bank/", match_on=[GroupAxis.FIELD, "vendor"])
    assert cfg.match_on == [GroupAxis.FIELD, GroupAxis.VENDOR] and cfg.override is None
    with pytest.raises(ValidationError):
        cfg.path = "x"
    with pytest.raises(ValidationError):
        AdapterBankConfig(path="b", match_on=["field"], surprise=1)


def test_match_on_rejects_an_unknown_axis_and_an_empty_list():
    with pytest.raises(ValidationError):
        AdapterBankConfig(path="b", match_on=["scanner_colour"])
    with pytest.raises(ValidationError):
        AdapterBankConfig(path="b", match_on=[])


def test_the_key_is_hashable_and_defaults_to_unconstrained():
    assert AdapterKey(field_strength_t=3.0) == AdapterKey(field_strength_t=3.0)
    assert hash(AdapterKey()) == hash(AdapterKey())


def test_the_bank_schema_is_not_mounted():
    assert not hasattr(ab, "register_adapter")
