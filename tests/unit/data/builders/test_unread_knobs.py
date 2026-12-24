"""``declared_unapplied_knobs`` reports only what the YAML set, and the director stamps it."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.builders.unread_knobs import declared_unapplied_knobs

pytestmark = pytest.mark.unit


def test_defaults_declare_nothing() -> None:
    assert declared_unapplied_knobs(DataConfigSchema()) == {}


def test_each_explicitly_set_knob_is_reported_with_its_value() -> None:
    cfg = DataConfigSchema(
        caching={"strategy": "ram", "cache_dir": "/tmp/c", "staging_behavior": "full"},
    )
    # ``strategy`` is read by the reader cache now, so it is not reported.
    assert declared_unapplied_knobs(cfg) == {
        "data.caching.cache_dir": "/tmp/c",
        "data.caching.staging_behavior": "full",
    }


def test_inert_root_and_augmentation_keys_are_stamped() -> None:
    cfg = DataConfigSchema(
        return_image_domain=True,
        known_dataset="brats_sr",
        augmentation={"enable_kspace_undersampling_augmentation": True},
    )
    assert declared_unapplied_knobs(cfg) == {
        "data.return_image_domain": True,
        "data.known_dataset": "brats_sr",
        "data.augmentation.enable_kspace_undersampling_augmentation": True,
    }


def test_folded_known_dataset_is_not_stamped_as_unapplied() -> None:
    cfg = DataConfigSchema(known_dataset="m4raw_multicoil")
    assert "data.known_dataset" not in declared_unapplied_knobs(cfg)

def test_every_stamped_knob_says_declared_not_applied_in_its_schema_description() -> None:
    from spectramr.config.schemas.data.sources import CachingPolicy
    from spectramr.data.builders.unread_knobs import _CACHING_FIELDS

    fields = [CachingPolicy.model_fields[name] for name in _CACHING_FIELDS]
    assert all("Declared, not applied" in (f.description or "") for f in fields)
