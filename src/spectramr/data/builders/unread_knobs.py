"""Data knobs a config declares that no code path reads, for the run's provenance."""

from __future__ import annotations

from typing import Any

__all__ = ["declared_unapplied_knobs"]

_CACHING_FIELDS = ("cache_dir", "staging_behavior", "cleanup_trigger")
_AUGMENTATION_UNDERSAMPLING_FIELDS = (
    "enable_kspace_undersampling_augmentation",
    "undersampling_factor_augmentation",
)
#: The one ``known_dataset`` value a loader reads (folded to ``dataset_type`` before this runs).
_FOLDED_KNOWN_DATASET = "m4raw_multicoil"


def declared_unapplied_knobs(data_config: Any) -> dict[str, Any]:
    """The explicitly set values of knobs that no code path applies.

    Nothing in ``src/spectramr`` reads them (``data.staging`` is the staging owner; ``strategy``
    and ``ram_budget_mb`` are read by ``data.readers.read_cache``), so a run that declares one
    gets no effect from it; the stamp lets a reader of the provenance tell. The undersampling
    augmentation keys duplicate ``data.image_undersampling``, which is the live owner. Only keys
    the YAML set appear, so a default never counts as a declaration.
    """
    out: dict[str, Any] = {}
    caching = data_config.caching
    for name in _CACHING_FIELDS:
        if name in caching.model_fields_set:
            out[f"data.caching.{name}"] = getattr(caching, name)
    if "return_image_domain" in data_config.model_fields_set:
        out["data.return_image_domain"] = data_config.return_image_domain
    augmentation = data_config.augmentation
    for name in _AUGMENTATION_UNDERSAMPLING_FIELDS:
        if name in augmentation.model_fields_set:
            out[f"data.augmentation.{name}"] = getattr(augmentation, name)
    if "known_dataset" in data_config.model_fields_set and (
        data_config.known_dataset != _FOLDED_KNOWN_DATASET
    ):
        out["data.known_dataset"] = data_config.known_dataset
    return out
