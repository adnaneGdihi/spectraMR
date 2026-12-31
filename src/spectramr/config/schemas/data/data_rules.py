"""Legacy-key migration, collation, contrast and derived-mode rules of DataConfigSchema."""

from typing import TYPE_CHECKING, Any

from spectramr.config.schemas.data.collation_compatibility import (
    refuse_incompatible_collation,
    strategies_accepting,
)
from spectramr.config.schemas.data.constants import CANONICAL_DATASET_TYPES
from spectramr.config.schemas.data.modes import DataModesSchema, ModeConfigSchema, ModeSamplerSchema
from spectramr.config.schemas.renames import default_knob

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema


def migrate_legacy_sizes(data: Any) -> Any:
    """Migrate legacy keys and inject M4Raw preset defaults.

    Handles:
    1. known_dataset='m4raw_multicoil' → dataset_type='m4raw' migration (G2).
    2. M4Raw preset defaults injection when dataset_type='m4raw' (S5).
    """
    if not isinstance(data, dict):
        return data

    # G2/S2: Migrate known_dataset to dataset_type
    if data.get("known_dataset") == "m4raw_multicoil" and data.get("dataset_type") not in (
        "m4raw",
    ):
        import logging

        logging.getLogger("spectramr.config.schemas.data").warning(
            "[DataConfigSchema] 'known_dataset: m4raw_multicoil' is deprecated. "
            "Use 'dataset_type: m4raw' instead. Auto-migrating."
        )
        data["dataset_type"] = "m4raw"

    # S5: M4Raw preset defaults, injected only if not set by the user; no coil mode,
    # since "svd" is refused on this route (#392). Seeded at the CANONICAL path via
    # `default_knob`: writing a folded legacy spelling beside a canonical one is refused.
    if data.get("dataset_type") in ("m4raw", "m4raw_multicoil"):
        m4raw_defaults = {
            "use_repetitions": True,
            "normalize_kspace": True,
            "kspace_percentile": 0.99,
        }
        for key, default_val in m4raw_defaults.items():
            default_knob(data, "data", key, default_val)

    return data


def validate_collation_consistency(data: "DataConfigSchema") -> None:
    """Validate collation configuration consistency with other data settings.

    Checks:
        1. If enable_slab_mode=True, warn if collation.strategy is not 'slab'
        2. If collation.strategy is explicit, it takes precedence
        3. A declared strategy is one the loader build accepts for this dataset_type
        4. A dataset_type outside CANONICAL_DATASET_TYPES (a plugin type) declares a strategy

    Raises:
        ValueError: on (3), and on (4) without slab mode; (1) only logs a warning.
    """
    import logging

    logger = logging.getLogger("spectramr.config.schemas.data")

    # Check slab mode consistency
    if data.sampling.enable_slab_mode and data.collation.strategy is not None:  # noqa: SIM102
        if data.collation.strategy != "slab":
            logger.warning(
                f"[DataConfigSchema] enable_slab_mode=True but collation.strategy='{data.collation.strategy}'. "
                f"User-specified strategy takes precedence, but consider setting collation.strategy='slab' "
                f"for consistency with enable_slab_mode."
            )

    if data.collation.strategy is not None:
        refuse_incompatible_collation(data.collation.strategy, data.dataset_type)
    # The collation auto-selection table covers the canonical types only; a plugin type names its own.
    elif not data.sampling.enable_slab_mode and data.dataset_type not in CANONICAL_DATASET_TYPES:
        raise ValueError(
            f"data.dataset_type {data.dataset_type!r} is registered out of tree, so no collation "
            "is auto-selected for it: set data.collation.strategy to one of "
            f"{strategies_accepting(data.dataset_type)}."
        )


def validate_val_whole_volume(data: "DataConfigSchema") -> None:
    """``sampling.val_whole_volume`` is read only by the NIfTI route that cuts slice windows.

    Raises:
        ValueError: It is set where nothing reads it.
    """
    served = ("nifti", "nifti_paired", "dicom")
    if data.sampling.val_whole_volume and not (
        data.sampling.enable_slice_2d and data.dataset_type in served
    ):
        raise ValueError(
            "data.sampling.val_whole_volume needs enable_slice_2d true and a dataset_type "
            f"of {served}; got enable_slice_2d={data.sampling.enable_slice_2d}, "
            f"dataset_type={data.dataset_type!r}."
        )


def validate_contrast_aware_requirements(data: "DataConfigSchema") -> None:
    """Validate that ``contrast_aware_paired`` has required contrast configs.

    The ``input_contrast`` and ``target_contrast`` fields are optional in
    the general schema but **required** when
    ``dataset_type == 'contrast_aware_paired'``.  Validating here gives a
    clear error at config-load time instead of a late crash in
    :class:`~spectramr.data.builders.dataset_instantiator.DatasetInstantiator`.

    Raises:
        ValueError: If either contrast config is missing.
    """
    if getattr(data, "dataset_type", None) == "contrast_aware_paired":
        missing = []
        if not getattr(data, "input_contrast", None):
            missing.append("input_contrast")
        if not getattr(data, "target_contrast", None):
            missing.append("target_contrast")
        if missing:
            raise ValueError(
                f"dataset_type='contrast_aware_paired' requires "
                f"{', '.join(missing)} to be set in the data config. "
                f"Each must define at least a 'name' (e.g. 'ULF_64mT') "
                f"and optionally normalization parameters."
            )
    return


def train_sampler_overrides(data: "DataConfigSchema") -> dict[str, dict[str, int]]:
    """Explicit ``data.sampling`` values the train sampler block replaced, with what applies.

    ``derived_modes`` documents the block-level precedence; this only reports it. Empty when
    the arm set nothing the block replaced.
    """
    train = data.modes.train
    if train is None:
        return {}
    explicit = data.sampling.model_fields_set
    return {
        key: {"sampling": getattr(data.sampling, key), "applied": getattr(train.sampler, key)}
        for key in ("samples_per_volume", "queue_length")
        if key in explicit and getattr(data.sampling, key) != getattr(train.sampler, key)
    }


def derived_modes(data: "DataConfigSchema") -> "DataModesSchema | None":
    """Backward-compat shim: populate ``modes.{train,val,infer,eval}``
    from legacy top-level fields when each mode is absent.

    Rules (preserve current behavior):

    - ``train``: sampler=uniform, samples_per_volume from
      ``self.sampling.samples_per_volume``, queue_length from
      ``self.sampling.queue_length``, shuffle=True.
    - ``val``:   sampler=full, shuffle=False (validation is full-volume only).
    - ``infer``: sampler=full, shuffle=False.
    - ``eval``:  sampler=full, shuffle=False, role=clean_reference.

    Augmentation is not a per-mode setting: ``data.augmentation.enabled``
    gates the train chain, and the val chain builds none.

    A user-supplied ``data.modes.<mode>`` block wins entirely —
    the validator never merges partial overrides; if you declare
    ``data.modes.train``, you declare ALL of train.

    This is intentional: silent merging of legacy + override fields
    would violate CLAUDE.md #9 (silent fallbacks forbidden) — better
    to make the precedence explicit at the block level.
    """
    # ``frozen=True`` requires model_copy/model_construct for mutation.
    # Build new ModeConfigSchemas for any absent mode, then re-build
    # ``modes`` with the populated set.

    # Bail out early when modes are already fully populated.
    if (
        data.modes.train is not None
        and data.modes.val is not None
        and data.modes.infer is not None
        and data.modes.eval is not None
    ):
        return None

    # Build each absent mode from legacy fields.
    derived_train = data.modes.train
    derived_val = data.modes.val
    derived_infer = data.modes.infer
    derived_eval = data.modes.eval

    if derived_train is None:
        derived_train = ModeConfigSchema(
            sampler=ModeSamplerSchema(
                type="uniform",
                samples_per_volume=data.sampling.samples_per_volume,
                queue_length=data.sampling.queue_length,
                shuffle=True,
            ),
        )

    if derived_val is None:
        derived_val = ModeConfigSchema(
            sampler=ModeSamplerSchema(
                type="full",
                samples_per_volume=data.sampling.samples_per_volume,
                queue_length=data.sampling.queue_length,
                shuffle=False,
            ),
        )

    if derived_infer is None:
        derived_infer = ModeConfigSchema(
            sampler=ModeSamplerSchema(type="full", shuffle=False),
        )

    if derived_eval is None:
        derived_eval = ModeConfigSchema(
            sampler=ModeSamplerSchema(type="full", shuffle=False),
            role="clean_reference",
        )

    # Rebuild the modes container (frozen → construct anew); the validator installs it.
    new_modes = DataModesSchema(
        train=derived_train,
        val=derived_val,
        infer=derived_infer,
        eval=derived_eval,
    )
    return new_modes
