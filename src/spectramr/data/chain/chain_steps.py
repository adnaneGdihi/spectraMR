"""Steps shared by the train and val transform chains."""

import logging
from typing import Any

from spectramr.data.chain import physics_stage
from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.declared_resize import DECLARED_CHECKS
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.signal_domain import is_kspace_dataset_type

logger = logging.getLogger(__name__)


def _append_kspace_norm_and_physics(
    transforms: list, config: TransformChainConfig
) -> None:
    """Append k-space normalization, then the physics dispatch (masking).

    The scale is measured on full k-space, before any mask, so train, val and
    deploy share it; under ``kspace_scale_reference: input`` a val chain that
    masked first measured it on the undersampled input instead. Both chains
    call this one helper so the order cannot drift between them.
    """
    spec = config.normalization.kspace
    if spec.enabled:
        transforms.append(
            PLANE.twin("KSpaceNormalizationTransform")(
                percentile=spec.percentile,
                eps=spec.eps,
                log_scaling=spec.log_scaling,
                center_fraction=spec.center_fraction,
                scale_domain=spec.scale_domain,
                phase_encode_axis=spec.phase_encode_axis,
                scale_reference=spec.scale_reference,
            )
        )
        logger.info(
            f"[NORMALIZATION] K-space normalization enabled BEFORE masking "
            f"({spec.percentile:.2%} percentile on FULL k-space)"
        )
    transforms.append(physics_stage._build_physics_transform(config))


def _build_augmentations(
    config: TransformChainConfig
) -> Any:
    """The arm's augmentation Compose, or ``None`` when it declares none."""
    if config.augmentation_config is None:
        return None
    return TorchIOAugmentationFactory.build(
        config.augmentation_config,
        dataset_type=config.dataset_type,
        coil_processing_mode=config.coil_plan.mode,
        coil_combine_pending=config.coil_plan.combine_after_mask,
        declared_output=config.output_domain
    )


def _append_kspace_truncation(
    transforms: list, config: Any
) -> None:
    """Truncate every subject image to the centre of k-space; the first spatial step."""
    if config.kspace_truncation is None:
        return
    is_kspace = is_kspace_dataset_type(config.dataset_type)
    transforms.append(PLANE.twin("KSpaceTruncation")(config.kspace_truncation, is_kspace))


def _append_extent_stamp(
    transforms: list, config: Any, crop_t: Any
) -> None:
    """Stamp a twin arm's subjects with their acquired extent, before any crop or pad."""
    if not config.stamp_acquired_extent:
        return
    if crop_t is not None:
        raise ValueError(
            "data.crop_or_pad crops or pads the slice before the digital twin, which "
            "runs on whole acquisitions only; turn data.crop_or_pad off for a twin arm "
            "(a slice smaller than data.sampling.patch_size is zero-padded, and the twin "
            "runs at its native size)"
        )
    transforms.append(PLANE.twin("StampAcquiredExtent")())


def _append_registry_transforms(
    transforms: list,
    config: "TransformChainConfig",
    chain: str,
    placement: StagePlacement,
    owned: frozenset[str],
    declared: list | None = None
) -> None:
    """Append the declared ``data.processing.transforms`` entries registered at ``placement``.

    ``declared``, when given, receives ``(name, declared kwargs)`` per appended transform.

    Entries keep their YAML order within the slot. A name in ``owned`` is mounted (or
    refused) by its own table row, so it is skipped here. Mounted in both chains, so the
    model is never graded on data a declared transform did not touch; a transform registered
    ``randomness="train_only"`` is skipped in the val chain.

    The name is validated when the chain config is read; the transform objects are built
    here to keep them out of the frozen config.
    """
    if not config.extra_transforms:
        return
    from spectramr.data.chain.registry import (
        VAL_SAFE_RANDOMNESS,
        build_transform,
        get_transform,
    )

    for name, kwargs in config.extra_transforms:
        if name in owned:
            continue
        declared_kwargs = kwargs
        entry = get_transform(name)
        if entry.placement is not placement:
            continue
        randomness = entry.randomness
        if chain == "VAL" and randomness == "train_only":
            logger.info(
                "[TRANSFORM] VAL: registry transform %r skipped (randomness=train_only)", name
            )
            continue
        if chain == "VAL" and randomness not in VAL_SAFE_RANDOMNESS:
            raise ValueError(
                f"Transform {name!r} declares randomness={randomness!r}, which the "
                "validation chain cannot hold repeatably; allowed: "
                f"{sorted(VAL_SAFE_RANDOMNESS)}."
            )
        # A transform whose behaviour depends on the chain (a cache that only
        # survives in persistent val workers) names the kwarg it takes it on.
        chain_kwarg = getattr(entry.cls, "LOADER_CHAIN_KWARG", None)
        if chain_kwarg is not None:
            if chain_kwarg in kwargs:
                raise ValueError(
                    f"Transform {name!r} takes {chain_kwarg!r} from the chain builder; "
                    "remove it from data.processing.transforms."
                )
            kwargs = {**kwargs, chain_kwarg: chain}
        kwargs = _inject_chain_config_kwargs(name, entry.cls, kwargs, config)
        check = DECLARED_CHECKS.get(name)
        if check is not None:
            check(kwargs, config)
        built = build_transform(name, **kwargs)
        transforms.append(built)
        if declared is not None:
            declared.append((name, declared_kwargs))
        logger.info(
            "[TRANSFORM] %s: registry transform %r appended (kwargs=%s)",
            chain,
            name,
            sorted(kwargs),
        )


def _inject_chain_config_kwargs(name: str, cls: type, kwargs: dict, config: Any) -> dict:
    """Fill the kwargs a transform takes from the chain config (its ``CHAIN_CONFIG_KWARGS``).

    The chain config is the one owner, so a YAML entry restating such a kwarg raises.
    """
    out = dict(kwargs)
    for kwarg, (field_name, yaml_path) in (getattr(cls, "CHAIN_CONFIG_KWARGS", None) or {}).items():
        if kwarg in out:
            raise ValueError(
                f"Transform {name!r} takes {kwarg!r} from `{yaml_path}`; remove it from "
                "data.processing.transforms so that block stays its one owner."
            )
        value = getattr(config, field_name)
        if value is None:
            raise ValueError(f"Transform {name!r} requires `{yaml_path}` to be set.")
        out[kwarg] = value
    return out


def _build_spatial_consistency_transform() -> Any:
    """Build spatial consistency transform.

    Forces all images in a Subject to share the same affine matrix.
    This is critical for TorchIO Queue/Sampler which requires spatial consistency.

    Returns:
        EnsureSpatialConsistency transform
    """
    return PLANE.twin("EnsureSpatialConsistency")()


def _append_metadata_transforms(
    transforms: list, config: TransformChainConfig
) -> None:
    """Append Phase 4b / 4b-extra metadata-reading transforms.

    These must run BEFORE any spatial transform — they read sidecar
    files keyed off the source image path, which TorchIO discards
    once a geometric op runs.

    - ``LoadAcquisitionMetadata``: BIDS-JSON / DICOM / H5-attrs /
      yaml_inline → per-sample (TE/TR/TI/FA/B0) dict
    - ``LoadDWIMetadata``: .bval/.bvec siblings → b-value + bvec lists

    No-op when the corresponding config block is None / disabled.
    """
    if config.publish_acquisition_params and config.acquisition_metadata_config is None:
        raise ValueError(
            "data.expose.acquisition_params: true needs a data.acquisition_metadata block "
            "(enabled, with a source) to publish the vector from."
        )
    if config.acquisition_metadata_config is not None:
        transforms.append(
            PLANE.twin("LoadAcquisitionMetadata")(
                config.acquisition_metadata_config,
                publish_params=config.publish_acquisition_params,
            )
        )
        logger.debug(
            "[METADATA] LoadAcquisitionMetadata applied "
            f"(source={config.acquisition_metadata_config.source})"
        )

    if config.dwi_metadata_enabled:
        # Read off the declaration: a field of its own would move every arm's spec digest.
        fields = getattr(config.acquisition_metadata_config, "fields", None) or []
        loader = PLANE.twin("LoadDWIMetadata")
        transforms.append(loader(strict=config.dwi_metadata_strict, needs_vectors="bvec" in fields))
        logger.debug(f"[METADATA] LoadDWIMetadata applied (strict={config.dwi_metadata_strict})")


def _append_coordinate_grid_transform(
    transforms: list, config: TransformChainConfig
) -> None:
    """Append the Phase 4f coordinate grid transform at the tail of
    the pipeline. Runs AFTER all spatial ops so the recorded
    ``coord_resolution`` matches the final tensor shape the model sees.

    No-op when ``data.emit_coordinates.enabled`` is False.
    """
    if config.coordinate_emission_config is not None:
        transforms.append(
            PLANE.twin("CoordinateGridTransform")(config.coordinate_emission_config)
        )
        logger.debug("[COORDS] CoordinateGridTransform appended")
