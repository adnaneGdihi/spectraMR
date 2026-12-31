"""Built-in steps of the chain table that have no other home: geometry, augmentation, encoding."""

import functools
import logging
from typing import Any

from spectramr.data.chain import chain_steps, physics_stage
from spectramr.data.chain.chain_compose import _has_spatial_transform
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.image_stage import build_image_stage
from spectramr.data.chain.registry import build_transform, get_transform
from spectramr.data.chain.resample_dispatch import (
    build_crop_or_pad_transform,
    build_resample_transform,
)
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.stage_constants import AUGMENTATION_NAME

logger = logging.getLogger(__name__)


class ChainBuildState:
    """What the rows of one chain build share: the augmentation Compose, built once."""

    def __init__(self, config: TransformChainConfig) -> None:
        self._config = config

    @functools.cached_property
    def augmentations(self) -> Any:
        return chain_steps._build_augmentations(self._config)


def _mount_head_augmentation(
    transforms: list, config: TransformChainConfig, *, chain: str
) -> None:
    """The declared operator-consistent augmentation, before the coil subset and whitening.

    ``data.processing.transforms`` runs after the whitening and the normalisation, which would
    put the raw-unit ``sigma`` after both; the builder therefore mounts the entry here.

    Raises:
        ValueError: more than one entry is declared.
    """
    entries = [kwargs for name, kwargs in config.extra_transforms if name == AUGMENTATION_NAME]
    if len(entries) > 1:
        raise ValueError(f"{AUGMENTATION_NAME} may be declared once, got {len(entries)} entries.")
    if entries and chain != "TRAIN":
        logger.info(
            "[TRANSFORM] %s: %s applies to the train chain only; not mounted.",
            chain,
            AUGMENTATION_NAME,
        )
    elif entries:
        transforms.append(build_transform(AUGMENTATION_NAME, **entries[0]))


def _append_spatial_consistency(
    transforms: list, config: TransformChainConfig
) -> None:
    """Force every image of a subject onto one affine (TorchIO origin-mismatch guard)."""
    transforms.append(chain_steps._build_spatial_consistency_transform())


def _append_multi_echo(transforms: list, config: TransformChainConfig) -> None:
    """Check the channel axis against the per-echo TE list, once the channel dim is stable."""
    transforms.append(PLANE.twin("BundleMultiEcho")(complex_channels=config.complex_images))


def _append_resample(transforms: list, config: TransformChainConfig) -> None:
    """``data.resample.*`` when enabled, else resample onto the first subject's affine."""
    resample_t = build_resample_transform(config)
    if resample_t is None:
        resample_t = PLANE.twin("_ResampleToReferenceTransform")()
    transforms.append(resample_t)


def _append_spatial_size(transforms: list, config: TransformChainConfig) -> None:
    """K-space truncation, the acquired-extent stamp, then crop-or-pad or the minimum size.

    The crop is built first because the stamp refuses to follow one.
    """
    crop_t = build_crop_or_pad_transform(config)
    chain_steps._append_kspace_truncation(transforms, config)
    chain_steps._append_extent_stamp(transforms, config, crop_t)
    if crop_t is None:
        crop_t = PLANE.twin("_EnsureMinimumSpatialSize")(config.patch_size)
    transforms.append(crop_t)


def _append_augmentations(
    transforms: list, config: TransformChainConfig, state: ChainBuildState
) -> None:
    """The arm's augmentations, and the padded-slice guard behind a spatial one."""
    augmentations = state.augmentations
    if not augmentations:
        return
    transforms.append(augmentations)
    logger.info(f"[AUGMENTATION] {len(augmentations.transforms)} augmentations added")
    if config.stamp_acquired_extent and _has_spatial_transform(augmentations):
        transforms.append(PLANE.twin("RefuseSpatialAugmentationOfPaddedSlice")())


def _append_physics_sync(
    transforms: list, config: TransformChainConfig, state: ChainBuildState
) -> None:
    """The k-space sync, on the same predicate in both chains: something before it changed ``input``.

    That is the augmentation Compose, or a declared transform registered at the augmentation slot
    that modifies ``input``; without the sync the mask would undersample the unchanged k-space.
    """
    changed = bool(state.augmentations) or _declared_augmentation_changes_input(config)
    physics_stage._append_physics_sync(transforms, config, changed)


def _declared_augmentation_changes_input(config: TransformChainConfig) -> bool:
    for name, _kwargs in config.extra_transforms:
        entry = get_transform(name)
        if entry.placement is StagePlacement.AUGMENTATION and "input" in entry.modifies:
            return True
    return False


def _append_image_normalization(
    transforms: list, config: TransformChainConfig
) -> None:
    """Image normalization as the arm's :class:`NormalizationPlan` resolved it."""
    spec = config.normalization.image
    if spec is not None and spec.enabled:
        transforms.append(build_image_stage(spec, config))


def _append_graph_encoding(transforms: list, config: TransformChainConfig) -> None:
    """Grid k-space to graph node features (``graph_encoding``)."""
    transforms.append(PLANE.twin("GraphEncodingTransform")(**config.graph_config))


def _append_val_debug_stats(transforms: list, config: TransformChainConfig) -> None:
    """Probe statistics of the validation input."""
    transforms.append(PLANE.twin("_ValDebugStats")())


def _append_subject_sync(transforms: list, config: TransformChainConfig) -> None:
    """Re-bind ``Subject.__dict__`` so the sampler and attribute reads see this chain's output."""
    transforms.append(PLANE.twin("_SyncSubjectAttributes")())
