"""The one stage table that builds both the train and the val transform chain.

Each row names its slot (:class:`StagePlacement`), the chains it applies to, a condition
on the config and the step that appends its transforms; :func:`build_transform_chain`
walks the slots in order and, after the rows of each slot, mounts the declared
``data.processing.transforms`` entries registered at that slot.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from operator import attrgetter
from typing import Any

from spectramr.data.chain import (
    chain_coil_steps,
    chain_layout_steps,
    chain_steps,
    noise_gate_plan,
    physics_stage,
)
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.stages import (
    ROLES,
    StagePlacement,
    TransformStage,
    placement_index,
)
from spectramr.data.plane_spec.stage_constants import AUGMENTATION_NAME

P = StagePlacement
_TRAIN = frozenset({"train"})
_VAL = frozenset({"val"})

_LABELS = {role: {"chain": role.upper()} for role in ROLES}

STAGE_TABLE: tuple[TransformStage, ...] = (
    # Sidecar readers need the source path, which a geometric op discards.
    TransformStage("metadata", P.METADATA, chain_steps._append_metadata_transforms),
    TransformStage(
        "operator_consistent_augmentation",
        P.HEAD_AUGMENTATION,
        chain_layout_steps._mount_head_augmentation,
        role_kwargs=_LABELS,
        mounts=(AUGMENTATION_NAME,),
    ),
    TransformStage("svd_compression", P.COIL_COMPRESS, chain_coil_steps._append_svd_compression),
    TransformStage(
        "coil_subset",
        P.COIL_SELECT,
        chain_coil_steps._append_coil_subset,
        role_kwargs={"train": {"train": True}, "val": {"train": False}},
        mounts=("coil_dropout", "coil_subset"),
    ),
    TransformStage(
        "coil_whitening",
        P.COIL_WHITEN,
        chain_coil_steps._append_coil_whitening,
        mounts=("coil_whitening",),
    ),
    TransformStage(
        "multi_echo",
        P.GEOMETRY,
        chain_layout_steps._append_multi_echo,
        condition=attrgetter("multi_echo_enabled"),
    ),
    TransformStage("resample", P.GEOMETRY, chain_layout_steps._append_resample),
    # Drops the positions of the files, so whatever reads them comes before it.
    TransformStage(
        "spatial_consistency", P.GEOMETRY, chain_layout_steps._append_spatial_consistency
    ),
    TransformStage("spatial_size", P.GEOMETRY, chain_layout_steps._append_spatial_size),
    TransformStage("coil_layout", P.COIL_LAYOUT, chain_coil_steps._append_coil_layout),
    TransformStage(
        "augmentation",
        P.AUGMENTATION,
        chain_layout_steps._append_augmentations,
        roles=_TRAIN,
        takes_state=True,
    ),
    TransformStage(
        "physics_sync",
        P.PHYSICS_SYNC,
        chain_layout_steps._append_physics_sync,
        takes_state=True,
    ),
    # One row: the scale is measured on full k-space, so the mask must follow it.
    TransformStage(
        "kspace_normalize_then_mask", P.MASK, chain_steps._append_kspace_norm_and_physics
    ),
    TransformStage(
        "rss_image_after_mask",
        P.COIL_COMBINE_AFTER_MASK,
        chain_coil_steps._append_rss_image_after_masking,
    ),
    TransformStage(
        "kept_measurement_check",
        P.MEASUREMENT_CHECK,
        chain_coil_steps._append_kept_measurement_check,
        roles=_VAL,
    ),
    # Clips the background on un-normalized magnitudes, so it precedes the normalizer.
    TransformStage(
        "noise_gate",
        P.IMAGE_NORMALIZE,
        noise_gate_plan.append_noise_gate,
        condition=attrgetter("noise_gate.keys"),
    ),
    TransformStage(
        "image_normalization", P.IMAGE_NORMALIZE, chain_layout_steps._append_image_normalization
    ),
    TransformStage(
        "graph_encoding",
        P.ENCODE,
        chain_layout_steps._append_graph_encoding,
        condition=attrgetter("enable_graph_encoding"),
        mounts=("graph_encoding",),
    ),
    TransformStage(
        "val_debug_stats", P.DEBUG, chain_layout_steps._append_val_debug_stats, roles=_VAL
    ),
    TransformStage(
        "final_spatial_consistency",
        P.FINAL_GEOMETRY,
        chain_layout_steps._append_spatial_consistency,
    ),
    TransformStage("coordinate_grid", P.COORDINATES, chain_steps._append_coordinate_grid_transform),
    # Image to k-space bridge, on the final magnitude image.
    TransformStage("image_undersampling", P.BRIDGE, physics_stage._append_image_undersampling),
    TransformStage("subject_sync", P.SYNC, chain_layout_steps._append_subject_sync),
)


def resolve_stages(
    role: str, table: tuple[TransformStage, ...] = STAGE_TABLE
) -> tuple[TransformStage, ...]:
    """The rows of ``table`` that apply to ``role``, in slot order (table order within a slot).

    Raises:
        ValueError: ``role`` names no chain, or two rows share a name.
    """
    if role not in ROLES:
        raise ValueError(
            f"Unknown transform chain role {role!r}; expected one of {list(ROLES)}."
        )
    names = [stage.name for stage in table]
    if len(set(names)) != len(names):
        raise ValueError(f"Transform stage names repeat: {sorted(names)}.")
    rows = [stage for stage in table if role in stage.roles]
    return tuple(sorted(rows, key=lambda stage: placement_index(stage.placement)))


#: The ``ChainStep.slot`` of the declared ``data.processing.transforms`` entries of a slot.
DECLARED_SLOT = "declared"


@dataclass(frozen=True)
class ChainStep:
    """What one row (or a slot's declared entries) appended: ``declared`` holds the entries'
    ``(name, declared kwargs)`` in the order of ``transforms`` and is empty for a row."""

    slot: str
    placement: StagePlacement
    transforms: tuple
    declared: tuple = ()


def walk_chain(
    config: TransformChainConfig,
    role: str,
    table: tuple[TransformStage, ...] = STAGE_TABLE
) -> Iterator[ChainStep]:
    """The steps of the ``role`` chain in chain order, each with the transforms it appended.

    Raises:
        ValueError: ``role`` names no chain.
    """
    rows = resolve_stages(role, table)
    owned = frozenset(name for stage in table for name in stage.mounts)
    by_slot: dict[StagePlacement, list[TransformStage]] = {p: [] for p in StagePlacement}
    for stage in rows:
        by_slot[stage.placement].append(stage)
    state = chain_layout_steps.ChainBuildState(config)
    transforms: list = []
    for placement, slot_rows in by_slot.items():
        for stage in slot_rows:
            if stage.applies(role, config):
                start = len(transforms)
                stage.build(transforms, config, role, state)
                yield ChainStep(stage.name, placement, tuple(transforms[start:]))
        if config.extra_transforms:
            start, declared = len(transforms), []
            chain_steps._append_registry_transforms(
                transforms, config, role.upper(), placement, owned, declared
            )
            if declared:
                added = tuple(transforms[start:])
                yield ChainStep(DECLARED_SLOT, placement, added, tuple(declared))


def build_transform_chain(
    config: TransformChainConfig,
    role: str,
    table: tuple[TransformStage, ...] = STAGE_TABLE
) -> Any:
    """The chain for ``role`` (``"train"`` or ``"val"``).

    Raises:
        ValueError: ``role`` names no chain.
    """
    return chain_from_steps(walk_chain(config, role, table))


def chain_from_steps(steps: Iterable[ChainStep]) -> Any:
    """The chain a ``walk_chain`` walk built, composed in step order."""
    return _compose_copying_once([t for step in steps for t in step.transforms])


__all__ = [
    "DECLARED_SLOT",
    "STAGE_TABLE",
    "ChainStep",
    "build_transform_chain",
    "chain_from_steps",
    "resolve_stages",
    "walk_chain",
]
