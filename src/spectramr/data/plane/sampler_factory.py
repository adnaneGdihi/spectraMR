"""Phase 5 — sampler factory for TorchIO sampler variants.

Dispatches ``data.modes.<mode>.sampler.type`` to one of:

- ``"uniform"`` → :class:`torchio.data.UniformSampler` (random patches).
  This is the legacy default and what most existing YAMLs implicitly use.
- ``"label"`` → :class:`torchio.data.LabelSampler` — class-balanced
  patches from a label map. Use to oversample minority classes
  (lesions, pathology) without rebalancing the full dataset.
- ``"weighted"`` → :class:`torchio.data.WeightedSampler` — per-voxel
  probability-map driven. Use to bias sampling toward, e.g.,
  foreground voxels via a brain mask.

The factory does NOT cover ``"full"`` (no sampler — whole-volume), nor
``"grid"`` (no patch sampler; ``spectramr infer`` refuses it),
nor ``"temporal_*"`` (no serving route yet, #778).
"""

from __future__ import annotations

import logging
from typing import Any

from spectramr.data.plane_spec.chain_classes import PLANE

logger = logging.getLogger(__name__)


def _uniform(sampler_config, patch_size: tuple, tio) -> Any:
    return tio.data.UniformSampler(patch_size=patch_size)


def _label(sampler_config, patch_size: tuple, tio) -> Any:
    label_name = getattr(sampler_config, "label_name", None)
    if label_name is None:
        raise ValueError(
            "sampler.type='label' requires sampler.label_name (caught "
            "by Pydantic validator; defensive check here)."
        )
    label_probabilities = getattr(sampler_config, "label_probabilities", None)
    return tio.data.LabelSampler(
        patch_size=patch_size,
        label_name=label_name,
        label_probabilities=label_probabilities,
    )


def _weighted(sampler_config, patch_size: tuple, tio) -> Any:
    probability_map = getattr(sampler_config, "probability_map", None)
    if probability_map is None:
        raise ValueError(
            "sampler.type='weighted' requires sampler.probability_map "
            "(caught by Pydantic validator; defensive check here)."
        )
    return tio.data.WeightedSampler(
        patch_size=patch_size,
        probability_map=probability_map,
    )


_BUILDERS = {"uniform": _uniform, "label": _label, "weighted": _weighted}

# Sampler types this factory knows how to build directly.
PATCH_SAMPLER_TYPES = set(_BUILDERS)


def build_patch_sampler(sampler_config, patch_size: tuple) -> Any:
    """Construct the sampler instance for ``sampler_config.type`` from the plane namespace.

    Args:
        sampler_config: a :class:`ModeSamplerSchema` instance carrying
            ``type``, ``samples_per_volume``, and type-specific fields.
        patch_size: spatial patch shape, threaded through to the
            TorchIO sampler constructor.

    Returns:
        A ``tio.data.PatchSampler`` subclass instance — caller wraps it
        in a ``tio.Queue`` for use in a DataLoader.

    Raises:
        ValueError: for unknown ``type`` values, or when type-specific
            required fields are missing (defensive — Pydantic validator
            should catch these earlier).
    """
    stype = getattr(sampler_config, "type", "uniform")
    if stype not in PATCH_SAMPLER_TYPES:
        raise ValueError(
            f"sampler_factory.build_patch_sampler: type={stype!r} is not a "
            f"patch sampler kind. Valid: {sorted(PATCH_SAMPLER_TYPES)}. "
            "For 'full' (no patches), bypass the queue entirely. For "
            "'grid', there is no patch sampler (spectramr infer refuses it). For "
            "'temporal_*', there is no serving route yet (#778)."
        )
    return _BUILDERS[stype](sampler_config, patch_size, PLANE.stock)


__all__ = ["PATCH_SAMPLER_TYPES", "build_patch_sampler"]
