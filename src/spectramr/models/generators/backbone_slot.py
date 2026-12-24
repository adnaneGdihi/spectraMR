"""The ``backbone`` child slot the generator and its bridge share.

The bridge forces its own facts onto the backbone (the build-context fields) and the generator
binds a few of its own knobs into it; a node's ``params`` may declare neither.
"""

from __future__ import annotations

import dataclasses

from spectramr.config.schemas.child_node import MIGRATED_BACKBONES
from spectramr.models.child_slots import ChildSlot
from spectramr.models.generators.backbone_builders import BackboneBuildContext

__all__ = ["BACKBONE_SLOT", "COMPLEX_UNET_BOUND", "CONTEXT_FIELDS", "GENERATOR_BOUND"]

#: The build-context fields the bridge supplies; ``kwargs`` is the flat bag the node replaces.
CONTEXT_FIELDS: frozenset[str] = frozenset(
    f.name for f in dataclasses.fields(BackboneBuildContext) if f.name != "kwargs"
)

#: Generator keys that are also fields of the params models that read them.
GENERATOR_BOUND: frozenset[str] = frozenset(
    {
        "attention_type",
        "use_complex_conv",
        "kspace_feature_norm",
        "kan_dual_domain_kwargs",
        "reference_channels",
        "radial_band_tokens_bands",
        "time_embedding_dim",
    }
)

#: The generator-owned keys ComplexUNet reads from the leftover bag, bound into it by the generator.
COMPLEX_UNET_BOUND: frozenset[str] = frozenset(
    {
        "attention_type",
        "kan_dual_domain_kwargs",
        "kspace_feature_norm",
        "kspace_geometry_gain_planes",
        "radial_band_tokens_bands",
        "radial_band_tokens_dim",
        "radial_band_tokens_max_log",
        "radial_band_tokens_rungs",
        "reference_channels",
    }
)

BACKBONE_SLOT = ChildSlot(
    registry="backbone",
    forced=CONTEXT_FIELDS | GENERATOR_BOUND,
    types=MIGRATED_BACKBONES,
    swept=False,
)
