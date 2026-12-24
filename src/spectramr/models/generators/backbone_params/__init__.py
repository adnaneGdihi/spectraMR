"""One pydantic params model per migrated backbone: what ``backbone: {type, params}`` may declare.

A field left ``None`` takes the builder's own default. The generator forces the bridge's facts
(widths, domain, attention, ...) onto every backbone, so no params model declares them.
"""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams
from spectramr.models.generators.backbone_params.conv_hybrid import (
    MambaParams,
    NafNetParams,
    SwinDiffRecKANParams,
    SwinDiffRecParams,
)
from spectramr.models.generators.backbone_params.hat import HATParams
from spectramr.models.generators.backbone_params.image_domain import (
    ReferenceGuidedUNetParams,
    SenseCombinedParams,
)
from spectramr.models.generators.backbone_params.score_mri import ScoreMRIParams
from spectramr.models.generators.backbone_params.swin_vit import (
    RestormerParams,
    SwinIRParams,
    SwinTransformerParams,
    VisionTransformerParams,
)
from spectramr.models.generators.backbone_params.transformers import (
    KSpaceFormerParams,
    LineTransformerParams,
    PatchTransformerParams,
)
from spectramr.models.generators.backbone_params.unet import ComplexUNetParams, UNetParams
from spectramr.models.generators.backbone_params.unrolled import (
    ClassicalSenseParams,
    E2EVarNetParams,
    ModlParams,
)
from spectramr.models.generators.backbone_params.varnet import (
    DiffVarNetKANParams,
    DiffVarNetParams,
)

__all__ = [
    "BackboneParams",
    "ClassicalSenseParams",
    "ComplexUNetParams",
    "E2EVarNetParams",
    "ModlParams",
    "DiffVarNetKANParams",
    "DiffVarNetParams",
    "HATParams",
    "MambaParams",
    "NafNetParams",
    "KSpaceFormerParams",
    "LineTransformerParams",
    "PatchTransformerParams",
    "ReferenceGuidedUNetParams",
    "RestormerParams",
    "ScoreMRIParams",
    "SenseCombinedParams",
    "SwinDiffRecKANParams",
    "SwinDiffRecParams",
    "SwinIRParams",
    "SwinTransformerParams",
    "UNetParams",
    "VisionTransformerParams",
]
