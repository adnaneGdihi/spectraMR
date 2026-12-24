"""Registry builder for the score-prior baseline (``score_mri``).

It sits in the k-space seat ``classical_sense`` uses: the rung's compressed coil field in and
out, the rung mask as its only rung signal, and the coil maps as the ``smaps`` tensor.
:func:`score_mri_seat_defects` states that seat for the config check; the builder enforces the
part a build context can see. Kept out of ``backbone_builders.py``, which is over the
file-size ceiling.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from spectramr.models.generators.backbone_builders import BackboneBuildContext, register_backbone
from spectramr.models.generators.backbone_capabilities import (
    BackboneCapabilities,
    is_finite_positive,
)
from spectramr.models.generators.backbone_params import ScoreMRIParams
from spectramr.models.generators.score_mri_backbone import ScoreMRIBackbone

__all__ = ["score_mri_seat_defects"]


def score_mri_seat_defects(kw: Mapping[str, Any]) -> list[str]:
    """The arm-level declarations the k-space score-prior seat needs, then its knobs."""
    defects: list[str] = []
    if kw.get("force_pure_kspace") is not True:
        defects.append(
            "backbone_type: score_mri reads and writes the rung's k-space; declare "
            "force_pure_kspace: true."
        )
    if kw.get("output_residual", "none") != "none":
        defects.append(
            f"output_residual={kw['output_residual']!r} on backbone_type: score_mri: it returns "
            "the sampled k-space itself. Remove the key."
        )
    weight = kw.get("dc_weight", 1.0)
    if not (is_finite_positive(weight) and weight <= 1):
        defects.append(
            f"physics.data_consistency.weight={weight!r} on backbone_type: score_mri: the score "
            "prior's measurement weight must be a number in (0, 1]."
        )
    return defects


# Under the nested ladder the rung mask fixes the rung, so the timestep is not needed.
_SCORE_MRI = BackboneCapabilities(
    reads_timestep=False,
    reads_mask=True,
    reads_contrast=False,
    trains_by_score_matching=True,
    reads_coil_maps=True,
    knob_defects=score_mri_seat_defects,
)


@register_backbone("score_mri", capabilities=_SCORE_MRI, params=ScoreMRIParams)
def _build_score_mri(ctx: BackboneBuildContext, params: ScoreMRIParams) -> nn.Module:
    if ctx.feature_domain != "kspace":
        raise ValueError(
            "backbone_type: score_mri needs the k-space-domain bridge; set force_pure_kspace: true."
        )
    if ctx.contrast_emb_dim is None:
        raise ValueError(
            "backbone_type: score_mri sizes its time embedding at time_embedding_dim, which the "
            "build context does not carry."
        )
    return ScoreMRIBackbone(
        ctx.out_channels,
        kspace_log_scaled=ctx.kspace_log_scaled,
        width=ctx.width,
        # The generator's time_embedding_dim reaches a registered builder only as this width.
        time_dim=ctx.contrast_emb_dim,
        knobs={
            **{f"score_mri_{name}": value for name, value in params.model_dump().items()},
            "score_mri_dc_weight": 1.0 if ctx.dc_weight is None else ctx.dc_weight,
        },
    )
