"""Params of the ``score_mri`` backbone (VE-SDE score prior sampled by predictor-corrector).

Every field is required: the sampler has no defaults. The data-consistency weight is not a
param: the backbone reads ``physics.data_consistency.weight`` through the build context.
"""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["ScoreMRIParams"]


class ScoreMRIParams(BackboneParams):
    sigma_min: float
    sigma_max: float
    num_steps: int
    snr: float
    corrector_steps: int
    seed: int
    channel_mult: list[int]
