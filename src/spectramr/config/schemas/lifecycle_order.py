"""Legal stage order of a campaign pipeline, as data (SPEC-LIFECYCLE-001 X3).

The check that reads this table lives in ``infrastructure/orchestration/lifecycle_preflight.py``:
``config/`` may not import the strategy or operation registries (rule 5), so it can only hold the table.
"""

from collections.abc import Mapping
from types import MappingProxyType

from spectramr.config.schemas.enums import LifecycleStage

_S = LifecycleStage

# A stage with no parent: nothing else has produced weights yet.
ROOT_STAGES: frozenset[LifecycleStage] = frozenset({_S.PRETRAIN, _S.OBJECTIVE})

# Child stage -> the parent stages whose output it may take. No weight-changing stage follows
# `calibrate`, because the fitted gate or quantile would no longer describe the weights.
LEGAL_PREDECESSORS: Mapping[LifecycleStage, frozenset[LifecycleStage]] = MappingProxyType(
    {
        # Continued pretraining only; supervised weights are not a pretext initialisation.
        _S.PRETRAIN: frozenset({_S.PRETRAIN}),
        # A supervised objective starts from scratch, a pretext encoder or an earlier objective
        # (VAE then latent diffusion, a two-stage pipeline); never from adapted or calibrated weights.
        _S.OBJECTIVE: frozenset({_S.PRETRAIN, _S.OBJECTIVE}),
        # Adaptation needs task weights to adapt; it may chain after merging or more adaptation.
        _S.ADAPT: frozenset({_S.OBJECTIVE, _S.CONSOLIDATE, _S.ADAPT}),
        # Averaging or selecting weights acts on trained, possibly adapted, weights.
        _S.CONSOLIDATE: frozenset({_S.OBJECTIVE, _S.ADAPT, _S.CONSOLIDATE}),
        # Compression follows the final trained or merged weights, never calibration.
        _S.COMPRESS: frozenset({_S.OBJECTIVE, _S.ADAPT, _S.CONSOLIDATE, _S.COMPRESS}),
        # Calibration is last among weight-bearing stages; a recalibration may repeat it.
        _S.CALIBRATE: frozenset(
            {_S.OBJECTIVE, _S.ADAPT, _S.CONSOLIDATE, _S.COMPRESS, _S.CALIBRATE}
        ),
        # `tune` is `spectramr hpo`, never a stage group: it has no legal parent.
        _S.TUNE: frozenset(),
        # Probing may read any weight-bearing output (a pretext encoder included) and is terminal.
        _S.EVALUATE: frozenset(
            {_S.PRETRAIN, _S.OBJECTIVE, _S.ADAPT, _S.CONSOLIDATE, _S.COMPRESS, _S.CALIBRATE}
        ),
    }
)
