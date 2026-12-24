r"""Rung-scored mode of the score-SDE engine: DSM for a score prior in a cold backbone seat.

The cold-diffusion generator carries a score-prior backbone (``score_prior``, e.g.
``backbone_type: score_mri``). Its network is trained here by denoising score matching on
:math:`x_0 = S^H F^H T`, the SENSE image of the cohort's own k-space target with maps estimated
on that target by the strategy's calibration owner, so the prior models exactly the image the
cohort scores. Only ``_compute_losses_impl`` is taken over: validation stays on the cold
cascade, which reaches the backbone through the generator forward (``owns_validation`` is
False). The loss is :math:`\lVert D - x_0\rVert^2/\sigma^2`, Song's
:math:`\lambda(\sigma)=\sigma^2` weighting of the score loss.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch.distributed as dist
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from spectramr.core.module_utils import uncompiled
from spectramr.data.batch_types import read_batch_field
from spectramr.data.normalization.loader_state import LoaderNormalization, loader_normalization
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex
from spectramr.infrastructure.training.strategies.score_sde_config import (
    validate_score_prior_config,
)
from spectramr.infrastructure.training.strategies.score_sde_engine import (
    _flatten_depth,
    dsm_losses,
    refuse_overridden_hooks,
)
from spectramr.models.diffusion.score_sde.ve_parameterization import SCORE_MRI_TIME_SCALE

if TYPE_CHECKING:
    from spectramr.models.generators.score_mri_backbone import ScoreMRIBackbone

__all__ = ["RungScoredEngine", "SenseCombinedTarget", "build_rung_scored_engine"]

#: The only strategy step rung-scored mode takes over.
_HOOKED = ("_compute_losses_impl",)


class SenseCombinedTarget:
    """``x_0 = S^H F^H T`` from the cohort batch's own target; no second manifest."""

    def __init__(self, prior: ScoreMRIBackbone) -> None:
        self.prior = prior

    def __call__(self, strategy: Any, target_batch: Tensor, batch_data: Any) -> Tensor:
        del batch_data
        target = _flatten_depth(target_batch).float()
        h, w = target.shape[-2:]
        # The calibration owner reads compressed k-space itself; clean_image decompresses.
        maps = strategy._estimate_smaps_from_acs(interleaved_to_complex(target), h, w)
        return self.prior.clean_image(target, maps)


class RungScoredEngine:
    """DSM on a score-prior backbone's network; validation is the cold cascade's."""

    owns_validation: ClassVar[bool] = False

    def __init__(self, prior: ScoreMRIBackbone, clean_source: SenseCombinedTarget) -> None:
        self.prior = prior
        self.sde = prior.sde
        self.clean_source = clean_source

    def describe(self) -> dict[str, Any]:
        """Declared-and-applied objective, stamped into the snapshot provenance."""
        return {
            "mode": "rung_scored",
            "sde_type": "vesde",
            "sigma_min": self.sde.sigma_min,
            "sigma_max": self.sde.sigma_max,
            "parameterization": "denoiser, score = (D - x_t) / sigma^2",
            "time_conditioning": f"t * {SCORE_MRI_TIME_SCALE}",
            "weighting": "lambda(sigma)=sigma^2 (score) == ||D-x0||^2/sigma^2",
            "clean_image": f"{type(self.clean_source).__name__}: S^H F^H target, maps on target",
            "validation": "cold cascade through the generator forward",
        }

    def losses(self, strategy: Any, target_batch: Tensor, batch_data: Any) -> dict[str, Tensor]:
        """The weighted DSM loss on ``x_0`` built from this batch's target."""
        verdict = loader_normalization(batch_data, read_batch_field(batch_data, "kspace_scale"))
        if verdict is not LoaderNormalization.APPLIED:
            raise ConfigurationError(
                "The score-prior engine trains on the loader-normalised target and bypasses the "
                f"strategy's fallback normaliser, but this batch reads as {verdict.value!r}. "
                "Declare the k-space normalisation transform under data.processing."
            )
        clean = self.clean_source(strategy, target_batch, batch_data)
        return dsm_losses(
            strategy, clean, self.sde, self.prior.denoise, self.describe(), sigma_weighted=True
        )


def build_rung_scored_engine(strategy: Any, prior: ScoreMRIBackbone) -> RungScoredEngine:
    """The rung-scored engine for ``prior``; raise on any config or wrapper it cannot honour."""
    refuse_overridden_hooks(strategy, _HOOKED)
    if (
        isinstance(uncompiled(strategy.generator_model), DistributedDataParallel)
        and dist.is_initialized()
        and dist.get_world_size() > 1
    ):
        raise ConfigurationError(
            "The score-prior engine calls the backbone's network outside the DDP wrapper's "
            "forward, so its gradients would not be all-reduced; run it single-process or "
            "under the DeepSpeed strategy."
        )
    validate_score_prior_config(strategy.config)
    return RungScoredEngine(prior, SenseCombinedTarget(prior))
