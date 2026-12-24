r"""Grade a parameter-free method on k-space sampled off the grid, against a reference image.

The batch holds samples ``[B, C, M]`` with their trajectory, density weights and coil maps
(``data.dataset_type: noncartesian_samples``), so the grid-shaped preparation of the image strategies
does not apply. The run is ``--validate-only``: there is nothing to train.

**The score ignores one factor per image.** Density compensated gridding fixes the peak of its point
spread function, not the brightness of the object, so its scale depends on the sampling. Every method
is therefore scored after the real factor :math:`a` that minimises :math:`\| a |x| - r \|`, both images
divided by the peak of the reference :math:`r`; ``val_image_scale`` reports :math:`a`, which is 1 for a
method that returns the object's own units.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.utils.metric_transform import image_magnitude
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.interfaces.bottleneck import scored_reconstruction

from .base import BaseTrainingStrategy
from .mixins.solve_report import SolveReportMixin

__all__ = ["NonCartesianReconStrategy", "scale_fitted"]


def scale_fitted(
    image: torch.Tensor, reference: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(image, reference, factor)`` of magnitudes ``[B, 1, H, W]``: the pair with each reference's
    peak at 1 and the image fitted to it, and the factors ``[B]`` before that division."""
    if image.shape != reference.shape:
        raise ValueError(
            f"the reconstruction is {tuple(image.shape)} and its reference {tuple(reference.shape)}; "
            "data.sampling.patch_size must not exceed the image size, or the reference is padded."
        )
    dims = (1, 2, 3)
    tiny = torch.finfo(image.dtype).tiny
    factor = (image * reference).sum(dims) / image.square().sum(dims).clamp_min(tiny)
    peak = reference.amax(dims, keepdim=True).clamp_min(tiny)
    return image * factor.view(-1, 1, 1, 1) / peak, reference / peak, factor


class NonCartesianReconStrategy(SolveReportMixin, BaseTrainingStrategy):
    """Validation of ``classical_recon``'s off-grid methods."""

    #: Builds no optimizer: nothing is stepped (:mod:`spectramr.core.parameter_free`).
    builds_no_optimizer: ClassVar[bool] = True
    inference_requires: ClassVar[str | None] = (
        "Its generator requires the trajectory and coil maps beside the samples, which infer "
        "does not pass."
    )
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="noncartesian_recon",
        workflows=frozenset({Regime.STRUCTURAL}),
        tasks=frozenset({Task.RECONSTRUCTION}),
        emitted_metrics=frozenset({"val_loss", "val_image_scale"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )
    #: validation_step feeds the samples as loaded.
    prepares_model_input: ClassVar[bool] = False
    #: There is no objective: ``val_loss`` is the NMSE of the scored pair.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False
    parallel_compat = frozenset()

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        generator = unwrap_model(self.env.generator)
        if getattr(type(generator), "reads_acquisition", False) is not True:
            raise ConfigurationError(
                "NonCartesianReconStrategy hands its model samples, a trajectory and coil maps, and "
                f"{type(generator).__name__} does not read them. Use model_type: classical_recon."
            )

    def _compute_losses_impl(self, input_batch=None, target_batch=None, epoch=0, **kwargs) -> dict:
        raise ConfigurationError(
            "NonCartesianReconStrategy grades a parameter-free method; run it with --validate-only."
        )

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """The configured metrics of one batch, after the scale fit of the module's docstring."""
        if (declared := self.config.model.in_channels) != 2 * input_batch.shape[1]:
            raise ValueError(
                f"model.in_channels is {declared}, and the samples have {input_batch.shape[1]} coils: "
                f"set it to {2 * input_batch.shape[1]}."
            )
        generator = self.env.generator
        generator.eval()
        with torch.no_grad():
            with scored_reconstruction():
                image = generator(
                    input_batch,
                    sensitivity_maps=batch_data.get("coil_maps"),
                    k_trajectory=batch_data.get("trajectory"),
                    dcf=batch_data.get("dcf"),
                )
            image, reference, factor = scale_fitted(image_magnitude(image), target_batch)
        self._last_visual_pred, self._last_visual_target = image, reference
        scores = self.validation_metrics_computer.compute(image, reference)
        error = (image - reference).square().sum((1, 2, 3)) / reference.square().sum((1, 2, 3))
        return {
            **{f"val_{name}": value for name, value in scores.items()},
            "val_loss": error.mean(),
            "val_image_scale": factor.mean(),
        }
