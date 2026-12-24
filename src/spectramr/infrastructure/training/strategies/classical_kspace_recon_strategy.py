"""Grade a classical k-space reconstruction on the cold-diffusion cohort's validation path.

A classical solver (``backbone_type: classical_sense``) sits in the generator's
backbone seat and has no weights, so there is nothing to step. This strategy is the
diffusion strategy with that fact declared: it builds no optimizer, and the run is
graded with ``--validate-only`` on the cohort's masks, ladder, reverse loop and metrics.
"""

from __future__ import annotations

from typing import ClassVar

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

__all__ = ["ClassicalKSpaceReconStrategy"]


class ClassicalKSpaceReconStrategy(DiffusionTrainingStrategy):
    """The diffusion strategy's validation, for a generator whose backbone is a solver."""

    #: Builds no optimizer: nothing is stepped (:mod:`spectramr.core.parameter_free`).
    builds_no_optimizer: ClassVar[bool] = True

    def _setup_strategy_specific_components(self) -> None:
        super()._setup_strategy_specific_components()
        generator = unwrap_model(self.env.generator)
        if getattr(generator, "classical_solver", None) is None:
            raise ConfigurationError(
                "ClassicalKSpaceReconStrategy grades a weightless solver, but "
                f"{type(generator).__name__} was built on a network backbone. Declare a "
                "classical model_kwargs.backbone_type (classical_sense), or use the "
                "diffusion strategy."
            )
