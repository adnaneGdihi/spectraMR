"""Constructor body of DiffusionTrainingStrategy after the base initialiser."""

from typing import Any

import torch

from spectramr.core.curriculum import CurriculumState
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    refuse_output_range_clamp,
)
from spectramr.models.losses.computers import UnifiedDiffusionLossComputer


def initialise(self) -> None:
    #: Tall cascading-validation rows from the most recent
    #: ``validation_step``; the pipeline drains this (#697). Initialised
    #: EMPTY rather than left unset: an arm whose cascade is skipped (the
    #: image/latent-translation early-out) must publish "no rows", not a
    #: missing attribute the writer would have to `getattr`-guard --
    #: a defaulting `getattr` around a declared field is what silently
    #: disabled `rule_spatial_rank` and the SFC wrapper on #644.
    self._last_cascade_rows: list[dict[str, Any]] = []
    #: Batch 0's in-distribution rung masks and acquired lines, keyed by acceleration.
    self._twin_rung_pins: dict[float, tuple[torch.Tensor, torch.Tensor | None]] = {}
    #: Declared-vs-effective timestep curriculum (#1296). Resolved at most
    #: ONCE per strategy -- the sampler runs every training step, and this
    #: answer is a pure function of a frozen config, so recomputing it there
    #: would be per-step config traversal for a constant (non-negotiable 9).
    #:
    #: Resolved on first use rather than here. The read compares
    #: `max_iterations` against the short-run bypass, and doing that in
    #: `__init__` puts an arithmetic comparison in the constructor: 59
    #: strategy tests build this class from a `MagicMock` config they never
    #: step, and every one of them turned into `TypeError: '<=' not
    #: supported between instances of 'MagicMock' and 'int'`. Deferring
    #: costs nothing (one `is None` per step) and keeps construction a
    #: construction.
    self._curriculum_state: CurriculumState | None = None

    #: One-shot latch for the linear-fallback clamp warning (#1295). The
    #: cascade runs once per validation BATCH, so an un-latched warning is
    #: thousands of identical lines in a single run.
    self._cascade_clamp_warned: bool = False

    refuse_output_range_clamp(self.config)

    # Initialize diffusion parameters from config (device already set by base class)
    # Extract diffusion parameters from strict v6.0 config (no fallbacks)
    try:
        num_timesteps = self.config.training.diffusion.timesteps
        if not isinstance(num_timesteps, int) or num_timesteps <= 0:
            raise ConfigurationError(
                f"Invalid diffusion timesteps: {num_timesteps}. Must be positive integer."
            )
    except AttributeError as e:
        raise ConfigurationError(
            "Missing required config: training.diffusion.num_timesteps. "
            "See schema: DiffusionTrainingConfigSchema in config/schemas/training/base.py"
        ) from e

    try:
        beta_schedule = self.config.training.diffusion.noise_schedule
        if not isinstance(beta_schedule, str):
            raise ConfigurationError(
                f"Invalid noise schedule: {beta_schedule}. Must be string (e.g., 'linear', 'cosine')."
            )
    except AttributeError as e:
        raise ConfigurationError(
            "Missing required config: training.diffusion.noise_schedule. "
            "See schema: DiffusionTrainingConfigSchema in config/schemas/training/base.py"
        ) from e

    # Initialize diffusion parameters using mixin.
    # beta_start/beta_end are forwarded explicitly: they are schema fields
    # (DiffusionTrainingConfigSchema) with a beta_end > beta_start validator, but
    # nothing passed them through, so DiffusionScheduler silently used its
    # own 1e-4..0.02 defaults and the declared range was inert (pitfall #15).
    self.initialize_diffusion_parameters(
        num_timesteps=num_timesteps,
        beta_schedule=beta_schedule,
        device=self.device,
        beta_start=self.config.training.diffusion.beta_start,
        beta_end=self.config.training.diffusion.beta_end,
    )

    # Wire training.diffusion.prediction_type (pitfall #15: it had a schema
    # field, an enum and 162 declaring arms, but ZERO readers — an arm could
    # ask for v_prediction and silently train something else).
    #
    # The objective this strategy actually optimises is not configurable; it
    # is decided by the path. In compute_losses the loss target is the
    # injected latent noise for latent diffusion (ε-prediction, Rombach
    # Eq. 3) and the clean target_batch otherwise (x0- i.e. sample-
    # prediction). So rather than pretend the knob selects an objective, we
    # validate that the declaration AGREES with the objective that runs and
    # raise when it does not (CLAUDE.md #9 — never let a declared objective
    # silently differ from the trained one).
    self._validate_prediction_type()

    # Initialize strategy-specific components using unified loss computer
    self.loss_computer = UnifiedDiffusionLossComputer(
        config=self.config, device=self.device, losses=self.env.losses
    )

    self._setup_strategy_specific_components()
