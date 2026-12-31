"""Capability and query methods of DiffusionTrainingStrategy, bound into its class body."""

from typing import Any

from spectramr.infrastructure.training.strategies.diffusion.prediction_type import (
    samples_through_pixel_chain,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _POSTERIOR_RECON_SAMPLERS,
)
from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine
from spectramr.infrastructure.training.utils.held_out_severity import held_out_acceleration_points


def validation_emits_rung_keys_only(cls, config: object) -> bool:
    """The acceleration cascade emits per-rung keys; only an arm with no undersampling emits bare ones."""
    return config.undersampling is not None


def resolve_inference_family(cls, config: object) -> str | None:
    """``cold_diffusion`` for a declared cold process or a cold generator, else ``diffusion``."""
    diffusion = config.training.diffusion
    kind = str(getattr(diffusion, "type", None) or "").lower()
    sampler = str(getattr(diffusion, "sampler", None) or "").lower()
    model_type = str(config.model.model_type or "").lower()
    cold = (
        kind in {"cold", "cold_diffusion"}
        or "cold" in sampler
        or "cold_diffusion" in model_type
        or "cold_mri" in model_type
    )
    return "cold_diffusion" if cold else "diffusion"


def _cascade_levels_declared(self) -> bool:
    """Did the YAML declare ``validation.cascade.levels``, or is this the default?

    Presence, not equality. An arm that explicitly writes out the same
    ladder the framework defaults to has made a decision, and a later
    change to the framework default must
    not silently move it; an arm that omits the key has not. Comparing the
    resolved ladder against ``CASCADING_LEVELS`` would collapse those two
    into one reading, which is precisely the "absent is a state to report,
    never a state to infer" failure of non-negotiable 18.
    """
    val = self.config.validation
    cascade = getattr(val, "cascade", None) if val is not None else None
    return getattr(cascade, "levels", None) is not None


def kspace_export_blocker(self) -> str | None:
    """Why the held-out test pass cannot export this arm's complex k-space, or None."""
    if not self._is_cold_diffusion():
        return f"model {self.config.model.model_type!r} is not a k-space cold-diffusion model"
    if isinstance(self._score_sde, ScoreSDEEngine) and self._score_sde.owns_validation:
        return "its score-SDE engine owns validation and scores no cascade rung"
    if self.config.undersampling is None:
        return "it declares no undersampling, so validation scores no cascade rung"
    return None


def _held_out_acceleration_points(self) -> list[float]:
    """Held-out acceleration rungs (``validation.gates.held_out_accelerations``); ``[]`` when
    the gate is off. The lookup has one owner,
    :func:`~spectramr.infrastructure.training.utils.held_out_severity.held_out_acceleration_points`.
    """
    return held_out_acceleration_points(self.config)


def _posterior_sampler_declared(self) -> bool:
    """Whether ``training.diffusion.inference_sampler`` names a measurement-conditioned sampler."""
    diffusion = self.config.training.diffusion if self.config.training is not None else None
    name = str(getattr(diffusion, "inference_sampler", "") or "").lower()
    return name in _POSTERIOR_RECON_SAMPLERS


def _validates_through_pixel_chain(self, generator: Any) -> bool:
    """Whether validation runs the pixel reverse chain; a posterior sampler has its own route."""
    if self._posterior_sampler_declared() and hasattr(generator, "sample"):
        return False
    return self._pixel_epsilon is True or samples_through_pixel_chain(generator)
