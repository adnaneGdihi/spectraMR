"""The fixed order in which every bounded reverse loop treats a model estimate.

Plain ``additive`` whitened the 8x and 32x rungs because nothing bounded what it
accumulated, and the model re-read its own writes. The loops that call these
hooks treat every estimate the same way, in one order, so no physics option can
reintroduce that failure:

1. **data consistency** on the measured support (``dc_method``; with
   ``reverse_dc_trust: fitted_decay`` the Wiener blend of ``reverse_trust``);
2. **projection** (``reverse_projection``): coil self-consistency or joint TV,
   which re-pins the measured bins to their step-1 values;
3. **reverse-step noise**, off the measured support;
4. **bound**: the decay-envelope row divisor, then one phase-preserving clamp
   to ``write_ceil``.

Under the default ``reverse_noise_order: before_bound`` step 4 is last, so
whatever steps 1-3 do, the estimate a loop writes is under the ceiling. With
``after_bound`` step 3 runs after step 4: the clamp bounds the mean and the
unmeasured bins carry unclamped noise. Loops REPLACE or AVERAGE their writes and never sum them, so the
bound on one estimate is a bound on the state.

``write_ceil`` is ``kspace_process.measured_write_ceiling``: ``ceil`` on unmeasured
coefficients, ``max(ceil, |y|)`` on measured ones under a blending ``dc_method`` (an
unclamped blend would carry the model's overshoot into the next input), and unbounded
under ``hard`` or ``whitened_guard``, which keep the bin within noise of ``y`` (#2310). Every loop uses it, so the
clamp is a projection onto a set that contains ``y``, as ``fitted_decay``'s ``3 sigma``
discrepancy guarantee needs.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from spectramr.infrastructure.physics.data_consistency import NoiseAdaptiveDataConsistency
from spectramr.models.diffusion.reverse_bound import _step_noise, bound_estimate
from spectramr.models.diffusion.reverse_decay import (
    DecayEnvelope,
    fit_decay_envelope,
)
from spectramr.models.diffusion.reverse_decay_axis import LINE_DECAY_AXES
from spectramr.models.diffusion.reverse_decay_bound import (
    tighten_ceiling,
)
from spectramr.models.diffusion.reverse_joint_tv import build_joint_tv
from spectramr.models.diffusion.reverse_physics_constants import (
    DECAY_ENVELOPE_SHAPES,
    LINE_ENVELOPE_AXIS,
)
from spectramr.models.diffusion.reverse_spirit import build_spirit
from spectramr.models.diffusion.reverse_step_telemetry import StepRecorder
from spectramr.models.diffusion.reverse_trust import (
    FittedTrust,
    apply_fitted_trust,
    build_fitted_trust,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion


@dataclass(frozen=True)
class ReverseContext:
    """What one :meth:`sample` call fixes before its first step."""

    ceil: Tensor
    write_ceil: Tensor
    decay: DecayEnvelope | None
    projector: Callable[..., Tensor] | None
    trust: FittedTrust | None
    #: ``[B, 1, H, W]`` plane of the lines the scanner wrote, or None for full support.
    acquirable: Tensor | None

    @property
    def trust_radius(self) -> Tensor | None:
        """``c * sigma`` for the ``observed_discrepancy`` invariant, else None."""
        return None if self.trust is None else self.trust.radius


#: ``reverse_projection`` -> builder of the per-call projector (None: no projection).
_PROJECTORS: dict[str, Callable[..., Any] | None] = {
    "none": None,
    "spirit": build_spirit,
    "joint_tv": build_joint_tv,
}


def _lines_are_columns(sampler: PhysicsInformedColdDiffusion) -> bool:
    """Whether the process's mask removes columns (dim -1) rather than rows (#2160)."""
    return getattr(sampler.process, "line_axis", None) == "x"


def _on_transposed_plane(project: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Run a projector written for phase-encode rows on a plane whose lines are columns.

    SPIRiT's kernel is 3 lines by 5 readout samples and joint TV differences along y; both
    are statements about the phase-encode direction, so on a column mask they run on
    the transposed plane, which is the same algorithm with the axes renamed.
    """

    def projected(x0: Tensor, obs_now: Tensor, *, where: str) -> Tensor:
        return project(x0.mT, obs_now.mT, where=where).mT

    return projected


@functools.cache
def _default_estimator(device: torch.device) -> NoiseAdaptiveDataConsistency:
    # One per device: its radius ordering is cached per grid, and samplers are per call.
    return NoiseAdaptiveDataConsistency().to(device)


def noise_estimator(
    sampler: PhysicsInformedColdDiffusion, device: torch.device
) -> NoiseAdaptiveDataConsistency:
    """The model's ``noise_adaptive`` layer when it has one, else one default per device."""
    layer = sampler._model_dc_layer()
    return layer if isinstance(layer, NoiseAdaptiveDataConsistency) else _default_estimator(device)


#: Modulus floor of the clamp ahead of a projection, that of the final clamp.
_CLAMP_EPS = 1e-8


def envelope_noise(
    sampler: PhysicsInformedColdDiffusion, device: torch.device
) -> NoiseAdaptiveDataConsistency | Tensor:
    """The arm's measured ``[B]`` noise std, the one the DC layer reads, when it declares one.

    Only an arm with ``noise_sigma_source: estimate`` reads ``sigma^2`` off the outermost
    measured bins, which signal reaches at the sparse rungs.
    """
    sigma = sampler._measurement_noise_sigma
    return sigma if sigma is not None else noise_estimator(sampler, device)


def prepare_reverse(
    sampler: PhysicsInformedColdDiffusion,
    measurement: Tensor,
    obs: Tensor,
    *,
    eps: float,
    in_training: bool = False,
    acquired: Tensor | None = None,
) -> ReverseContext:
    """Fit what the options need from ``measurement`` once, and build the clamp maps.

    ``in_training`` is the training forward's call: its shape refusals become async device
    asserts (no host sync in the loop) and no per-step telemetry recorder is built.
    ``acquired`` is the scanner-written plane when the caller holds it; None reads the
    sampler's ``measured_lines``.
    """
    from spectramr.models.diffusion.kspace_process import (
        UNCONSTRAINED_WRITER,
        measured_write_ceiling,
    )

    if acquired is None:
        acquired = sampler.acquirable_plane((measurement.shape[-2], measurement.shape[-1]))
    physics = sampler.physics
    log_scaled = sampler.kspace_log_scaled
    ceil = sampler._magnitude_ceiling(measurement, obs, eps)
    decay = None
    if physics.decay_envelope != "off":
        pooled, axis, directional = DECAY_ENVELOPE_SHAPES[physics.decay_envelope]
        if axis == LINE_ENVELOPE_AXIS:
            axis = LINE_DECAY_AXES[getattr(sampler.process, "line_axis", None)]
        lines = getattr(sampler.process, "line_dim", None) if directional else None
        if directional and lines is None:
            raise ValueError(
                f"reverse_decay_envelope={physics.decay_envelope!r} compares the two sides of whole "
                "measured lines, and this mask samples 2-D points. Use 'per_sample_radial'."
            )
        decay = fit_decay_envelope(
            measurement,
            obs,
            log_scaled=log_scaled,
            pooled=pooled,
            axis=axis,
            directional_lines=lines,
            noise=envelope_noise(sampler, measurement.device),
            eps=eps,
            sync_checks=not in_training,
        )
        ceil = tighten_ceiling(
            ceil, decay, obs, measurement, ratio=sampler.reverse_clip_ratio, log_scaled=log_scaled
        )
        # The mean slope of the envelopes applied, flat and noise-floor ones at 0, so the
        # column is defined on every batch; the unfitted count says how many those are.
        sampler.last_decay_slope = decay.slope.mean()
        sampler.last_decay_unfitted = decay.unfitted().sum()
    trust = None
    if physics.dc_trust == "fitted_decay":
        assert decay is not None, "resolve_reverse_physics_kwargs requires an envelope here"
        trust = build_fitted_trust(decay, measurement, obs, log_scaled=log_scaled)

    # An unconstrained control leaves raw estimates on the measured lines, so bound them too.
    writer = sampler.dc_method if physics.reverse_dc == "per_step" else UNCONSTRAINED_WRITER
    write_ceil = measured_write_ceiling(
        ceil, measurement, obs.amax(dim=-3, keepdim=True) > 0, writer
    )

    sampler.step_recorder = None if in_training else StepRecorder(
        measurement.shape[-2], measurement.shape[-1], measurement.device, log_scaled=log_scaled
    )
    builder = _PROJECTORS[physics.projection]
    projector = None
    if builder is not None:
        sync = not in_training
        projector = (
            _on_transposed_plane(builder(sampler, measurement.mT, obs.mT, sync_checks=sync))
            if _lines_are_columns(sampler)
            else builder(sampler, measurement, obs, sync_checks=sync)
        )
    return ReverseContext(
        ceil=ceil,
        write_ceil=write_ceil,
        decay=decay,
        projector=projector,
        trust=trust,
        acquirable=acquired,
    )


def observed_dc(
    sampler: PhysicsInformedColdDiffusion,
    x0: Tensor,
    measurement: Tensor,
    obs: Tensor,
    ctx: ReverseContext,
) -> Tensor:
    """Step 1: the configured data consistency, or the fitted-decay Wiener blend."""
    if ctx.trust is None:
        return sampler._apply_observed_dc(x0, measurement, obs)
    return apply_fitted_trust(sampler, ctx.trust, x0, measurement, obs)


def refine_estimate(
    sampler: PhysicsInformedColdDiffusion,
    x0: Tensor,
    measurement: Tensor,
    obs: Tensor,
    ctx: ReverseContext,
    *,
    where: str,
) -> Tensor:
    """Steps 1-3 on a raw model estimate (step 3 only under ``before_bound``)."""
    from spectramr.models.diffusion.kspace_process import clamp_to_magnitude_ceiling

    x0 = observed_dc(sampler, x0, measurement, obs, ctx)
    if ctx.projector is not None:
        # A projection mixes bins in linear k-space, where ``expm1`` turns one loud
        # log-scaled bin into the whole output and the whole gradient.
        x0 = clamp_to_magnitude_ceiling(x0, ctx.write_ceil, _CLAMP_EPS)
        x0 = ctx.projector(x0, obs, where=where)
    if sampler.sampler_sigma > 0 and sampler.physics.noise_order == "before_bound":
        x0 = _step_noise(sampler, x0, obs)
    return x0


def call_operators(
    sampler: PhysicsInformedColdDiffusion,
    x0: Tensor,
    measurement: Tensor,
    obs: Tensor,
    ctx: ReverseContext,
    eps: float,
    *,
    step: int,
    where: str,
) -> Tensor:
    """Steps 1-4 on one raw estimate: the per-call pipeline the loops and training share."""
    x0 = refine_estimate(sampler, x0, measurement, obs, ctx, where=where)
    return bound_estimate(sampler, x0, obs, ctx, eps, step=step)


__all__ = [
    "ReverseContext",
    "call_operators",
    "envelope_noise",
    "noise_estimator",
    "observed_dc",
    "prepare_reverse",
    "refine_estimate",
]
