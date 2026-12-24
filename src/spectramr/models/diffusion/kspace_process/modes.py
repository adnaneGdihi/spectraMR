"""Reverse-mode constants and the sampler's determinism and step-count checks."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.reverse_physics_constants import SUPPORT_ORDERED_REVERSE_MODE

if TYPE_CHECKING:
    from spectramr.models.diffusion.kspace_process.process import KSpaceUndersamplingProcess

logger = logging.getLogger(__name__)


#: Reverse-process variants for the cold-diffusion k-space sampler.
#:
#:   additive             Bansal Algorithm 2, ``x_{s-1} = x_s - D(x0, s) + D(x0, s-1)``.
#:                        With ``D(x, s) = M_s * x`` and nested masks this reduces to
#:                        ``x_s + x0 * (M_{s-1} - M_s)``: the correction term that makes
#:                        Algorithm 2 robust for blur or noise cancels for a projection.
#:                        Kept as the reproduction baseline; no DC, no magnitude bound.
#:   additive_normalized  the additive structure with the state re-pinned by DC, each
#:                        step's writes divided by the measured band-energy envelope and
#:                        clamped, and every coefficient the mean of its writes
#:                        (``reverse_additive_normalized.py``).
#:   replace_freeze       write each revealed coefficient once, then freeze; observed
#:                        support hard-pinned; magnitude-bounded.
#:   replace_freeze_dc    as above, but the observed support follows ``dc_method``.
#:   replace_freeze_dc_t0 as above, but the terminal call (t=0) rewrites every
#:                        unobserved bin from its own estimate instead of freezing them.
#:   reveal_refine_dc     reveal on the same schedule but keep refining revealed
#:                        coefficients (``reverse_refine.py``).
#:   single_call_dc       one call at the measurement's own rung, then data
#:                        consistency (``reverse_single_call.py``).
#:   support_ordered_dc   commit unmeasured lines nearest the measured ones first and
#:                        rewrite the rest every step (``reverse_support_ordered.py``).
VALID_REVERSE_MODES: frozenset[str] = frozenset(
    {
        "additive",
        "additive_normalized",
        "replace_freeze",
        "replace_freeze_dc",
        "replace_freeze_dc_t0",
        "reveal_refine_dc",
        "single_call_dc",
        "support_ordered_dc",
    }
)


#: Reverse modes whose terminal call rewrites every unobserved bin, committed ones included.
#:
#: Every mode reveals at step ``i`` the rung of ``schedule[i+1]``, so the call at
#: ``schedule[i]`` sees exactly ``M(schedule[i])`` (input support = label). The
#: terminal call at t=0 then sees the full plane; under ``replace_freeze_dc_t0``
#: it is the decisive write, which is why it may overwrite committed bins.
TERMINAL_OVERWRITE_REVERSE_MODES: frozenset[str] = frozenset({"replace_freeze_dc_t0"})

#: Reverse modes :func:`reverse_mode_defect` can refuse; the others run on any process.
PROCESS_BOUND_REVERSE_MODES: frozenset[str] = TERMINAL_OVERWRITE_REVERSE_MODES | {
    SUPPORT_ORDERED_REVERSE_MODE
}


#: C6 determinism contract: how the reverse loop picks which lines to reveal.
#: Only ``fixed`` exists — reveals come from the process' fixed-seed mask cascade,
#: making the sampler a deterministic function of (measurement, mask, sampler_seed).
#: The knob is declared (and validated) so a future stochastic rule must be opted
#: into explicitly rather than slipping in as an unvalidated kwarg.
VALID_SELECTION_RULES: frozenset[str] = frozenset({"fixed"})


def validate_sampler_determinism(sampler_sigma: float, selection_rule: str) -> None:
    """Fail-loud validation of the C6 sampler knobs, shared by the two samplers.

    Used by both ``PhysicsInformedColdDiffusion.__init__`` and
    ``ColdDiffusionInferenceStrategy.__init__`` so the same YAML keys are
    rejected identically at construction on either path (pitfall #9/#15).
    """
    sigma = float(sampler_sigma)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sampler_sigma must be finite and >= 0, got {sampler_sigma!r}.")
    if selection_rule not in VALID_SELECTION_RULES:
        raise ValueError(
            f"Unknown selection_rule {selection_rule!r} for the cold-diffusion "
            f"sampler. Valid: {sorted(VALID_SELECTION_RULES)}."
        )


def _check_seed_offset(seed_offset: int) -> None:
    if isinstance(seed_offset, bool) or not isinstance(seed_offset, int) or seed_offset < 0:
        raise ValueError(f"seed_offset must be a non-negative int, got {seed_offset!r}.")


def member_generator(seed: int | None, offset: int) -> torch.Generator:
    """The CPU noise generator of ensemble member ``offset``: the one owner of ``seed + offset``.

    ``seed=None`` seeds from system entropy: a fresh ``torch.Generator`` has a fixed default
    state, which would make "no seed" silently reproducible.
    """
    _check_seed_offset(offset)
    generator = torch.Generator(device="cpu")
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed + offset)
    return generator


#: Reverse steps when neither ``training.diffusion.sampling_steps`` nor a ``model_kwargs``
#: copy declares a count, capped at the horizon (#566, #1176).
DEFAULT_SAMPLING_STEPS = 50


def resolve_sampling_steps(declared: int | None, num_timesteps: int) -> int:
    """The reverse step count, shared by the generator, the sampler and predict.

    An undeclared count takes :data:`DEFAULT_SAMPLING_STEPS` capped at the horizon and says
    so at WARNING; an explicit count below 1 raises rather than falling back (#1176).
    """
    if declared is None:
        steps = min(DEFAULT_SAMPLING_STEPS, int(num_timesteps))
        logger.warning(
            "No sampling_steps declared: the reverse loop runs %d steps over a %d-step "
            "horizon. Declare training.diffusion.sampling_steps to choose the budget.",
            steps,
            num_timesteps,
        )
        return steps
    if isinstance(declared, bool) or int(declared) != declared or int(declared) < 1:
        raise ValueError(f"sampling_steps must be an integer >= 1, got {declared!r}.")
    return int(declared)


def terminal_floor_defect(reverse_mode: str, process: KSpaceUndersamplingProcess) -> str | None:
    """Why ``reverse_mode`` cannot deliver its t=0 terminal call on ``process``, else ``None``.

    On a ladder floored at 1 a t=0-terminal mode would run, report success and call the
    model at t=1 like the convention it replaces (pitfall 15). The floor is 0 when
    base_acceleration > 1 or ``undersampling.train_identity_rung`` opens the identity rung.
    """
    if reverse_mode not in TERMINAL_OVERWRITE_REVERSE_MODES:
        return None
    floor = process.min_meaningful_timestep()
    if floor == 0:
        return None
    return (
        f"reverse_sampling_mode={reverse_mode!r} rewrites every unobserved bin from a "
        f"terminal call at t=0, but this process floors the schedule at t={floor}, so the terminal call would "
        "land there and the mode would behave exactly like 'replace_freeze_dc'. "
        "Set undersampling.train_identity_rung: true (base_acceleration == 1), "
        "or use base_acceleration > 1."
    )


def support_order_defect(reverse_mode: str, process: KSpaceUndersamplingProcess) -> str | None:
    """Why ``reverse_mode`` cannot order lines by support on ``process``, else ``None``.

    A 2-D point mask touches nearly every row, so every line is at distance 0 from a
    measured one: the first call would commit them all and the later calls change nothing.
    """
    if reverse_mode != SUPPORT_ORDERED_REVERSE_MODE or process.line_axis is not None:
        return None
    return (
        f"reverse_sampling_mode={reverse_mode!r} commits whole lines by their distance to a "
        f"measured line, but mask_type={process.mask_type!r} samples 2-D points and has no "
        "line axis. Use a line mask, or 'replace_freeze_dc'."
    )


def reverse_mode_defect(reverse_mode: str, process: KSpaceUndersamplingProcess) -> str | None:
    """The first reason ``process`` cannot run ``reverse_mode``, else ``None``."""
    return terminal_floor_defect(reverse_mode, process) or support_order_defect(
        reverse_mode, process
    )
