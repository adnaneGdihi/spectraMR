"""Explicit flow matching with a probability-flow ODE sampler (PR-9).

Reference: Lipman et al. 2023, *Flow Matching for Generative Modeling*;
Liu et al. 2023, *Rectified Flow*.

This is a genuine velocity-field flow-matching loop; the ``flow_matching``
registry key points here.

Conditional probability path (straight line / rectified flow)::

    x_t = (1 - t) * x_0 + t * x_1,   x_0 ~ N(0, I)  (or a source if present),
                                     x_1 = data target.

Because the path is linear in ``t``, the conditional velocity target is
**constant** in ``t``::

    u_t = d/dt x_t = x_1 - x_0.

We train ``v_theta(x_t, t)`` to regress ``u_t`` under an MSE objective. This
is exactly the stochastic-interpolant objective **without** the
``sigma(t) * z`` stochastic term -- a pure probability-flow ODE, which is
what distinguishes flow matching from stochastic interpolants.

Inference (:meth:`sample`) integrates the learned probability-flow ODE::

    dx/dt = v_theta(x, t),   from t=0 (noise) to t=1 (data),

with explicit Euler steps or Heun (2nd-order, trapezoidal) steps.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.training.flow import FlowConfig
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .diffusion import DiffusionTrainingStrategy, as_validation_prediction
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .listed_loss_build import pair_term
from .mixins.validation_context import fold_depth
from .target_role_fold import target_role_computer
from .validation_rng import fixed_validation_draws

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class FlowMatchingStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Lipman/rectified-flow velocity matching with a PF-ODE sampler.

    Time-conditioning is dispatched via the inherited
    :meth:`DiffusionTrainingStrategy._generator_accepts_time` (signature
    introspection, no ``except TypeError`` swallow).
    """

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="flow_matching")

    #: Loss ownership (issue #1918). MSE(pred, u_t) regresses the VELOCITY FIELD; declared
    #: ``losses.image_losses`` are folded onto the endpoint estimate x_t + (1 - t) * v.
    required_losses: ClassVar[Mapping[str, str]] = {"velocity_matching": "image_losses"}
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"velocity_matching"})
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True
    _step_computer = target_role_computer

    def _coupling(
        self, batch: Any, target: torch.Tensor, conditional: bool, epoch: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(x0, x1)`` pair the straight path joins: noise (or ``source``) to the data target."""
        x0 = None if conditional else read_batch_field(batch, "source")
        if x0 is None:
            x0 = torch.randn_like(target)
        return x0, target

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            pair_term(
                self,
                "loss_fm_velocity",
                "velocity_matching",
                lambda ctx: (ctx.prediction.output, ctx.prepared.batch_context["u_t"]),
            ),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        # Orchestrator-kwargs canonical signature (F6). Read the generator
        # from self.env.generator — the StrategyContext has no such field.
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        gen = getattr(self.env, "generator", None)
        # The prepared target, not ``batch["target"]``: it carries ``pre_loss_target``.
        target = step.target_batch
        if gen is None or target is None:
            missing = "a generator" if gen is None else "a target batch"
            raise ValueError(f"flow_matching needs {missing}; a zero loss would train nothing.")

        conditional = bool(getattr(getattr(gen, "module", gen), "conditional_velocity", False))
        condition = None
        if conditional:
            # A measurement-conditional velocity: the path starts at noise and the
            # model sees the input y (the ULF image) as its condition.
            condition = read_batch_field(batch, "input")
            if condition is None:
                raise ValueError("A conditional velocity generator needs batch['input'].")
            target, _ = fold_depth(target)
            condition, _ = fold_depth(condition)

        x0, x1 = self._coupling(batch, target, conditional, step.epoch)

        b = x1.shape[0]
        # Per-sample time, broadcast across spatial/channel dims.
        t = torch.rand(b, device=x1.device).view(b, *([1] * (x1.dim() - 1)))

        # Straight-line conditional path; constant conditional velocity.
        x_t = (1 - t) * x0 + t * x1
        u_t = x1 - x0

        # Expose the conditional velocity so an oracle generator (tests /
        # debugging) can return it exactly. Does not affect real models.
        self._true_velocity = u_t

        # The model is fed the INTERPOLANT, which is built here and never leaves
        # the step -- so ``first_steps/input_prepared``, captured before the
        # forward pass, is not it. Declare the real one; the wrapper emits it
        # under ``diffusion_step`` (non-negotiable 14).
        declared = {"model_input": x_t, "source_x0": x0, "target": x1}
        if condition is not None:
            declared["condition"] = condition
        self._declare_model_input(
            declared,
            # Explicit and empty: none of these is k-space by NAME. When the arm
            # declares k-space data, ``save_debug_snapshot`` unions the canonical
            # keys in from the config SSOT -- which is why the tensors carry
            # ``model_input``/``target`` rather than descriptive names.
            in_kspace_keys=set(),
            extra={
                "model_input_key": "model_input",
                "note": (
                    "Flow matching feeds the straight-line interpolant "
                    "x_t = (1 - t) * x0 + t * x1, formed inside this step. "
                    "'first_steps/input_prepared' is PRE-interpolation. The "
                    "per-sample time t is a second model argument, not an "
                    "image, so it is described here rather than captured (a "
                    "scalar read would sync the device -- non-negotiable 9)."
                ),
            },
        )
        return PreparedInputs(
            x_t,
            batch_context={
                "gen": gen,
                "condition": condition,
                "conditional": conditional,
                "t": t,
                "u_t": u_t,
                "target": x1,
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        ctx = prepared.batch_context
        gen, t, x_t = ctx["gen"], ctx["t"], prepared.model_input
        # Dispatch via signature introspection (never except-TypeError to
        # branch, so an in-forward TypeError propagates — pitfall #9).
        if ctx["conditional"]:
            return Prediction(gen(x_t, t=t.flatten(), condition=ctx["condition"]))
        if self._generator_accepts_time(gen):
            return Prediction(gen(x_t, t.flatten()))
        raise ValueError(
            f"{type(gen).__name__}.forward takes no time argument, so it cannot be a velocity "
            "field v(x, t); flow matching will not train it as a time-blind map."
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        # Endpoint estimate on the straight path: x_t + (1 - t) * v is x1 when v = x1 - x0.
        t = prepared.batch_context["t"]
        return LossInputs(
            pred=prepared.model_input + (1 - t) * prediction.output,
            target=prepared.batch_context["target"],
        )

    def _generate_validation_prediction(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        *,
        start_timestep: int | None = None,
        with_second_repetition: bool = False,
        accel: float | None = None,
    ) -> torch.Tensor:
        """Integrate the learned velocity field from noise, as training fits it (no DDPM chain)."""
        for stash in (
            "_zf_measurement",
            "_rung_mask",
            "_rung_measured_maps",
            "_rung_gain_proposals",
            "_rung_guide_proposals",
            "_rung_input_fingerprint",
            "_ensemble_members",
            "_residual_rung",
            "_calibration_rung",
        ):
            setattr(self, stash, None)
        gen = self.env.generator
        if hasattr(unwrap_model(gen), "generate"):
            # A generator that owns its ODE sampler (rectified flow) is sampled by it.
            return super()._generate_validation_prediction(
                input_batch,
                target_batch,
                timestep,
                batch_data,
                kwargs,
                start_timestep=start_timestep,
                with_second_repetition=with_second_repetition,
                accel=accel,
            )
        if bool(getattr(getattr(gen, "module", gen), "conditional_velocity", False)):
            condition, _ = fold_depth(input_batch)
            noise_like = fold_depth(target_batch)[0]
            x0 = None

            def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return gen(x, t=t, condition=condition)
        else:
            if not self._generator_accepts_time(gen):
                raise ValueError(f"{type(gen).__name__}.forward takes no time argument.")
            source = read_batch_field(batch_data, "source")
            x0 = source if source is not None and source.shape == target_batch.shape else None
            noise_like = target_batch

            def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return gen(x, t)

        steps = self._resolve_validation_sampling_steps()
        with fixed_validation_draws(noise_like.device, kwargs.get("batch_idx")):
            if x0 is None:
                x0 = torch.randn_like(noise_like)
            if steps is None:
                flow = getattr(self.config.training, "flow", None) or FlowConfig()
                steps = flow.num_inference_steps
            out = self.sample(velocity, x0, n_steps=int(steps))
        return as_validation_prediction(out, target_batch)

    @torch.no_grad()
    def sample(
        self,
        velocity_fn: VelocityFn,
        x0: torch.Tensor,
        n_steps: int = 50,
        method: str = "euler",
    ) -> torch.Tensor:
        """Integrate the probability-flow ODE ``dx/dt = v_theta(x, t)``.

        Integrates from ``t=0`` (noise prior ``x0``) to ``t=1`` (data) in
        ``n_steps`` uniform steps.

        Args:
            velocity_fn: Callable ``(x, t) -> v`` returning the velocity at
                state ``x`` and per-sample time ``t`` (a 1-D tensor of length
                ``batch``).
            x0: Initial state (noise sample), shape ``[B, ...]``.
            n_steps: Number of integration steps.
            method: ``"euler"`` (1st order) or ``"heun"`` (2nd order,
                explicit trapezoidal). No silent fallback — an unknown method
                raises (pitfall #9).

        Returns:
            The integrated sample at ``t=1``, same shape as ``x0``.
        """
        if method not in ("euler", "heun"):
            raise ValueError(f"Unknown integration method {method!r}; expected 'euler' or 'heun'.")

        x = x0.clone()
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=x.device)
        for k in range(n_steps):
            t_now = ts[k]
            t_next = ts[k + 1]
            dt = t_next - t_now
            t_b = t_now.expand(x.shape[0])
            v = velocity_fn(x, t_b)
            if method == "euler":
                x = x + v * dt
            else:  # heun: predictor (Euler) + corrector (trapezoid)
                x_pred = x + v * dt
                t_b_next = t_next.expand(x.shape[0])
                v_next = velocity_fn(x_pred, t_b_next)
                x = x + 0.5 * (v + v_next) * dt
        return x
