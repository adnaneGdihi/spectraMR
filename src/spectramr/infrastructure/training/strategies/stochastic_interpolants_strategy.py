"""Stochastic Interpolants (PR-19 / Part-I A).

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-19.

Reference: Albergo & Vanden-Eijnden 2023, *Stochastic Interpolants —
A Unifying Framework for Flow-Based Generative Models*.

Interpolant ``I_t = (1−t) x_0 + t x_1 + σ(t) z``,  ``z ~ N(0, I)``
with ``σ(t) = sqrt(t(1−t))`` (peaks at ``t=½``).

The target velocity for the deterministic + stochastic parts is

    ``b(t, x) = E[I_t' | I_t = x]
              = (x_1 − x_0) + σ'(t) z``

so we regress ``b_θ(I_t, t)`` against ``(x_1 − x_0) + σ'(t) z`` per
sample.

Public method :meth:`sample` integrates the corresponding probability
flow ODE (or SDE if ``stochastic=True``) for inference.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import gain_declared

from .diffusion import DiffusionTrainingStrategy
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .stochastic_interpolants_step import declare_interpolant, endpoint_pair, velocity_term
from .target_role_fold import target_role_computer
from .validation_chunking import forward_in_chunks
from .validation_rng import fixed_validation_draws

#: sigma'(t)^2 ~ 1/(4t) near both ends, so its mean over U(0, 1) diverges. Training times stay this
#: far inside, a chosen truncation that bounds the variance of the target.
_TIME_EPS = 1e-3


class StochasticInterpolantsStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Albergo–Vanden-Eijnden stochastic-interpolant velocity matching."""

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="stochastic_interpolants")

    #: Loss ownership (issue #1918). MSE(pred, true_velocity) regresses the interpolant VELOCITY; declared
    #: ``losses.image_losses`` are folded onto the endpoint estimate I_t + (1 - t) * pred against x1.
    required_losses: ClassVar[Mapping[str, str]] = {
        "velocity_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"velocity_matching"})
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True
    _step_computer = target_role_computer

    @classmethod
    def held_out_level_blocker(cls, config: Any, kind: HeldOutLevelKind) -> str | None:
        under = config.undersampling
        if under is None or kind is HeldOutLevelKind.SEVERITY:
            return super().held_out_level_blocker(config, kind)
        rungs = (
            ", not the validation.gates.held_out_accelerations rungs"
            if kind is HeldOutLevelKind.ACCELERATION
            else ""
        )
        return (
            f"{cls.__name__} integrates from the loader's measurement, masked at "
            f"R={float(under.base_acceleration):g}, so it can score only that rung{rungs}"
        )

    @staticmethod
    def _draw_time(x1: torch.Tensor) -> torch.Tensor:
        """One training time per sample, broadcastable to ``x1``, inside ``[eps, 1 - eps]``."""
        t = torch.rand(x1.shape[0], device=x1.device).clamp(_TIME_EPS, 1.0 - _TIME_EPS)
        return t.view(-1, *([1] * (x1.dim() - 1)))

    @staticmethod
    def _sigma(t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((t * (1 - t)).clamp_min(0.0))

    @staticmethod
    def _sigma_dot(t: torch.Tensor) -> torch.Tensor:
        # d/dt sqrt(t(1-t)) = (1 − 2t) / (2 sqrt(t(1-t)))
        eps = 1e-6
        return (1 - 2 * t) / (2 * StochasticInterpolantsStrategy._sigma(t).clamp_min(eps))

    @staticmethod
    def _interpolant_source(batch: Any, input_batch: Any, x1: torch.Tensor) -> torch.Tensor:
        """The measurement-conditioned endpoint ``x0``: ``source`` if published, else the input.

        The input is the prepared measurement the loop hands the step; a pure-noise
        ``x0`` would train an unconditional interpolant, so its absence raises (rule 3).
        """
        x0 = read_batch_field(batch, "source")
        if x0 is None:
            x0 = input_batch if torch.is_tensor(input_batch) else read_batch_field(batch, "input")
        if x0 is None:
            raise ValueError(
                "StochasticInterpolantsStrategy needs a measurement endpoint x0: the batch "
                "carries neither 'source' nor 'input'."
            )
        if x0.shape != x1.shape:
            raise ValueError(
                f"Interpolant endpoints disagree: x0 (source/input) {tuple(x0.shape)} vs "
                f"x1 (target) {tuple(x1.shape)}; combine coils so both are in one domain."
            )
        return x0

    @staticmethod
    def _prepared_target(target_batch: Any) -> torch.Tensor:
        """The endpoint ``x1``: the prepared target tensor of the step."""
        if not torch.is_tensor(target_batch):
            raise ValueError(
                "stochastic interpolants need the prepared target tensor as x1; the step "
                f"was handed {type(target_batch).__name__}."
            )
        return target_batch

    def _assert_single_measured_rung(self) -> None:
        """Raise unless validation scores only the loader's own acceleration.

        The ODE starts from the measurement the loader masked at
        ``undersampling.base_acceleration``; it cannot re-mask at another rung, so a
        wider ladder would publish copies of one reconstruction under different labels.
        """
        under = self.config.undersampling
        if under is None:
            return
        base = float(under.base_acceleration)
        levels = tuple(float(r) for r in resolve_cascade_levels(self.config.validation))
        if levels != (base,):
            raise ValueError(
                "StochasticInterpolantsStrategy integrates from the loader's measurement, "
                f"masked at R={base:g}, so it can score only that rung. Declare "
                f"validation.cascade.levels: [{base:g}] (resolved ladder {list(levels)})."
            )

    def _velocity_fn(self, gen: Any) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self._generator_accepts_time(gen):
            return lambda x, t: gen(x, t)
        return lambda x, _t: gen(x)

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
        """Integrate the trained velocity field from the measurement, as training transports it.

        The parent's reverse-diffusion samplers start from noise or a cold rung and would
        grade a model this strategy never trained.
        """
        # The parent's call contract; neither the second-repetition gain nor the Stage A draw exists here.
        if with_second_repetition and gain_declared(self.validation_metrics_computer):
            raise NotImplementedError(
                "stochastic_interpolants validation cannot score ring_input_noise_gain_*: "
                "it has no cold branch to rerun on heldout_a"
            )
        del accel
        self._zf_measurement = None
        self._rung_mask = None
        self._rung_measured_maps = None
        self._ensemble_members = None
        self._assert_single_measured_rung()
        gen = unwrap_model(self.generator_model)
        # Seeded: a strategy whose x0 is drawn (the noise bridge) scores a batch alike on every pass.
        with fixed_validation_draws(input_batch.device, kwargs.get("batch_idx")):
            x0 = self._interpolant_source(batch_data, input_batch, target_batch)
        val = self.config.validation
        declared = val is not None and val.sampling.steps is not None
        diff = self.config.training.diffusion
        declared = declared or (diff is not None and "sampling_steps" in diff.model_fields_set)
        n_steps = self._resolve_validation_sampling_steps() if declared else None
        extra = {"n_steps": n_steps} if n_steps is not None else {}
        velocity = self._velocity_fn(gen)
        chunk = self.config.validation.loader.chunk_size

        def chunked(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return forward_in_chunks(lambda xc, tc, _kw: velocity(xc, tc), x, t, {}, chunk)

        return self.sample(chunked, x0, **extra)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (velocity_term(self, "loss_si_velocity"),)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        # F6 (round 6 2026-05-17): orchestrator-kwargs canonical signature.
        # F8b inheritance: read generator from self.env.generator
        # (the StrategyContext dataclass has no ``generator`` field).
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        gen = getattr(self.env, "generator", None)
        if gen is None:
            raise RuntimeError("StochasticInterpolantsStrategy: env.generator is None; there is nothing to train.")
        # x1 is the prepared target the step is handed, never the loader's raw
        # ``batch["target"]`` (a ``pre_loss_target`` chain converts it, e.g. k-space to image).
        x1 = self._prepared_target(step.target_batch)
        x0 = self._interpolant_source(batch, step.input_batch, x1)

        t = self._draw_time(x1)
        z = torch.randn_like(x1)
        sigma_t = self._sigma(t)
        sigma_dot = self._sigma_dot(t)

        i_t = (1 - t) * x0 + t * x1 + sigma_t * z
        true_velocity = (x1 - x0) + sigma_dot * z

        declare_interpolant(self, i_t, x0, x1)
        return PreparedInputs(
            i_t,
            batch_context={
                "gen": gen,
                "t": t,
                "sigma_t": sigma_t,
                "sigma_dot": sigma_dot,
                "z": z,
                "true_velocity": true_velocity,
                "target": x1,
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        # Detect time-conditioning via signature introspection (NN#3 /
        # pitfall #9): a ``try: gen(I_t, t) except TypeError: gen(I_t)``
        # fallback would silently swallow a genuine TypeError raised *inside*
        # gen.forward (shape/dtype/kwarg bug) and retry with the wrong
        # signature, masking the real failure. ``_generator_accepts_time``
        # dispatches the correct call unconditionally.
        gen, t = prepared.batch_context["gen"], prepared.batch_context["t"]
        if self._generator_accepts_time(gen):
            return Prediction(gen(prepared.model_input, t.flatten()))
        return Prediction(gen(prepared.model_input))

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return endpoint_pair(prepared, prediction)

    @torch.no_grad()
    def sample(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x0: torch.Tensor,
        n_steps: int = 50,
        stochastic: bool = False,
        epsilon: float = 0.1,
    ) -> torch.Tensor:
        """Integrate the interpolant ODE / SDE from t=0 to t=1.

        ODE:  dx/dt = b(t, x).
        SDE:  dx = b(t, x) dt + ε dW   (Stratonovich-style with constant ε).
        """
        x = x0.clone()
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=x.device)
        for k in range(n_steps):
            t_now = ts[k]
            t_next = ts[k + 1]
            dt = t_next - t_now
            t_b = t_now.expand(x.shape[0])
            v = velocity_fn(x, t_b)
            x = x + v * dt
            if stochastic:
                x = x + epsilon * torch.sqrt(dt.clamp_min(0.0)) * torch.randn_like(x)
        return x
