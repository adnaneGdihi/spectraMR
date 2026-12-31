"""Neural-ODE field-flow translation (MICCAI MRIxFields2026, B-3.1).

Translation is transport along the physical field coordinate ``tau = log10(B0)``: a
single velocity field ``v_theta(x, B0)`` predicts ``dx/dtau``, and translating from
``b_s`` to ``b_t`` integrates that field over ``[tau_s, tau_t]``. Because the field
is parameterised per-unit-tau and integration is over tau, the continuous flow
obeys the semigroup law ``Phi_{tau_s->tau_t} = Phi_{tau_m->tau_t} o Phi_{tau_s->tau_m}``
(Picard-Lindelof). The fixed-step Euler/Heun integrator is a *consistent*
discretisation: composition holds up to integration error in general, and EXACTLY
for a constant velocity field (the property the oracle semigroup test verifies).

The strategy subclasses :class:`ReconstructionTrainingStrategy` (a non-diffusion
sibling) so it inherits the train/optimizer plumbing without the diffusion
``timesteps`` coupling (which would otherwise be a pitfall-#20 facade). The pure
helpers hold the testable math.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    mapping_batch,
)
from spectramr.infrastructure.training.strategies.engine.terms import PredictionTerm, Term
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.models.losses.elementary import shared_loss

_TAU_SPAN_EPS = 1.0e-3  # guard against a degenerate equal-field pair (span -> 0)


def _log10(b: torch.Tensor) -> torch.Tensor:
    return torch.log10(b.clamp_min(1.0e-6))


def log_field_span(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """``(log10 B_source, log10 B_target - log10 B_source)`` as ``(B, 1, 1, 1)``, the span never 0.

    A near-equal pair keeps its sign: forcing ``+eps`` would flip a descending pair.
    """
    tau_s = _log10(batch["field_strength"].float()).reshape(-1, 1, 1, 1)
    tau_t = _log10(batch["field_strength_target"].float()).reshape(-1, 1, 1, 1)
    span = tau_t - tau_s
    eps_signed = torch.copysign(
        torch.full_like(span, _TAU_SPAN_EPS),
        torch.where(span == 0, torch.ones_like(span), span),
    )
    return tau_s, torch.where(span.abs() < _TAU_SPAN_EPS, eps_signed, span)


@torch.no_grad()
def integrate_field_flow(
    model: Any,
    x0: torch.Tensor,
    b_s: float | torch.Tensor,
    b_t: float | torch.Tensor,
    n_steps: int = 20,
    solver: str = "heun",
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate ``dx/dtau = v(x, 10^tau)`` from field ``b_s`` to ``b_t``.

    ``b_s``/``b_t`` may be scalars or per-sample ``[B]`` tensors (Tesla).
    ``contrast_id`` (optional) is threaded to the velocity model's FiLM conditioning.
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"solver must be 'euler' or 'heun'; got {solver!r}")
    dev, dt = x0.device, x0.dtype
    b = x0.shape[0]

    def _as_tau(value: float | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(value, device=dev, dtype=dt)
        if t.ndim == 0:
            t = t.expand(b)
        return _log10(t.float()).to(dt)

    tau_s = _as_tau(b_s)
    tau_t = _as_tau(b_t)
    dtau = (tau_t - tau_s) / n_steps  # [B]
    dtau_v = dtau.reshape(-1, 1, 1, 1)

    x = x0
    for k in range(n_steps):
        tau_k = tau_s + k * dtau
        field_k = torch.pow(10.0, tau_k)
        v = model(x, field_strength=field_k, contrast_id=contrast_id)
        if solver == "euler":
            x = x + v * dtau_v
        else:  # heun: predictor + corrector
            x_pred = x + v * dtau_v
            field_next = torch.pow(10.0, tau_s + (k + 1) * dtau)
            v_next = model(x_pred, field_strength=field_next, contrast_id=contrast_id)
            x = x + 0.5 * (v + v_next) * dtau_v
    return x


class FieldFlowStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a field-axis velocity field by CFM velocity regression (B-3.1)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_flow", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): computes its objective inline and folds NOTHING else: any other declared image loss is a decoy.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"field_flow_velocity"})
    folds_image_losses: ClassVar[bool | None] = False

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "field_flow", None)
        if self._weight_table.get("field_flow_velocity") is None:
            raise ValueError(
                "field_flow needs losses.image_losses to declare "
                "{name: field_flow_velocity, weight: ...}."
            )
        self._lambda_straightness = (
            float(getattr(cfg, "lambda_straightness", 0.0)) if cfg is not None else 0.0
        )
        self._ff_n_steps = int(getattr(cfg, "n_steps", 20)) if cfg is not None else 20
        self._ff_solver = str(getattr(cfg, "solver", "heun")) if cfg is not None else "heun"
        self._ff_velocity_norm = (
            str(getattr(cfg, "velocity_norm", "l2")) if cfg is not None else "l2"
        )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            Term("loss_velocity", self._velocity_loss, "field_flow_velocity"),
            PredictionTerm("loss_straightness", self._transport_cost, self._lambda_straightness),
        )

    def _velocity_loss(self, ctx: StepContext) -> torch.Tensor:
        loss = shared_loss("field_flow_velocity", norm=self._ff_velocity_norm)
        return loss(prediction=ctx.graded.pred, target=ctx.target)

    @staticmethod
    def _transport_cost(velocity: torch.Tensor) -> torch.Tensor:
        """``mean(||v||^2)``."""
        return shared_loss("l2")(velocity, velocity.new_zeros(()).expand_as(velocity))

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """A point on the straight path between the two fields, and the secant velocity there."""
        batch = mapping_batch(self, step)
        x_s, x_t = batch["input"], batch["target"]
        tau_s, span = log_field_span(batch)
        s = torch.rand(x_s.shape[0], 1, 1, 1, device=x_s.device, dtype=x_s.dtype)
        return PreparedInputs(
            model_input=(1.0 - s) * x_s + s * x_t,
            forward_kwargs={
                "field_strength": torch.pow(10.0, tau_s + s * span).reshape(-1),  # B0 now, Tesla
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": (x_t - x_s) / span},
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample source/target fields into ``batch_context``.

        Declaring ``field_strength`` / ``field_strength_target`` / ``contrast_id``
        here makes the pipeline's gated validation seam forward them (it only forwards
        fields the strategy's ``validation_step`` signature declares); they are then
        available to :meth:`_validation_forward`.
        """
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation prediction = the *integrated* field-axis translation.

        A velocity-field forward is not an image, so comparing it to the target
        would be a metric mismatch (pitfall #18). Integrate dx/dtau from b_s to b_t
        to obtain the translated image the image metrics (SSIM/PSNR/LPIPS) score.
        Reads the fields from ``batch_context`` (folded in by :meth:`validation_step`)
        or ``kwargs``; raises loudly if absent (no silent fallback, pitfall #9).
        """
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_s is None or b_t is None:
            raise ValueError(
                "FieldFlowStrategy validation requires per-sample 'field_strength' "
                "and 'field_strength_target'. Set data.expose_field_strength on the "
                "mrixfields dataset (which emits both). Got "
                f"field_strength={b_s!r}, field_strength_target={b_t!r}."
            )
        return integrate_field_flow(
            self.env.generator,
            x0,
            b_s,
            b_t,
            n_steps=getattr(self, "_ff_n_steps", 20),
            solver=getattr(self, "_ff_solver", "heun"),
            contrast_id=batch_context.get("contrast_id", kwargs.get("contrast_id")),
        )
