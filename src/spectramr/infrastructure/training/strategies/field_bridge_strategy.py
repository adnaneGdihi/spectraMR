"""Field-conditioned stochastic bridge (MICCAI MRIxFields2026, B-3.3).

A single velocity field, conditioned on the field coordinate along the path,
transports between any two field marginals (any-to-any). Distinct from the
deterministic field-flow (B-3.1) by its **stochastic (Brownian-bridge) interpolant**:
during training the interpolant carries a noise term
``gamma(s) = sigma_bridge * sqrt(s(1-s))`` (zero at both endpoints), and inference
uses a stochastic posterior-mean re-noising sampler. ``sigma_bridge = 0`` recovers
the deterministic flow, so the knob directly tests the stochastic bridge against it.

This is bridge-MATCHING (an I2SB-style fixed Brownian-bridge reference / stochastic
interpolant), NOT a true entropic-OT Schrödinger bridge — there is no
Sinkhorn/iterative-proportional-fitting coupling refinement. The honest claim is a
field-conditioned stochastic bridge that models translation uncertainty the
deterministic flow cannot; we do not claim entropic optimality.

The velocity target is the bridge drift ``(x_t - x_path)/(tau_t - tau_now)``
(``tau = log10 B0``): the per-unit-tau step from the noisy path point to the target, which
is what the sampler and the endpoint anchor read off the model. At ``sigma_bridge = 0`` it is
the secant ``(x_t - x_s)/(tau_t - tau_s)``, reusing the field-flow conditioning and the registered
``FieldFlowVelocityLoss`` (DRY); the bridge adds the interpolant noise + stochastic
sampling. Pure helpers hold the testable math.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term
from .field_flow_strategy import _log10, log_field_span
from .reconstruction import ReconstructionTrainingStrategy


@torch.no_grad()
def bridge_sample(
    model: Any,
    x_start: torch.Tensor,
    b_s: float | torch.Tensor,
    b_t: float | torch.Tensor,
    n_steps: int = 20,
    sigma_bridge: float = 0.1,
    contrast_id: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastic bridge sampler via posterior-mean re-noising (Bansal/I2SB-style).

    ``contrast_id`` (optional) is threaded to the velocity model's FiLM conditioning
    (the widened FieldVelocityUNet uses it only when ``use_contrast_conditioning``).

    At each step the model's per-unit-tau drift gives an endpoint estimate
    ``x_hat_t = x + v·(tau_t - tau_k)``; we then re-noise it onto the same
    Brownian-bridge interpolant used in training:
    ``x = (1-s')·x_start + s'·x_hat_t + sigma·sqrt(s'(1-s'))·z``. Because the noise
    schedule ``gamma(s)=sigma·sqrt(s(1-s))`` is identically zero at the final ``s'=1``,
    the output equals the model's last-step endpoint estimate ``x_hat_t`` with NO
    terminal noise injection (unlike the noise-accumulating integrate-then-add-noise
    scheme, which carries the penultimate noise into the output). Pinning to the TRUE
    target additionally requires the model to act as a denoiser (``x_hat_t≈x_t`` for a
    noisy ``x``), which a trained bridge learns. ``sigma_bridge=0`` is deterministic and
    recovers the field-flow endpoint. This keeps the sampler's marginals consistent
    with the training interpolant.
    """
    dev, dt = x_start.device, x_start.dtype
    b = x_start.shape[0]

    def _as_tau(value: float | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(value, device=dev, dtype=dt)
        if t.ndim == 0:
            t = t.expand(b)
        return _log10(t.float()).to(dt)

    tau_s = _as_tau(b_s)
    tau_t = _as_tau(b_t)
    span = (tau_t - tau_s).reshape(-1, 1, 1, 1)

    x = x_start
    for k in range(n_steps):
        s_k = k / n_steps
        tau_k = tau_s + s_k * (tau_t - tau_s)
        v = model(x, field_strength=torch.pow(10.0, tau_k), contrast_id=contrast_id)
        remaining = (1.0 - s_k) * span  # tau_t - tau_k, per-sample
        x_hat_t = x + v * remaining  # endpoint estimate via the learned drift
        s_next = (k + 1) / n_steps
        x = (1.0 - s_next) * x_start + s_next * x_hat_t
        if sigma_bridge > 0.0 and s_next < 1.0:
            gamma = sigma_bridge * (s_next * (1.0 - s_next)) ** 0.5
            x = x + gamma * torch.randn(x.shape, device=dev, dtype=dt, generator=generator)
    return x


class FieldBridgeStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a field-conditioned stochastic bridge (B-3.3, bridge-matching).

    Not a true entropic-OT Schrödinger bridge (no Sinkhorn/IPF coupling) — see the
    module docstring. ``sigma_bridge=0`` is the deterministic field-flow control.
    """

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_bridge", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): computes its objective inline and folds NOTHING else: any other declared image loss is a decoy.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"field_flow_velocity"})
    folds_image_losses: ClassVar[bool | None] = False

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        if self._weight_table.get("field_flow_velocity") is None:
            raise ValueError(
                "field_bridge needs losses.image_losses to declare "
                "{name: field_flow_velocity, weight: ...}."
            )
        cfg = getattr(self.config.training, "field_bridge", None)
        self._fb_sigma = float(getattr(cfg, "sigma_bridge", 0.1)) if cfg is not None else 0.1
        self._fb_n_steps = int(getattr(cfg, "n_steps", 20)) if cfg is not None else 20
        self._fb_norm = str(getattr(cfg, "velocity_norm", "l2")) if cfg is not None else "l2"
        # Anti-degeneracy endpoint L1 anchor (#20): trains the denoiser property so the
        # stochastic bridge cannot drift to a noise-dominated output.
        self._fb_lambda_endpoint = (
            float(getattr(cfg, "lambda_endpoint_l1", 0.0)) if cfg is not None else 0.0
        )
        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                f"[B-3.3] field bridge: sigma_bridge={self._fb_sigma}, "
                f"lambda_endpoint_l1={self._fb_lambda_endpoint}"
            )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        own: list[LossTerm] = [Term("loss_velocity", self._velocity_loss, "field_flow_velocity")]
        lambda_endpoint = self._fb_lambda_endpoint
        if lambda_endpoint > 0.0:
            own.append(Term("loss_endpoint_l1", self._endpoint_loss, lambda_endpoint))
        return tuple(own)

    def _velocity_loss(self, ctx: StepContext) -> torch.Tensor:
        loss = shared_loss("field_flow_velocity", norm=self._fb_norm)
        return loss(prediction=ctx.graded.pred, target=ctx.target)

    @staticmethod
    def _endpoint_loss(ctx: StepContext) -> torch.Tensor:
        """L1 of the one-step endpoint estimate ``x_path + v * (tau_t - tau_now)`` to the target.

        Trains the denoiser property ``bridge_sample`` relies on, so the stochastic bridge
        cannot drift to a noise-dominated, measurement-independent output (#20).
        """
        bc = ctx.prepared.batch_context
        x_hat_t = ctx.prepared.model_input + ctx.graded.pred * bc["remaining"]
        return shared_loss("l1")(x_hat_t, bc["endpoint"])

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """A noisy point on the Brownian bridge between the fields, and the drift from it."""
        batch = mapping_batch(self, step)
        x_s, x_t = batch["input"], batch["target"]
        tau_s, span = log_field_span(batch)
        # The drift is singular at s = 1, which the sampler never evaluates (its last step is 1 - 1/n).
        s = torch.rand(x_s.shape[0], 1, 1, 1, device=x_s.device, dtype=x_s.dtype).clamp_max(0.999)
        gamma = self._fb_sigma * torch.sqrt((s * (1.0 - s)).clamp_min(0.0))
        x_path = (1.0 - s) * x_s + s * x_t + gamma * torch.randn_like(x_s)
        remaining = (1.0 - s) * span  # tau_t - tau_now, per-sample [B,1,1,1]
        return PreparedInputs(
            model_input=x_path,
            forward_kwargs={
                "field_strength": torch.pow(10.0, tau_s + s * span).reshape(-1),
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={
                "target": (x_t - x_path) / remaining,
                "remaining": remaining,
                "endpoint": x_t,
            },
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
        """Fold per-sample fields into batch_context (the pipeline gated seam only
        forwards fields the signature declares)."""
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
        """Validation = stochastic-bridge sampling from the source to the target field."""
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_s is None or b_t is None:
            raise ValueError(
                "FieldBridgeStrategy validation requires per-sample 'field_strength' "
                "and 'field_strength_target' (set data.expose_field_strength on the "
                f"mrixfields dataset). Got {b_s!r}, {b_t!r}."
            )
        return bridge_sample(
            self.env.generator,
            x0,
            b_s,
            b_t,
            n_steps=getattr(self, "_fb_n_steps", 20),
            sigma_bridge=getattr(self, "_fb_sigma", 0.1),
            contrast_id=batch_context.get("contrast_id", kwargs.get("contrast_id")),
        )
