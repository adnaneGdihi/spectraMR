"""Koopman linear field-propagator training (MICCAI MRIxFields2026, B-3.10).

Trains a :class:`~spectramr.models.generators.koopman_field_propagator.KoopmanFieldPropagator`
to translate any source field to any target field. Loss = L1 on the field-propagated prediction
+ an autoencoder-consistency term (``dtau=0`` -> identity propagation -> ``psi(phi(x_s)) ~ x_s``)
so the linear Koopman operator acts on a faithful observable space. Any-to-any (Task 3):
conditions on BOTH source and target field. The Koopman semigroup is STRUCTURAL on the model,
so the one-knob ablation (``model_kwargs.use_koopman_semigroup``) lives there.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.physics.koopman_operator import koopman_numerical_abscissa
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss
from .reconstruction import ReconstructionTrainingStrategy

# Below this relative output spread, a monitor is treated as a degenerate collapse.
_COLLAPSE_EPS = 1e-3


class KoopmanFieldStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train the continuous Koopman cross-field propagator (B-3.10)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="koopman_field", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
            gen = unwrap_model(getattr(self.env, "generator", None))
            abscissa = gen.spectral_abscissa() if hasattr(gen, "spectral_abscissa") else None
            self.logging_service.log_info(
                f"[B-3.10] koopman semigroup={getattr(gen, 'use_koopman_semigroup', '?')}, "
                f"koopman_dim={getattr(gen, 'koopman_dim', '?')}, "
                f"init spectral_abscissa={abscissa}"
            )
        cfg = getattr(self.config.training, "koopman_field", None)
        lambda_l1 = self._declared_inline_l1_weight()
        self._kf_lambda_recon = float(getattr(cfg, "lambda_recon", 0.5)) if cfg is not None else 0.5
        self._kf_lambda_stability = (
            float(getattr(cfg, "lambda_stability", 0.0)) if cfg is not None else 0.0
        )
        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                f"[B-3.10] loss weights: lambda_l1={lambda_l1}, "
                f"lambda_recon={self._kf_lambda_recon}, "
                f"lambda_stability={self._kf_lambda_stability} "
                "(relu(numerical-abscissa(A)); semigroup arm only)"
            )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        own: list[LossTerm] = [
            Term("loss_l1", graded_loss("l1"), "l1"),
            Term("loss_recon", self._consistency_loss, self._kf_lambda_recon),
        ]
        inner: Any = unwrap_model(self.env.generator)  # a DDP wrapper hides the matrix
        # The nonlinear ablation has no operator to stabilise.
        if self._kf_lambda_stability > 0.0 and inner.use_koopman_semigroup:
            own.append(
                Term(
                    "loss_stability",
                    lambda _: shared_loss("one_sided_hinge")(
                        koopman_numerical_abscissa(inner.generator)
                    ),
                    self._kf_lambda_stability,
                )
            )
        return tuple(own)

    @staticmethod
    def _consistency_loss(ctx: StepContext) -> torch.Tensor:
        """``psi(phi(x)) ~ x``: ``dtau = 0`` is the identity, so this only asks for a faithful code."""
        return shared_loss("l1")(ctx.prediction.intermediates[0], ctx.prepared.model_input)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        b_s = batch["field_strength"].reshape(-1).float()
        b_t = batch["field_strength_target"].reshape(-1).float()
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={
                "field_strength": b_s,
                "field_strength_target": b_t,
                "extra_fields": [(b_s, b_s)],
            },
            batch_context={"target": batch["target"]},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """One encoder pass serves the translation and the ``dtau = 0`` reconstruction."""
        pred, recon = self.env.generator(prepared.model_input, **prepared.forward_kwargs)
        return Prediction(output=pred, intermediates=[recon])

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        field_strength_target: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample source + target fields into batch_context (gated seam)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        metrics = super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)
        if isinstance(metrics, dict):
            metrics.update(self._score_koopman(input_batch, bc))
        return metrics

    def _score_koopman(self, input_batch: Any, batch_context: dict[str, Any]) -> dict[str, float]:
        """Provenance + mechanism-fires + degeneracy monitors (self-gating; no new YAML knob).

        - ``val_koopman_spectral_abscissa`` = max Re(lambda(A)) of the learned generator — the
          interpretable operator-stability witness (semigroup arm only).
        - ``val_field_sensitivity`` = relative output change when ONLY the field swaps (two
          IN-DISTRIBUTION pairs over {0.1..7} T, same input). Detects a FIELD-blind collapse
          (output ignores ``b_s,b_t``). NOTE: this measures field-EFFECT, NOT input-dependence —
          a constant-encoder + nonzero ``A`` still scores >0 here, so it is emitted (it is also
          ~0 by design during early warmup for the zero-init linear arm) but not warned on.
        - ``val_input_sensitivity`` = relative output change when ONLY the input swaps (same
          field, horizontally-flipped image). Detects the COMPLEMENTARY degeneracy — an
          INPUT-blind / collapsed encoder producing measurement-independent output (#20); a value
          ~0 is never legitimate (even a random autoencoder is input-dependent), so it warns.
        """
        out: dict[str, float] = {}
        gen = self.env.generator
        inner = unwrap_model(gen)
        abscissa = inner.spectral_abscissa() if hasattr(inner, "spectral_abscissa") else None
        if abscissa is not None:
            out["val_koopman_spectral_abscissa"] = float(abscissa)
        x = batch_context.get("input", input_batch)
        if isinstance(x, torch.Tensor) and x.numel() > 0 and x.ndim >= 2:
            n = x.shape[0]
            dev = x.device

            def _full(v: float) -> torch.Tensor:
                return torch.full((n,), float(v), device=dev)

            with torch.no_grad():
                # field sensitivity: two in-distribution field pairs, fixed input.
                o1, o2 = gen(
                    x,
                    field_strength=_full(0.1),
                    field_strength_target=_full(7.0),
                    extra_fields=[(_full(1.5), _full(3.0))],
                )
                # input sensitivity: same field, a different image (horizontal flip).
                oi = gen(
                    torch.flip(x, dims=[-1]),
                    field_strength=_full(0.1),
                    field_strength_target=_full(7.0),
                )
            change = shared_metric("relative_output_change", o1.device)
            f_sens = float(change(o2, o1).detach())
            i_sens = float(change(oi, o1).detach())
            out["val_field_sensitivity"] = f_sens
            out["val_input_sensitivity"] = i_sens
            if i_sens < _COLLAPSE_EPS and getattr(self, "logging_service", None):
                self.logging_service.log_warning(
                    f"[B-3.10] val_input_sensitivity={i_sens:.2e} ~0 — the encoder may have "
                    "collapsed to measurement-independent (input-blind) output (pitfall #20)."
                )
        return out

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = propagate source->target through the Koopman operator; clamp."""
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_s is None or b_t is None:
            raise ValueError(
                "KoopmanFieldStrategy validation requires per-sample 'field_strength' AND "
                "'field_strength_target'. Got "
                f"field_strength={b_s is not None}, field_strength_target={b_t is not None}."
            )
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        b_t = torch.as_tensor(b_t, device=x0.device).reshape(-1).float()
        return self.env.generator(x0, field_strength=b_s, field_strength_target=b_t).clamp(0.0, 1.0)
