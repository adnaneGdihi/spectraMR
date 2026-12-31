"""Cross-source confluence — Fréchet-mean consensus (MICCAI MRIxFields2026, B-1.1).

The travelling-volunteer tuple images the SAME subject at every source field
``{0.1,1.5,3,5}`` T with a single 7T target. A source-conditioned renderer
(:class:`~spectramr.models.generators.cross_field_renderer.AnatomyFieldRenderer`, reused
from B-3.8/B-1.9; its encoder reads each source's field) produces a per-source 7T prediction ``x_hat_b = G(x_b)``; the
loss combines per-source FIDELITY to the shared target with a CONSENSUS (Fréchet-mean)
regulariser pulling the per-source predictions together::

    L = lambda_l1 * (1/N) sum_b ||G(x_b) - x_7||_1  +  lambda * mean_{b<b'} ||G(x_b) - G(x_{b'})||_1

The K=N per-source predictors are correlated (rho<1) variance-sigma^2 estimators; their
consensus has variance ``sigma^2 (rho + (1-rho)/N) < sigma^2`` — a strict reduction
(B-1.1's variance-reduction argument). Inference uses the consensus MEAN over the N source
predictions (the variance-reduced estimate).

ONE-KNOB ABLATION: ``lambda_consensus`` (a config knob, sampler-and-loss). ``lambda=0`` is
NOT degenerate — it trains the SAME renderer on all source->7T pairs (a valid multi-source
fidelity translator), so the delta vs ``lambda>0`` isolates exactly the consensus
regulariser's contribution (#17). The multi-source TUPLE is supplied by the dataset's
``multi_source`` pairing policy (``batch['sources']`` ``[B,N,1,H,W]`` and
``batch['source_field_strengths']`` ``[B,N]``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term
from .reconstruction import ReconstructionTrainingStrategy


def _render_each_source(
    model: Any,
    sources: torch.Tensor,
    source_fields: torch.Tensor,
    field_target: torch.Tensor,
    contrast_id: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Render every source ``[B,N,1,H,W]`` (fields ``[B,N]``) to the target field -> N ``[B,1,H,W]``."""
    n = sources.shape[1]
    preds = []
    for i in range(n):
        q = model.encode(sources[:, i], source_fields[:, i])
        preds.append(model.render(q, field_target, contrast_id))
    return preds


def _source_fields(source_fields: Any, sources: torch.Tensor) -> torch.Tensor:
    """Per-source fields ``[B, N]`` for the tuple ``sources``; absent raises (no inert encoder)."""
    if source_fields is None:
        raise ValueError(
            "ConfluenceStrategy requires 'source_field_strengths' alongside 'sources' "
            "(emitted by the mrixfields multi_source policy). Got None."
        )
    b_s = torch.as_tensor(source_fields, device=sources.device).float()
    return b_s.reshape(sources.shape[0], sources.shape[1])


class ConfluenceStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Multi-source Fréchet-mean consensus cross-field synthesis (B-1.1)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="confluence",
        workflows=None,
        emitted_metrics=frozenset({"val_intersource_std"}),
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "confluence", None)
        self._cf_lambda_consensus = (
            float(getattr(cfg, "lambda_consensus", 1.0)) if cfg is not None else 1.0
        )
        self._cf_contrast = bool(getattr(cfg, "contrast_conditioning", True)) if cfg else True

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            Term("loss_fidelity", self._fidelity_loss, "l1"),
            Term(
                "loss_consensus",
                self._consensus_loss,
                self._cf_lambda_consensus,
            ),
        )

    @staticmethod
    def _fidelity_loss(ctx: StepContext) -> torch.Tensor:
        """Mean L1 of every per-source render against the shared target."""
        preds = ctx.prediction.intermediates
        assert preds is not None
        return sum(shared_loss("l1")(p, ctx.target) for p in preds) / len(preds)

    @staticmethod
    def _consensus_loss(ctx: StepContext) -> torch.Tensor:
        """Mean pairwise L1 between the per-source predictions (the Frechet-mean pull)."""
        preds = ctx.prediction.intermediates
        assert preds is not None
        n = len(preds)
        pairs = [shared_loss("l1")(preds[i], preds[j]) for i in range(n) for j in range(i + 1, n)]
        if pairs:
            return torch.stack(pairs).mean()
        target = ctx.target
        return torch.zeros((), device=target.device, dtype=target.dtype)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        if batch.get("sources") is None:
            raise ValueError(
                "ConfluenceStrategy requires the multi-source tuple 'sources' "
                "(set data.mrixfields_pairing_policy='multi_source'). Got None."
            )
        sources = batch["sources"]  # [B, N, 1, H, W]
        target = batch["target"]  # [B, 1, H, W]
        b_s = _source_fields(batch.get("source_field_strengths"), sources)
        contrast = self._cf_contrast
        return PreparedInputs(
            model_input=sources,
            forward_kwargs={
                "source_fields": b_s,
                "field_target": batch["field_strength_target"].reshape(-1).float(),
                "contrast_id": batch.get("contrast_id") if contrast else None,
            },
            batch_context={"target": target},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """Graded on the consensus mean, the inference deliverable, not on any one render."""
        preds = _render_each_source(
            self.env.generator, prepared.model_input, **prepared.forward_kwargs
        )
        return Prediction(output=torch.stack(preds, dim=0).mean(dim=0), intermediates=preds)

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        sources: Any = None,
        source_field_strengths: Any = None,
        field_strength: Any = None,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the tuple + fields into batch_context (gated seam) for the consensus eval."""
        bc = kwargs.pop("batch_context", None) or {}
        if sources is not None:
            bc["sources"] = sources
        if source_field_strengths is not None:
            bc["source_field_strengths"] = source_field_strengths
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        self._last_intersource_std = None
        metrics = super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)
        if self._last_intersource_std is not None:
            metrics["val_intersource_std"] = self._last_intersource_std  # the collapse witness
        return metrics

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = the variance-reduced CONSENSUS MEAN over the N source predictions.

        This grades the actual deliverable (the consensus estimate), so the metric reflects
        the variance reduction the method claims (#18). Falls back to the single ``input``
        render when the tuple is absent (e.g. a non-multi_source loader)."""
        gen = self.env.generator
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "ConfluenceStrategy validation requires per-sample 'field_strength_target' "
                "(set data.expose_field_strength_target). Got None."
            )
        cid = batch_context.get("contrast_id") if self._cf_contrast else None
        sources = batch_context.get("sources")
        if sources is None:
            x0 = batch_context.get("input", input_batch)
            b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
            if b_s is None:
                raise ValueError(
                    "ConfluenceStrategy single-input validation requires the source "
                    "'field_strength'. Got None."
                )
            b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
            b_t = torch.as_tensor(b_t, device=x0.device).reshape(-1).float()
            out = gen.render(gen.encode(x0, b_s), b_t, cid).clamp(0.0, 1.0)
            self._last_visual_pred = out.detach()
            return out
        sources = torch.as_tensor(sources, device=input_batch.device)
        b_s = _source_fields(batch_context.get("source_field_strengths"), sources)
        b_t = torch.as_tensor(b_t, device=sources.device).reshape(-1).float()
        preds = _render_each_source(gen, sources, b_s, b_t, cid)
        stacked = torch.stack(preds, dim=0)
        consensus = stacked.mean(dim=0).clamp(0.0, 1.0)  # variance-reduced estimate
        # Inter-source dispersion: a collapse to ~0 (encoder driven source-invariant, rho->1)
        # zeroes the consensus loss WITHOUT genuine variance reduction (#20). Expose it so a
        # collapsed run is distinguishable from a real one (a low loss_consensus alone does
        # NOT certify the sigma^2(rho+(1-rho)/N) reduction — rho is driven, not measured).
        self._last_intersource_std = float(stacked.std(dim=0).mean().detach())
        # Cache the graded consensus so the image-capture path saves the actual deliverable
        # (it bypasses validation_step's batch_context and would otherwise save nothing).
        self._last_visual_pred = consensus.detach()
        return consensus
