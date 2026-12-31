"""DINO self-distillation pretraining (Caron et al. 2021), no labels.

The generator is the student. The teacher is an EMA copy of the student (a cosine momentum
schedule) and sees only the two global views; the student sees those and ``num_local_crops``
small crops of the same image. The loss is the cross-entropy between the teacher's centred,
sharpened softmax and the student's softmax over every (teacher view, other student view)
pair; the centre is an EMA of the teacher's logits and keeps one prototype from dominating.

This is not the registered ``ema_self_distillation`` loss: that one is BYOL's cosine distance
on an unnormalised embedding, with no prototype softmax, centring or temperatures.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
import torch.nn as nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.training.ssl_views import DinoTrainingConfigSchema
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_model
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.rng_streams import validation_generator
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .base import BaseTrainingStrategy
from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term
from .jepa_targets import flatten_volume_rows
from .ssl_views import (
    GLOBAL_SCALE,
    LOCAL_SCALE,
    ProjectionHead,
    ema_update,
    frozen_copy,
    pooled_embedding,
    random_views,
)

logger = logging.getLogger(__name__)

_N_GLOBAL = 2


class DINOPretrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """DINO student/teacher self-distillation on two global views and optional local crops."""

    inference_requires: ClassVar[str | None] = (
        "It trains a self-distilled embedding; there is no reconstruction to write."
    )
    required_losses: ClassVar[Mapping[str, str]] = {
        "dino_centred_cross_entropy": "latent_losses",
    }
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False
    parallel_compat = frozenset({"replicated"})
    #: The momentum schedule reads ``_step``; a resume must continue it.
    checkpointed_counters: ClassVar[tuple[str, ...]] = ("_step",)
    capabilities: ClassVar[StrategyCapabilities] = dataclasses.replace(
        BaseTrainingStrategy.capabilities,
        paradigm="dino",
        emitted_metrics=frozenset({"dino_loss"}),
        lifecycle_stage=LifecycleStage.PRETRAIN,
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._knobs = self._resolve_knobs(self.config)
        self._teacher_encoder: nn.Module | None = None
        self._teacher_head: ProjectionHead | None = None
        self._student_head: ProjectionHead | None = None
        self._step = 0

    @staticmethod
    def _resolve_knobs(config: Any) -> DinoTrainingConfigSchema:
        """The validated ``training.dino`` block; absent or with an unknown key it raises."""
        raw = getattr(config.training, "dino", None)
        if raw is None:
            raise ValueError(
                "DINOPretrainingStrategy requires the block config.training.dino "
                "(out_dim, momentum, momentum_final, momentum_steps, student_temperature, "
                "teacher_temperature, center_momentum, num_local_crops); none has a default."
            )
        knobs = (
            raw
            if isinstance(raw, DinoTrainingConfigSchema)
            else (DinoTrainingConfigSchema.model_validate(raw))
        )
        logger.info("dino knobs: %s", knobs.model_dump())
        return knobs

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        return (*super().owned_module_declarations(config), ("_student_head", OWNED_MODULE))

    def _ensure_teacher_encoder(self, gen: nn.Module) -> None:
        # Copy before the first forward: a latent cache holding grad is not copyable.
        if self._teacher_encoder is None:
            self._teacher_encoder = frozen_copy(gen)

    def _ensure_heads(self, embed_dim: int) -> None:
        gen = self.env.generator
        if self._student_head is not None or gen is None:
            return
        device = next(gen.parameters()).device
        k = self._knobs.out_dim
        self._student_head = ProjectionHead(embed_dim, k, weight_norm_last=True).to(device)
        self._teacher_head = ProjectionHead(
            embed_dim, k, with_center=True, weight_norm_last=True
        ).to(device)
        self._teacher_head.net.load_state_dict(self._student_head.net.state_dict())
        for p in self._teacher_head.parameters():
            p.requires_grad = False
        self.register_owned_module("_student_head", self._student_head)
        opt = getattr(self.env, "opt_g", None)
        if opt is not None:
            lr = float(self.config.optimization.optimizer.learning_rate)
            opt.add_param_group({"params": list(self._student_head.parameters()), "lr": lr})
            self._sync_schedulers_after_param_group_addition(lr)

    def _materialize_owned_state(self, state: dict[str, Any]) -> None:
        """Rebuild the teacher and both heads, sizing them from the saved student head."""
        super()._materialize_owned_state(state)
        saved = state.get("modules", {}).get("_student_head")
        if saved is not None and self._student_head is None:
            gen = self.env.generator
            if gen is None:
                raise RuntimeError("DINO resume needs the generator to rebuild the teacher.")
            self._ensure_teacher_encoder(gen)
            self._ensure_heads(int(saved["net.0.weight"].shape[1]))

    def _momentum(self) -> float:
        k = self._knobs
        progress = min(self._step / k.momentum_steps, 1.0)
        return (
            k.momentum_final
            - (k.momentum_final - k.momentum) * (1 + math.cos(math.pi * progress)) / 2
        )

    def _view_logits(
        self, image: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Student and teacher logits on fresh views of ``image``."""
        gen, k = self.env.generator, self._knobs
        if gen is None:
            raise RuntimeError("DINOPretrainingStrategy: env.generator is None")
        h, w = image.shape[-2:]
        self._ensure_teacher_encoder(gen)
        views = [random_views(image, _N_GLOBAL, (h, w), GLOBAL_SCALE, generator)]
        n_local = k.num_local_crops
        if n_local:
            size = (max(8, h // 2), max(8, w // 2))
            views.append(random_views(image, n_local, size, LOCAL_SCALE, generator))
        with torch.no_grad():
            t_emb = pooled_embedding(self._teacher_encoder, views[0])
        s_emb = torch.cat([pooled_embedding(gen, v) for v in views])
        self._ensure_heads(s_emb.shape[1])
        with torch.no_grad():
            t_logits = self._teacher_head(t_emb)
        return self.call_owned("_student_head", s_emb), t_logits

    def _cross_entropy(self, s_logits: torch.Tensor, t_logits: torch.Tensor) -> torch.Tensor:
        k = self._knobs
        return shared_loss("dino_centred_cross_entropy")(
            s_logits,
            t_logits,
            center=self._teacher_head.center,
            teacher_temperature=k.teacher_temperature,
            student_temperature=k.student_temperature,
            n_global=_N_GLOBAL,
        )

    @torch.no_grad()
    def _update_teacher(self, t_logits: torch.Tensor) -> None:
        cm = self._knobs.center_momentum
        batch_center = t_logits.mean(dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(batch_center)
            batch_center /= torch.distributed.get_world_size()
        self._teacher_head.center.mul_(cm).add_(batch_center, alpha=1 - cm)
        ema_update(
            [self._teacher_encoder, self._teacher_head.net],
            [unwrap_model(self.env.generator), self._student_head.net],
            self._momentum(),
        )
        self._step += 1

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        s_logits, t_logits = self._view_logits(prepared.model_input)
        return Prediction(s_logits, intermediates=[t_logits])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("loss_dino", self._student_loss, "dino_centred_cross_entropy"),)

    def _student_loss(self, ctx: StepContext) -> torch.Tensor:
        (t_logits,) = ctx.prediction.intermediates
        loss = self._cross_entropy(ctx.graded.pred, t_logits)
        self._update_teacher(t_logits)  # after the loss, which reads the pre-step centre
        return loss

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """The DINO objective on views drawn from a fixed seed, so passes are comparable."""
        if self._student_head is None:
            raise RuntimeError("DINOPretrainingStrategy validation before the first training step.")
        # The same domain conversion and pre_model chain base.train_step applies.
        prepared = validation_prepared_input(self, input_batch.to(self.device, non_blocking=True))
        image = flatten_volume_rows(apply_pre_model(self.adapter_chains, prepared))
        rng = validation_generator("dino", 0, image.device)
        return {"dino_loss": self._cross_entropy(*self._view_logits(image, rng))}
