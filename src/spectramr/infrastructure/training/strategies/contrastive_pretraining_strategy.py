"""SimCLR contrastive pretraining (Chen et al. 2020): NT-Xent over two views of one image.

Differs from ``MultiContrastContrastiveStrategy``, whose positives are co-registered contrasts
of a slice; here both views are augmentations of the same image, so it needs no multi-contrast
cohort. The loss is the registered ``contrastive`` loss with one positive per anchor.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch

import spectramr.models.losses  # noqa: F401  (populates the loss registry)
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.training.ssl_views import ContrastiveTrainingConfigSchema
from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_model
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.rng_streams import validation_generator
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs

from .base import BaseTrainingStrategy
from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term
from .jepa_targets import flatten_volume_rows
from .ssl_views import GLOBAL_SCALE, ProjectionHead, pooled_embedding, random_views

logger = logging.getLogger(__name__)

_N_VIEWS = 2


class ContrastivePretrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """SimCLR NT-Xent on two augmented views of the same image (not co-registered contrasts)."""

    inference_requires: ClassVar[str | None] = (
        "It trains a contrastive encoder; there is no reconstruction to write."
    )
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"contrastive"})
    required_losses: ClassVar[Mapping[str, str]] = {
        "contrastive": "latent_losses",
    }
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False
    #: The value is read from ``training.contrastive.temperature``; a list entry may not set it.
    fixed_loss_kwargs: ClassVar[dict[str, dict[str, Any]]] = {
        "contrastive": {"temperature": "training.contrastive.temperature"}
    }
    parallel_compat = frozenset({"replicated"})
    capabilities: ClassVar[StrategyCapabilities] = dataclasses.replace(
        BaseTrainingStrategy.capabilities,
        paradigm="contrastive",
        emitted_metrics=frozenset({"nt_xent"}),
        lifecycle_stage=LifecycleStage.PRETRAIN,
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._knobs = self._resolve_knobs(self.config)
        self._nt_xent = create_loss(
            "contrastive",
            **resolve_entry_kwargs(
                "contrastive",
                listed_entry_kwargs(self.config.losses, "contrastive"),
                {"temperature": self._knobs.temperature},
            ),
        )
        self._head: ProjectionHead | None = None

    @staticmethod
    def _resolve_knobs(config: Any) -> ContrastiveTrainingConfigSchema:
        """The validated ``training.contrastive`` block; absent or with an unknown key it raises."""
        raw = getattr(config.training, "contrastive", None)
        if raw is None:
            raise ValueError(
                "ContrastivePretrainingStrategy requires the block config.training.contrastive "
                "(temperature, projection_dim); neither has a default."
            )
        knobs = (
            raw
            if isinstance(raw, ContrastiveTrainingConfigSchema)
            else ContrastiveTrainingConfigSchema.model_validate(raw)
        )
        logger.info("contrastive knobs: %s", knobs.model_dump())
        return knobs

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        return (*super().owned_module_declarations(config), ("_head", OWNED_MODULE))

    def _ensure_head(self, embed_dim: int) -> None:
        gen = self.env.generator
        if self._head is not None or gen is None:
            return
        self._head = ProjectionHead(embed_dim, self._knobs.projection_dim).to(
            next(gen.parameters()).device
        )
        self.register_owned_module("_head", self._head)
        opt = getattr(self.env, "opt_g", None)
        if opt is not None:
            lr = float(self.config.optimization.optimizer.learning_rate)
            opt.add_param_group({"params": list(self._head.parameters()), "lr": lr})
            self._sync_schedulers_after_param_group_addition(lr)

    def _materialize_owned_state(self, state: dict[str, Any]) -> None:
        """Rebuild the projection head, sizing it from its saved first layer."""
        super()._materialize_owned_state(state)
        saved = state.get("modules", {}).get("_head")
        if saved is not None and self._head is None:
            self._ensure_head(int(saved["net.0.weight"].shape[1]))

    def _embed_views(
        self, image: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        gen = self.env.generator
        if gen is None:
            raise RuntimeError("ContrastivePretrainingStrategy: env.generator is None")
        views = random_views(image, _N_VIEWS, tuple(image.shape[-2:]), GLOBAL_SCALE, generator)
        emb = pooled_embedding(gen, views)
        self._ensure_head(emb.shape[1])
        return self.call_owned("_head", emb)

    def _nt_xent_of(self, z: torch.Tensor) -> torch.Tensor:
        # View-major stacking: row i and i + B share a label, so each anchor has one positive.
        labels = torch.arange(z.shape[0] // _N_VIEWS, device=z.device).repeat(_N_VIEWS)
        return self._nt_xent(z, labels=labels)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return Prediction(self._embed_views(prepared.model_input))

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("loss_contrastive", lambda ctx: self._nt_xent_of(ctx.graded.pred), "contrastive"),)

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """NT-Xent on views drawn from a fixed seed, so passes are comparable."""
        if self._head is None:
            raise RuntimeError(
                "ContrastivePretrainingStrategy validation before the first training step."
            )
        # The same domain conversion and pre_model chain base.train_step applies.
        prepared = validation_prepared_input(self, input_batch.to(self.device, non_blocking=True))
        image = flatten_volume_rows(apply_pre_model(self.adapter_chains, prepared))
        rng = validation_generator("contrastive", 0, image.device)
        return {"nt_xent": self._nt_xent_of(self._embed_views(image, rng))}
