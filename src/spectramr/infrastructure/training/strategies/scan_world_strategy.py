"""Training of a scan world model: every block of a session from the blocks before it, in an order
drawn per step, so one network answers from physics to image and from image to physics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.scan_blocks import BLOCKS, DIRECTIONS, block_order, instances_of
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities

from .base import BaseTrainingStrategy
from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term
from .listed_loss_build import listed_loss
from .rng_streams import shared_generator
from .scan_world_batch import session_blocks
from .scan_world_scoring import SCORES, score_directions

__all__ = ["ScanWorldStrategy"]

#: The loss a kind of block needs besides ``laplace_likelihood``.
_LOSS_OF_KIND = {"vector": "mixture_likelihood", "faults": "masked_bce_with_logits"}


def _kinds(names: Sequence[str]) -> set[str]:
    return {BLOCKS[name].kind for name in names}


class ScanWorldStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """The likelihood of a session's blocks under ``training.scan_world``."""

    required_losses: ClassVar[Mapping[str, str]] = {"laplace_likelihood": "image_losses"}
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(
        {"laplace_likelihood", *_LOSS_OF_KIND.values()}
    )
    folds_image_losses: ClassVar[bool | None] = False
    inference_requires: ClassVar[str | None] = (
        "It must be told which blocks of a session are given and which are asked for."
    )
    # parallel_compat: One generator forward per step and no module of its own.
    parallel_compat = frozenset({"replicated", "sharded"})
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        required_config_fields=("training.scan_world",),
        paradigm="scan_world",
        emitted_metrics=SCORES | {f"val_loss_{name}" for name in DIRECTIONS},
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    @classmethod
    def config_required_losses(cls, settings: Any) -> dict[str, str]:
        """The loss of each kind of block the arm reads; without settings, of every kind."""
        cfg = getattr(getattr(settings, "training", None), "scan_world", None)
        kinds = _kinds(tuple(BLOCKS) if cfg is None else cfg.blocks)
        return {loss: "image_losses" for kind, loss in _LOSS_OF_KIND.items() if kind in kinds}

    #: The direction validation is asking in; None in training, where each step draws one.
    _asked: str | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = getattr(self.config.training, "scan_world", None)
        if cfg is None:
            raise ValueError("ScanWorldStrategy needs the block training.scan_world")
        self._cfg = cfg
        self._names, shares = zip(*cfg.directions.items(), strict=True)
        self._shares = torch.tensor(shares)
        #: What the last validation batch lost in each direction.
        self._loss_of: dict[str, torch.Tensor] = {}

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        blocks = session_blocks(mapping_batch(self, step), self._cfg.blocks, self.device)
        scans = blocks["scan"][0]
        instances = instances_of(self._cfg.blocks, scans.shape[1])
        # One order per step on every rank: a sharded network gathers its layers as they are called.
        # Validation asks each direction in one order for the whole run, so its curve compares.
        key = self._asked or self.loop_state.iteration
        draw = shared_generator("strategy_rng", f"scan_world/{key}")
        direction = self._asked or self._names[int(torch.multinomial(self._shares, 1, generator=draw))]
        order = block_order(direction, instances, draw)
        return PreparedInputs(
            scans.squeeze(2),
            forward_kwargs={"blocks": blocks, "order": order},
            batch_context={"target": blocks["clean"][0].squeeze(2)},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        blocks = self.env.generator(prepared.model_input, **prepared.forward_kwargs)
        return Prediction(blocks["clean"]["mean"].squeeze(2), intermediates=blocks)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        kinds = _kinds(self._cfg.blocks)
        terms = [Term("loss_blocks", self._image_loss, "laplace_likelihood")]
        if "vector" in kinds:
            terms.append(Term("loss_answers", self._vector_loss, _LOSS_OF_KIND["vector"]))
        if "faults" in kinds:
            terms.append(Term("loss_faults", self._presence_loss, _LOSS_OF_KIND["faults"]))
        return tuple(terms)

    def declared_metric_keys(self) -> frozenset[str]:
        return super().declared_metric_keys() | {term.name for term in self._own_terms()}

    @staticmethod
    def _of_kind(ctx: StepContext, kind: str) -> list[dict[str, torch.Tensor]]:
        blocks = ctx.prediction.intermediates
        return [parts for name, parts in blocks.items() if BLOCKS[name].kind == kind]

    def _image_loss(self, ctx: StepContext) -> torch.Tensor:
        """Each image block, and the strength of the faults that are there."""
        loss = listed_loss(self, "laplace_likelihood")
        parts = [(p, p["known"]) for p in self._of_kind(ctx, "image")]
        parts += [(p, p["known"] * (p["target"] > 0)) for p in self._of_kind(ctx, "faults")]
        rows = [loss(p["mean"], p["log_scale"], p["target"], known) for p, known in parts]
        return torch.stack(rows).mean()

    def _vector_loss(self, ctx: StepContext) -> torch.Tensor:
        loss = listed_loss(self, _LOSS_OF_KIND["vector"])
        rows = [
            loss(p["logits"], p["mean"], p["log_scale"], p["target"], p["known"])
            for p in self._of_kind(ctx, "vector")
        ]
        return torch.stack(rows).mean()

    def _presence_loss(self, ctx: StepContext) -> torch.Tensor:
        (parts,) = self._of_kind(ctx, "faults")
        present = (parts["target"] > 0).to(parts["logits"].dtype)
        return listed_loss(self, _LOSS_OF_KIND["faults"])(parts["logits"], present, parts["known"])

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: Any,
        batch_context: Any,
        batch_data: Any,
    ) -> torch.Tensor:
        """The objective in each trained direction, weighed by its share."""
        del prediction, batch_context
        parts, held = [], float(self._shares.sum())
        try:
            for name, share in zip(self._names, self._shares.tolist(), strict=True):
                if not share:
                    continue
                self._asked = name
                losses, _ = self._compute_losses(
                    input_batch, target_batch, batch=batch_data, epoch=self.loop_state.epoch
                )
                self._loss_of[f"val_loss_{name}"] = losses["g_total_loss"].detach()
                parts.append(self._loss_of[f"val_loss_{name}"] * (share / held))
        finally:
            self._asked = None
        return torch.stack(parts).sum()

    def _observe_condition(
        self,
        prediction: torch.Tensor,
        input_batch: torch.Tensor,
        target: torch.Tensor,
        batch_data: Any,
        batch_index: int | None,
        maps: Any = None,
    ) -> None:
        """The channels are the scans of a session, compared as they are, not combined as coils."""
        del maps
        super()._observe_condition(prediction, input_batch, target, batch_data, batch_index, {})

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self._loss_of = {}
        out = super().validation_step(input_batch, target_batch, batch_data=batch_data, **kwargs)
        blocks = session_blocks(batch_data, self._cfg.blocks, self.device)
        return {**out, **self._loss_of, **score_directions(self.env.generator, blocks)}
