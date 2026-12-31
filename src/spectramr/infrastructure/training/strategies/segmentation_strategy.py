"""Supervised segmentation: image to class logits, scored against a label map."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.heart_function_scores import HEART_SCORES, heart_scores
from spectramr.core.segmentation import (
    labels_from_target,
    mean_foreground_dice,
    normalise_segmentation_input,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import LossTerm, PreparedInputs
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.static_weight import static_loss_weight

if TYPE_CHECKING:
    from spectramr.infrastructure.training.builders.environment import TrainingEnvironment

_CE = "cross_entropy"
_DICE = "soft_dice_labels"
#: What an item of a cine states of its heart, for ``heart_scores``.
_STATED = ("ejection_fraction", "fractional_area_change")


class SegmentationStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """The batch is ``input`` (one image channel) and ``target`` (an integer label map). With
    ``training.segmentation.fold_frames`` both have a channel per frame, and each is an image.

    Losses are the ``losses.image_losses`` entries ``cross_entropy`` and/or
    ``soft_dice_labels``; validation emits ``val_dice`` (mean foreground Dice per batch).
    """

    inline_losses: ClassVar[frozenset[str] | None] = frozenset({_CE, _DICE})
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({_CE, _DICE})
    folds_image_losses: ClassVar[bool | None] = False
    inference_family: ClassVar[str | None] = "segmentation"
    validation_output_is_image: ClassVar[bool] = False

    capabilities = StrategyCapabilities(
        paradigm="segmentation",
        emitted_metrics=frozenset({"val_dice", *HEART_SCORES}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        training = getattr(config, "training", None)
        block = getattr(training, "segmentation", None)
        return bool(getattr(block, "fold_frames", False)) or super().builds_own_model_input_for(
            config
        )

    @classmethod
    def target_width_guard_deferral(cls, config: Any) -> str | None:
        return "SegmentationStrategy emits one logit channel per class for a one-channel label map"

    def __init__(
        self, env: TrainingEnvironment, device: torch.device | None = None, **kwargs: object
    ) -> None:
        super().__init__(env, device, **kwargs)
        training = self.config.training
        block = training.segmentation if training is not None else None
        if block is None:
            raise ConfigurationError("SegmentationStrategy needs a training.segmentation block.")
        self.num_classes = int(self.config.model.out_channels)
        if self.num_classes < 2:
            raise ConfigurationError(
                f"model.out_channels={self.num_classes}: segmentation needs one channel per "
                "class, background included (>= 2)."
            )
        if block.class_names is not None and len(block.class_names) != self.num_classes:
            raise ConfigurationError(
                f"training.segmentation.class_names has {len(block.class_names)} names for "
                f"model.out_channels={self.num_classes}."
            )
        self.input_normalization = block.input_normalization
        self.fold_frames = block.fold_frames
        declared = declared_loss_weights(self.config)
        names = tuple(n for n in (_CE, _DICE) if n in declared)
        if not names:
            raise ConfigurationError(
                f"SegmentationStrategy needs {_CE!r} and/or {_DICE!r} in losses.image_losses."
            )
        self._losses = build_listed_losses(
            self.config.losses, names, getattr(self, "device", torch.device("cpu"))
        )
        self._labels_checked = False

    def _folded(self, stack: torch.Tensor) -> torch.Tensor:
        """``[B, F, H, W]`` as ``[B * F, 1, H, W]`` with ``fold_frames``; as it is without."""
        return stack.flatten(0, 1)[:, None] if self.fold_frames else stack

    def _labels(self, target: torch.Tensor) -> torch.Tensor:
        # One host sync on the first training batch only; validation checks every batch.
        if self._labels_checked and self.env.generator.training:
            return target[:, 0].long()
        self._labels_checked = True
        return labels_from_target(target, self.num_classes)

    def _objective(
        self, image: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        logits = self.env.generator(normalise_segmentation_input(image, self.input_normalization))
        terms = {name: loss(logits, labels) for name, loss in self._losses.items()}
        total = sum(static_loss_weight(self._weight_table, n) * v for n, v in terms.items())
        return total, logits, terms

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        if step.input_batch is None or step.target_batch is None:
            raise ValueError("segmentation needs 'input' (image) and 'target' (label map).")
        image, target = self._folded(step.input_batch), self._folded(step.target_batch)
        labels = self._labels(target)
        return PreparedInputs(
            normalise_segmentation_input(image, self.input_normalization),
            batch_context={"target": labels},
        )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return tuple(
            Term(
                name,
                lambda ctx, loss=loss: loss(ctx.graded.pred, ctx.target),
                static_loss_weight(self._weight_table, name),
            )
            for name, loss in self._losses.items()
        )

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_data: Any = None,
        batch_idx: int | None = None, **kwargs: Any,
    ) -> dict[str, Any]:  # fmt: skip
        del kwargs
        self.env.generator.eval()
        image = input_batch.to(self.device, non_blocking=True)
        target = target_batch.to(self.device, non_blocking=True)
        image = validation_prepared_input(self, image)
        image, target = self._validation_chained_pair(image, target)
        items = len(image)
        labels = self._labels(self._folded(target))
        total, logits, _ = self._objective(self._folded(image), labels)
        predicted = logits.argmax(1)
        dice = mean_foreground_dice(predicted, labels, self.num_classes)
        self.env.generator.train()
        self._observe_classes(logits, labels, items, batch_data, batch_idx)
        scores = {"val_loss": total, "val_dice": dice}
        read = batch_data.get if self.fold_frames and batch_data is not None else {}.get
        stated = {k: read(k) for k in _STATED}
        if all(v is not None for v in stated.values()):
            maps = (m.unflatten(0, (items, -1)) for m in (predicted, labels))
            scores |= heart_scores(*maps, **stated)
        return scores

    def _observe_classes(
        self, logits: torch.Tensor, labels: torch.Tensor, items: int, batch: Any, index: Any
    ) -> None:
        """The condition probe grades the class shares against the true classes, and as the input's an
        empty map: 0 is a network that finds nothing."""
        if getattr(self, "_condition_probe", None) is None:
            return
        shares = logits.float().softmax(1)[:, 1:]
        truth = torch.nn.functional.one_hot(labels, self.num_classes).movedim(-1, 1)[:, 1:]
        shares, truth = (v.unflatten(0, (items, -1)).flatten(1, 2) for v in (shares, truth.float()))
        self._observe_condition(shares, torch.zeros_like(truth), truth, batch, index, {})
