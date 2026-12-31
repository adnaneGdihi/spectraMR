"""Label-map helpers shared by the segmentation strategy, its inference route and the scorer."""

from __future__ import annotations

import torch

#: ``training.segmentation.input_normalization`` values.
INPUT_NORMALIZATIONS: tuple[str, ...] = ("zscore", "none")
#: The downstream scorer's metric name; validation emits it as ``val_<name>``.
SCORE_KEY = "downstream_segmentation_dice"


def normalise_segmentation_input(image: torch.Tensor, mode: str) -> torch.Tensor:
    """The image as the segmenter sees it: per sample and channel, over the spatial axes."""
    if mode == "none":
        return image
    if mode != "zscore":
        raise ValueError(f"input_normalization={mode!r}; supported: {INPUT_NORMALIZATIONS}.")
    axes = tuple(range(2, image.ndim))
    mean = image.mean(dim=axes, keepdim=True)
    std = image.std(dim=axes, keepdim=True, correction=0)
    return (image - mean) / std.clamp_min(1e-8)


def labels_from_target(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """``(B, 1, *spatial)`` float label map to ``(B, *spatial)`` long; syncs the host once.

    Raises on a value that is not an integer in ``[0, num_classes)``, which is what a
    normalised or interpolated label map looks like.
    """
    if target.shape[1] != 1:
        raise ValueError(f"a label map has one channel, got {tuple(target.shape)}")
    bad = (target != target.round()) | (target < 0) | (target > num_classes - 1)
    if bool(bad.any()):
        raise ValueError(
            f"target is not a label map of {num_classes} classes (values in "
            f"[{float(target.min()):g}, {float(target.max()):g}]); turn off target "
            "normalization and intensity or interpolating transforms on the labels."
        )
    return target[:, 0].long()


def mean_foreground_dice(
    prediction: torch.Tensor, target: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Hard Dice over classes ``1..C-1`` present in either map, pooled over the batch.

    Background is left out. No host sync. Unlike the ``dice_score`` metric, two maps with no
    foreground score 1 instead of 0.
    """
    p = torch.nn.functional.one_hot(prediction.reshape(-1), num_classes)[:, 1:]
    t = torch.nn.functional.one_hot(target.reshape(-1), num_classes)[:, 1:]
    size = p.sum(0) + t.sum(0)
    present = size > 0
    dice = 2.0 * (p * t).sum(0) / size.clamp_min(1)
    mean = (dice * present).sum() / present.sum().clamp_min(1)
    return torch.where(present.any(), mean, torch.ones_like(mean))
