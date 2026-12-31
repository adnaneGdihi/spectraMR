"""``training.segmentation``: the knobs of :class:`SegmentationStrategy`."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.core.heart_twin import CLASSES

__all__ = ["ABSENT_CLASSES", "SegmentationConfig", "segmentation_refusal"]

#: What ``losses.image_losses: soft_dice_labels`` takes as ``kwargs.absent_classes``.
ABSENT_CLASSES = ("count", "ignore")


class SegmentationConfig(BaseModel):
    """The class count is ``model.out_channels``; it is not declared twice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_normalization: Literal["zscore", "none"] = Field(
        "zscore",
        description="Applied to the image before the network, in training, infer and scoring.",
    )
    class_names: tuple[str, ...] | None = Field(
        None, description="One name per class, background first; len equals model.out_channels."
    )
    fold_frames: bool = Field(
        False,
        description="Segment each channel of the input as an image of its own, with the same channel "
        "of the target as its label map: the frames and slices of a cine.",
    )


def segmentation_refusal(config: Any) -> str | None:
    """What of the settings ``config`` a segmentation arm cannot train or score on, or which label maps
    nothing would read; None when nothing."""
    data = config.data
    row = data.scanner_twin.cine if data.dataset_type == "scanner_twin" else None
    block = getattr(config.training, "segmentation", None)
    if block is None:
        labels = row is not None and row.target == "labels"
        return "data.scanner_twin.cine.target: labels is read by training.segmentation" * labels or None
    if block.fold_frames and config.model.in_channels != 1:
        return "training.segmentation.fold_frames gives the network one image: model.in_channels: 1"
    entries = {e.name: e.kwargs or {} for e in getattr(config.losses, "image_losses", None) or ()}
    absent = entries.get("soft_dice_labels", {}).get("absent_classes", ABSENT_CLASSES[0])
    if absent not in ABSENT_CLASSES:
        return f"soft_dice_labels: absent_classes must be one of {ABSENT_CLASSES}, got {absent!r}"
    if absent == "ignore" and "cross_entropy" not in entries:
        return (
            "losses.image_losses: soft_dice_labels with absent_classes: ignore does not punish a "
            "false voxel of a class the batch lacks; list cross_entropy too"
        )
    if data.dataset_type != "scanner_twin":
        return None
    if row is None or row.target != "labels":
        return "training.segmentation on data.scanner_twin needs item: cine with cine.target: labels"
    if not block.fold_frames:
        return "training.segmentation.fold_frames must be true for data.scanner_twin.item: cine"
    if config.model.out_channels != len(CLASSES):
        return f"model.out_channels must be {len(CLASSES)}, the classes {CLASSES} of a cine"
    scoring = config.validation.scoring if config.validation is not None else None
    asked = {config.metrics.best_metric_name, getattr(scoring, "primary", None)}
    asked |= set(getattr(scoring, "compute", None) or ())
    for name, served, needs in (
        ("fractional_area_change", row.serve == "ed_es", "cine.serve: ed_es"),
        ("ejection_fraction", row.slices > 1, "cine.slices over the whole ventricle"),
    ):
        if not served and any(name in str(a) for a in asked):
            return f"a score of the {name} needs data.scanner_twin.{needs}"
    return None
