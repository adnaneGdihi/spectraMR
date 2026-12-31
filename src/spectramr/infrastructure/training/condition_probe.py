"""Per-cell NMSE sums of one validation pass, kept on the device until the pass ends."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.sense_image_metrics import sense_scoring_pair
from spectramr.infrastructure.training.condition_controller import (
    ConditionController,
    ProbeScores,
)
from spectramr.infrastructure.training.condition_lesion import LesionRows
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import coil_maps

__all__ = ["ConditionProbe"]


def _magnitudes(
    prediction: torch.Tensor, input_batch: torch.Tensor, target: torch.Tensor, batch: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The three as images; coil k-space is combined with the batch's maps. The channels of a BOLD
    run (a batch with ``slice_times_s``) are its volumes, those of a cine (``frame_time_s``) its
    frames, those of a saturation scan (``offsets_ppm``, served without ``measured_kspace``) its
    offsets, and of a scan of a quantity its images (``image_axis``), images already.
    A target that is a map is compared with the
    batch's ``input_estimate`` of it."""
    if (estimate := batch.get("input_estimate")) is not None:
        return prediction, estimate.to(target.device, non_blocking=True), target
    series = any(batch.get(key) is not None for key in ("slice_times_s", "frame_time_s"))
    scan = any(batch.get(key) is not None for key in ("offsets_ppm", "image_axis"))
    series |= scan and batch.get("measured_kspace") is None
    if target.shape[1] == 1 or series:
        return prediction, input_batch, target
    maps, _ = coil_maps(batch, target)
    network, reference = sense_scoring_pair(prediction, target, maps)
    zero_filled, _ = sense_scoring_pair(input_batch, target, maps)
    return network.abs(), zero_filled.abs(), reference.abs()


class ConditionProbe:
    """Fed by the validation step; one row per cell of (network NMSE, input NMSE, count).

    The extra last row counts ``condition_index`` values outside the cells, refused at the end.
    """

    def __init__(self, controller: ConditionController, data_epoch: int = 0) -> None:
        self.controller = controller
        self.data_epoch = data_epoch
        self.scores: ProbeScores | None = None
        self.begin()

    def begin(self) -> None:
        self.sums: torch.Tensor | None = None
        self.lesions = LesionRows([cell.preset for cell in self.controller.reported])
        self._batches: set[int] = set()

    def observe(
        self,
        *,
        prediction: torch.Tensor,
        input_batch: torch.Tensor,
        target: torch.Tensor,
        batch_data: Any,
        batch_index: int | None,
        maps: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        """``maps`` holds, per tissue map, the network's, the input's and the target's lesion row;
        with it the three stacks are compared as they are, not as coil images."""
        # Held-out levels and corrupted-input passes score a batch again; only the first counts.
        if batch_index is not None:
            if batch_index in self._batches:
                return
            self._batches.add(batch_index)
        index = batch_data.get("condition_index") if batch_data is not None else None
        if not isinstance(index, torch.Tensor):
            raise ValueError("a scheduled dataset must put 'condition_index' (int64) in its batch")
        rows = prediction.shape[0]
        index = index.reshape(-1).to(prediction.device, non_blocking=True)
        if index.numel() != rows:
            raise ValueError(f"{index.numel()} condition_index value(s) for {rows} row(s)")
        if maps is None:
            prediction, input_batch, target = _magnitudes(
                prediction, input_batch, target, batch_data
            )
        if not prediction.shape == input_batch.shape == target.shape:
            raise ValueError(
                f"condition scores need equal shapes: prediction {tuple(prediction.shape)}, input "
                f"{tuple(input_batch.shape)}, target {tuple(target.shape)}."
            )
        energy = target.abs().square().flatten(1).sum(1)
        values = torch.stack(
            [
                (prediction - target).abs().square().flatten(1).sum(1) / energy,
                (input_batch - target).abs().square().flatten(1).sum(1) / energy,
                torch.ones_like(energy),
            ],
            dim=1,
        ).float()
        k = len(self.controller.reported)
        if self.sums is None:
            self.sums = values.new_zeros((k + 1, 3))
        index = torch.where((index >= 0) & (index < k), index, torch.full_like(index, k))
        self.sums.index_add_(0, index, values)
        self.lesions.start_batch(rows)
        if maps is None:
            # A target with an ``input_estimate`` is a map in its own unit, not in that of the scan.
            name = None if batch_data.get("input_estimate") is None else "target_map"
            self.lesions.observe(prediction, input_batch, target, batch_data, map_name=name)
        for name, row in (maps or {}).items():
            self.lesions.observe(**row, batch=batch_data, map_name=name)

    def take(self) -> ProbeScores:
        if self.scores is None:
            raise RuntimeError("the validation pass published no condition scores")
        scores, self.scores = self.scores, None
        return scores
