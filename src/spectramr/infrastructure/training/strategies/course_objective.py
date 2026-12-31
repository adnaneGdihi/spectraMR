"""Forecasting a disease course: the maps and lesion mask ``days`` later under a treatment.

The batch is that of ``data.scanner_twin.item: course`` (SIMULATED). Validation scores the network,
no change and linear extrapolation from an earlier visit on the same voxels.

``OneShotMultiParameterStrategy`` hands a network with ``reads_course`` to :class:`CourseObjective`:
a strategy class of its own would be a third level of inheritance.
"""

from __future__ import annotations

from typing import Any, cast

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.distributed.pass_gather import sum_over_data_ranks
from spectramr.models.losses.elementary import shared_loss

from .course_terms import baselines, changed_voxels, course_state, scan_error
from .multi_param_terms import lesion_weights, protocols_of, segmentation_loss

__all__ = ["CourseObjective"]

_KEYS = (
    "maps_now",
    "maps_later",
    "lesion_now",
    "lesion_later",
    "course_mask",
    "days",
    "treatment",
)


#: ``training.multi_parameter`` knobs a forecast does not read, with their off values.
_UNREAD = {
    "uncertainty_weighting": False,
    "bloch_consistency_lambda": 0.0,
    "contrast_weight": 0.0,
    "contrast_dropout": 0.0,
    "likelihood": "none",
    "scan_policy": None,
}


class CourseObjective:
    """Trains a network with ``reads_course`` on ``|log ratio|`` of the later maps plus the lesion.

    ``strategy`` lends its generator, device and condition probe.
    """

    def __init__(self, strategy: Any, cfg: Any) -> None:
        if unread := sorted(k for k, off in _UNREAD.items() if getattr(cfg, k) != off):
            raise ValueError(
                f"training.multi_parameter.{unread} is not read when the network forecasts a course"
            )
        if "parameters" in cfg.model_fields_set:
            raise ValueError("training.multi_parameter.parameters: a course forecast has no heads")
        self._strategy = strategy
        #: Extra weight of the voxels that hold the lesion now or later.
        self._lesion_boost = cfg.lesion_boost
        self._counts: dict[str, torch.Tensor] = {}

    def _batch(self, batch: Any) -> dict[str, torch.Tensor]:
        found = {key: read_batch_field(batch, key) for key in _KEYS}
        if absent := [key for key, value in found.items() if value is None]:
            raise ValueError(
                f"course_forecast needs the keys of data.scanner_twin.item: course; missing {absent}"
            )
        moved = {k: v.to(self._strategy.device, non_blocking=True) for k, v in found.items()}
        moved["now"] = course_state(moved["maps_now"], moved["lesion_now"])
        moved["later"] = course_state(moved["maps_later"], moved["lesion_later"])
        return moved

    def _history(self, batch: Any) -> dict[str, torch.Tensor]:
        """The earlier visit of the patient, and how many days before now it was."""
        found = {k: read_batch_field(batch, k) for k in ("maps_before", "lesion_before", "days_before")}
        if absent := [key for key, value in found.items() if value is None]:
            raise ValueError(f"the earlier visit of data.scanner_twin.item: course lacks {absent}")
        maps, lesion, days = (
            v.to(self._strategy.device, non_blocking=True) for v in found.values()
        )
        return {"before": course_state(maps, lesion), "days_before": days}

    def _objective(
        self, predicted: torch.Tensor, course: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        mask = course["course_mask"]
        either = torch.maximum(course["lesion_now"], course["lesion_later"])
        weights = lesion_weights({"lesion_mask": either}, mask, self._lesion_boost)
        error = (predicted[:, :4] - course["later"][:, :4]).abs().mean(1, keepdim=True)
        maps = (error * weights).sum() / weights.sum().clamp_min(1.0)
        lesion = segmentation_loss(predicted[:, 4:5], course["lesion_later"])
        terms = {"loss_maps": maps, "loss_lesion": lesion, "loss_total": maps + lesion}
        if predicted.shape[1] > 5:  # the network's change gate
            changed = changed_voxels(course["now"], course["later"], mask)
            terms["loss_gate"] = segmentation_loss(predicted[:, 5:], changed)
            terms["loss_total"] = terms["loss_total"] + terms["loss_gate"]
        return terms

    def _reads_history(self) -> bool:
        return getattr(unwrap_model(self._strategy.env.generator), "reads_history", False)

    def _predict(
        self, course: dict[str, torch.Tensor], history: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        generator = self._strategy.env.generator
        past = history if self._reads_history() else {}
        return generator(course["now"], course["days"], course["treatment"], **past)

    def step(self, batch: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The predicted course and its losses."""
        course = self._batch(batch)
        history = self._history(batch) if self._reads_history() else {}
        predicted = self._predict(course, history)
        return predicted, self._objective(predicted, course)

    @torch.no_grad()
    def score(self, batch_data: Any, batch_index: int | None = None) -> dict[str, Any]:
        course = self._batch(batch_data)
        history = self._history(batch_data)
        generator = self._strategy.env.generator
        generator.eval()
        try:
            predicted = self._predict(course, history)
        finally:
            generator.train()
        now, later, mask = course["now"], course["later"], course["course_mask"]
        forecasts = {
            "model": predicted[:, :5],
            **baselines(
                now,
                history["before"],
                course["days"],
                history["days_before"],
            ),
        }
        changed = changed_voxels(now, later, mask)
        protocols = protocols_of(read_batch_field(batch_data, "acquisition_params"))
        out: dict[str, Any] = {"val_loss": self._objective(predicted, course)["loss_total"]}
        untreated = (course["treatment"].reshape(-1, 1, 1, 1) == 0).to(mask.dtype)
        for name, state in forecasts.items():
            channel_error = shared_metric("channel_mean_absolute_error", state.device)
            error = channel_error(state[:, :4], later[:, :4])
            masked_mean = shared_loss("weighted_residual_mean")
            out[f"val_{name}_map_error"] = masked_mean(error, mask)
            out[f"val_{name}_changed_error"] = masked_mean(error, changed)
            out[f"val_{name}_scan_nmse"] = scan_error(state, later, mask, protocols)
            found, true = state[:, 4:] > 0, later[:, 4:] > 0
            self._count(name, found, true)
            # The baselines are not told the treatment: the untreated cases compare like with like.
            self._count(
                f"{name}_untreated",
                found & (untreated > 0),
                true & (untreated > 0),
                error=error,
                regions=(mask * untreated, changed * untreated),
            )
        self._observe_probe(predicted, later, mask, batch_data, batch_index)
        return out

    def _observe_probe(
        self,
        predicted: torch.Tensor,
        later: torch.Tensor,
        mask: torch.Tensor,
        batch_data: Any,
        batch_index: int | None,
    ) -> None:
        """A cell's score is the log NMSE of the network's log maps: the reference is 0, since no change
        is exact for a stable lesion and would leave a ratio to it undefined."""
        probe = getattr(self._strategy, "_condition_probe", None)
        if probe is None:
            return
        probe.observe(
            prediction=predicted[:, :4] * mask,
            input_batch=torch.zeros_like(later[:, :4]),
            target=later[:, :4] * mask,
            batch_data=batch_data,
            batch_index=batch_index,
            maps={},
        )

    def _count(
        self,
        name: str,
        found: torch.Tensor,
        true: torch.Tensor,
        *,
        error: torch.Tensor | None = None,
        regions: tuple[torch.Tensor, ...] = (),
    ) -> None:
        """Running lesion overlap counts, then error and voxel sums of each region."""
        counts = [(found & true).sum(), found.sum(), true.sum()]
        for region in regions:
            counts += [(cast(torch.Tensor, error) * region).sum(), region.sum()]
        self._counts[name] = self._counts.get(name, 0) + torch.stack([c.double() for c in counts])

    def reset(self) -> None:
        self._counts = {}

    def finalize(self) -> dict[str, float]:
        """Each forecast's lesion Dice over every voxel of the pass, and the errors of the untreated
        cases."""
        out = {}
        for name, (both, found, true, *sums) in sum_over_data_ranks(self._counts).items():
            out[f"val_{name}_lesion_dice"] = 2 * both / max(found + true, 1)
            for key, total, n in zip(
                ("map_error", "changed_error"), sums[::2], sums[1::2], strict=False
            ):
                out[f"val_{name}_{key}"] = total / max(n, 1)
        return out
