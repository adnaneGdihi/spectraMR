"""Cycle-Bloch digital twin: the parent's cycle plus a second lap through the physics.

x -> G -> HF -> maps -> ULF' -> maps' -> ULF'', adding ``loss_image_cycle`` (ULF'' against
the measured ULF) and ``loss_param_cycle`` (mean |maps - maps'| of PD, T1 and T2, each
divided by the estimator's range) to the parent's generator objective.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.generators.bloch_cycle_maps import T1_RANGE_MS, T2_RANGE_MS
from spectramr.models.losses.elementary import shared_loss

from .cycle_bloch_strategy import CycleBlochStrategy

#: Widths of the estimator's PD (0, 1), T1 and T2 ranges.
_MAP_SPANS = (1.0, T1_RANGE_MS[1] - T1_RANGE_MS[0], T2_RANGE_MS[1] - T2_RANGE_MS[0])


class CycleBlochDigitalTwinStrategy(CycleBlochStrategy):
    """Cycle-Bloch with an image cycle and a parameter cycle through the backward render."""

    capabilities = StrategyCapabilities(
        paradigm="cycle_bloch_digital_twin",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    def _configure_cycle_weights(self, cfg: Any) -> None:
        if cfg is None or cfg.backward_model == "bloch_fixed":
            raise ValueError(
                "cycle_bloch_digital_twin needs training.cycle_bloch with backward_model "
                "ulf_forward or epg_tse."
            )
        image, param = cfg.image_cycle_weight, cfg.param_cycle_weight
        if image is None or param is None or image == param == 0:
            raise ValueError(
                "cycle_bloch_digital_twin needs both training.cycle_bloch.image_cycle_weight "
                f"and param_cycle_weight, not both 0; got {image} and {param}."
            )
        self._image_cycle_weight, self._param_cycle_weight = image, param
        self._map_spans = torch.tensor(_MAP_SPANS, device=self.device).reshape(1, 3, 1, 1)
        self.cycle_bloch_provenance.update(
            image_cycle_weight=self._image_cycle_weight,
            param_cycle_weight=self._param_cycle_weight,
        )

    def _extra_cycle_terms(
        self,
        maps: torch.Tensor,
        rec_ulf: torch.Tensor,
        real_ulf_target: torch.Tensor,
        contrast_id: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        # The re-encode feeds a 1-channel render; another width would rebuild the estimator.
        if self._estimator_channels != 1:
            raise ValueError(
                "cycle_bloch_digital_twin needs a 1-channel generator output; got "
                f"{self._estimator_channels} channels."
            )
        again = self._estimate_maps(rec_ulf)
        back = self._render_maps(again, contrast_id)
        shift = shared_loss("l1")(maps[:, :3] / self._map_spans, again[:, :3] / self._map_spans)
        return {
            "loss_image_cycle": self._image_cycle_weight
            * self.criterion_cycle(back, real_ulf_target),
            "loss_param_cycle": self._param_cycle_weight * shift,
        }
