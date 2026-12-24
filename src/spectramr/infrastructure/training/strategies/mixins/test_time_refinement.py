r"""Test-time refinement of a model's tissue maps, as a validation scoring estimator.

``validation.scoring.test_time_optimization`` makes the validation forward a two-stage estimate:
the network runs once, then its log-space maps :math:`u` take ``steps`` plain gradient steps on

.. math::  \lambda\,N\,J_{data}(u) + \lVert u - u_0\rVert^2 ,

and the image the refined maps render is scored. :math:`N` is the pixel count, so the per-pixel
gradient is :math:`O(1)` and ``learning_rate`` is in log units per step; the objective owns
:math:`J_{data}`, the anchor keeps the maps near the network's.

**SGD, not Adam.** Under gradient descent each voxel's step lies in the span of its own
:math:`\partial s_v/\partial u_v`, so the directions the data cannot identify stay at :math:`u_0`.
Adam is coordinate-wise and would move every log-map by about ``learning_rate`` per step along them.

**What the refinement drives.** The scored image metrics (psnr, ssim, ...) grade the refined
image, as the estimator intends. ``val_loss`` is computed on the unrefined network output
(``unrefined``), so checkpoint and early-stopping selection on it never follows the refinement.
Context metrics that run a second forward on ``input_alt`` (``pred_alt``) run it unrefined: that
batch has no measurement of its own, so ``rep_*`` metrics describe the network, not the estimator.

Everything stays on the device: the objective ratio and the count of non-finite gradients are
0-d tensors the validation loop aggregates, and no value is read to the host.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.fp32_precision import autocast_off
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.optimization.tto.objectives import (
    TTO_OBJECTIVES,
    TestTimeObjective,
)

from .contrast_forwarding import align_contrast_rows
from .validation_context import batch_tensor, fold_depth
from .validation_measurement import measurement_operands

logger = logging.getLogger(__name__)

__all__ = ["TestTimeRefinement", "TestTimeSpec", "resolve_test_time_optimization"]


@dataclass(frozen=True)
class TestTimeSpec:
    """The resolved ``validation.scoring.test_time_optimization`` block."""

    __test__ = False

    objective: str
    weight: float
    steps: int
    learning_rate: float
    excluded_ids: tuple[int, ...]

    def describe(self) -> str:
        return (
            f"{self.objective}, weight={self.weight}, steps={self.steps}, "
            f"lr={self.learning_rate} (SGD, log-space maps), excluded contrast ids "
            f"{list(self.excluded_ids)}"
        )


def resolve_test_time_optimization(config: Any) -> TestTimeSpec | None:
    """The spec for the declared block, or ``None`` when off."""
    scoring = config.validation.scoring
    knob = scoring.test_time_optimization
    if knob is None:
        return None
    if knob.objective not in TTO_OBJECTIVES:
        raise ValueError(
            f"test_time_optimization.objective {knob.objective!r} is not registered; "
            f"known: {sorted(TTO_OBJECTIVES)}."
        )
    contrast_map = dict(config.data.multi_contrast.contrast_map)
    excluded = tuple(
        int(contrast_map[name])
        for name in TTO_OBJECTIVES[knob.objective].excluded_contrasts
        if name in contrast_map
    )
    return TestTimeSpec(
        objective=knob.objective,
        weight=float(knob.weight),
        steps=int(knob.steps),
        learning_rate=float(knob.learning_rate),
        excluded_ids=excluded,
    )


def _contrast_rows(batch_data: Any, rows: int) -> torch.Tensor:
    for key in ("contrast_id", "contrast_idx"):
        value = batch_tensor(batch_data, key)
        if value is not None:
            return align_contrast_rows(value.reshape(-1), rows)
    raise ValueError(
        "test_time_optimization needs the validation batch's contrast id to pick each slice's "
        "protocol; declare data.multi_contrast.enabled."
    )


class TestTimeRefinement:
    """Per-batch refinement of the maps ``generator`` exposes in ``last_tissue_params``."""

    __test__ = False

    def __init__(self, spec: TestTimeSpec, objective: TestTimeObjective, generator: Any) -> None:
        self.spec = spec
        self._objective = objective
        self._generator = generator
        self.objective_ratio: torch.Tensor | None = None
        self.nonfinite_steps: torch.Tensor | None = None
        self.excluded: torch.Tensor | None = None
        self.unrefined: torch.Tensor | None = None

    def metrics(self) -> dict[str, torch.Tensor]:
        """The last batch's ``val_tto_*`` columns (device scalars), empty before a first batch."""
        if self.objective_ratio is None:
            return {}
        return {
            "val_tto_objective_ratio": self.objective_ratio,
            "val_tto_nonfinite_steps": self.nonfinite_steps,
            "val_tto_excluded_t1_map_hole": self.excluded,
        }

    def predict(
        self, forward: Any, x: torch.Tensor, batch_data: Any, batch_key: int | None = None
    ) -> torch.Tensor:
        """The scored image: the network's output with every active slice re-rendered from refined maps."""
        with torch.no_grad():
            out = forward(x)
        generator = unwrap_model(self._generator)
        tissue = getattr(generator, "last_tissue_params", None)
        acquisition = getattr(generator, "last_acquisition_params", None)
        if tissue is None or acquisition is None or out.ndim != 4:
            raise ValueError(
                "test_time_optimization needs a 4-D image output and a generator exposing "
                "last_tissue_params / last_acquisition_params (bloch_parameter_bottleneck)."
            )
        rows = out.shape[0]
        if any(v.shape[0] != rows for v in tissue.values()):
            raise ValueError(
                "the maps cover fewer rows than the batch: validation.loader.chunk_size splits "
                "it. Set chunk_size to at least the validation batch size."
            )
        operands = measurement_operands(batch_data, fold_depth(out)[0])
        if operands is None:
            raise ValueError(
                "test_time_optimization needs the measurement in the validation batch; declare "
                "data.coils.keep_measurement."
            )
        contrast = _contrast_rows(batch_data, rows).to(out.device)
        active = torch.ones(rows, dtype=torch.bool, device=out.device)
        for excluded_id in self.spec.excluded_ids:
            active &= contrast != excluded_id
        self._objective.bind(operands, acquisition, active)
        keys = self._objective.required_keys
        u0 = torch.cat([tissue[k].detach().clamp_min(1e-6).log() for k in keys], dim=1)
        refined, ratio, nonfinite = self._descend(u0, keys, active)
        replaced = torch.where(active.view(-1, 1, 1, 1), refined, out)
        self.unrefined = out
        self.objective_ratio, self.nonfinite_steps = ratio, nonfinite
        self.excluded = (~active).sum()
        return replaced

    def _descend(
        self, u0: torch.Tensor, keys: tuple[str, ...], active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spec, objective = self.spec, self._objective
        pixels = float(u0.shape[-2] * u0.shape[-1])
        u = u0.clone().requires_grad_(True)
        optimiser = torch.optim.SGD(
            [u], lr=spec.learning_rate
        )  # plain GD: see the module docstring
        nonfinite = torch.zeros((), dtype=torch.long, device=u0.device)

        def fields_of(z: torch.Tensor) -> dict[str, torch.Tensor]:
            e = z.exp()
            return {k: e[:, i : i + 1] for i, k in enumerate(keys)}

        with torch.enable_grad(), autocast_off():
            first = None
            for _ in range(spec.steps):
                data = objective.data_term(fields_of(u))
                if first is None:
                    first = data.detach()
                anchor = (u - u0).pow(2).sum(dim=(1, 2, 3)) * active.to(u.dtype)
                optimiser.zero_grad(set_to_none=True)
                (spec.weight * pixels * data + anchor.sum()).backward()
                bad = ~torch.isfinite(u.grad)
                nonfinite = nonfinite + bad.any().long()
                u.grad = torch.where(bad, torch.zeros_like(u.grad), u.grad)
                optimiser.step()
            final = objective.data_term(fields_of(u)).detach()
            image = objective.render({k: v.detach() for k, v in fields_of(u).items()})
        # A batch with no active slice has no objective: NaN, which the loop drops, never 0.
        ratio = torch.where(
            first > 0,
            final / first.clamp_min(torch.finfo(first.dtype).tiny),
            torch.full_like(first, float("nan")),
        )
        return image, ratio, nonfinite
