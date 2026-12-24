"""The measurement ambient diffusion trains and validates on: coil k-space, mask and maps."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import flatten_like
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import coil_maps
from spectramr.infrastructure.training.strategies.ssdu_validation import ssdu_zero_filled_metrics

__all__ = [
    "AmbientMeasurement",
    "ambient_image_metrics",
    "declare_ambient_input",
    "read_measurement",
    "sample_image",
]


class AmbientMeasurement(NamedTuple):
    """``y = M F S x``: complex coil k-space, the acquired mask and complex maps."""

    y: torch.Tensor
    acquired: torch.Tensor
    maps: torch.Tensor


def read_measurement(batch: Any, like: torch.Tensor) -> AmbientMeasurement:
    """The batch's measurement in ``like``'s layout; one coil gets unit maps.

    Raises:
        ValueError: no measured k-space or mask, or several coils without complex maps.
    """
    measured, mask = read_batch_field(batch, "measured_kspace"), read_batch_field(batch, "mask")
    if measured is None or mask is None:
        raise ValueError(
            "AmbientDiffusionStrategy requires batch['measured_kspace'], the measured k-space, and "
            "batch['mask']: it is self-supervised and has no fully-sampled target."
        )
    y = interleaved_to_complex(flatten_like(measured, like, name="measured_kspace"))
    acquired = flatten_like(mask, like, name="mask").to(y.real.dtype)
    if y.shape[1] == 1:
        return AmbientMeasurement(y, acquired, torch.ones_like(y))
    maps, _ = coil_maps(batch, y)
    if maps is None or not torch.is_complex(maps):
        raise ValueError(
            f"{y.shape[1]}-coil ambient diffusion needs complex coil maps to form A = M F S: "
            "declare the `espirit_sensitivity` transform."
        )
    return AmbientMeasurement(y, acquired, maps)


def sample_image(generator: torch.nn.Module, measurement: AmbientMeasurement) -> torch.Tensor:
    """The posterior sample as an ``[re, im]`` image, zero where no coil measures the pixel."""
    y, acquired, maps = measurement
    image = generator.sample(measurement=y, mask=acquired, maps=maps)
    return MulticoilEIOperator(maps, acquired, where="in the ambient batch").restrict(image)


def declare_ambient_input(
    strategy: Any, x_t: torch.Tensor, x_start: torch.Tensor, acquired: torch.Tensor
) -> None:
    """The network's input, formed inside the step, for the debug snapshot.

    Not keyed ``model_input``: the snapshot writer IFFTs that key on a k-space arm, and this
    input is already an image.
    """
    strategy._declare_model_input(
        {"ambient_x_t": x_t, "lambda_zero_filled": x_start, "acquired_mask": acquired},
        in_kspace_keys=set(),
        extra={
            "model_input_key": "ambient_x_t",
            "note": (
                "Ambient feeds q_sample(x_start, t, noise), where x_start is the LAMBDA-masked "
                "zero-filled image surrogate -- both formed inside this step. Reference-free: there "
                "is no clean target, so none is captured. 'acquired_mask' is the sampling pattern "
                "before the Lambda/Theta split, shown as a mask rather than transformed."
            ),
        },
    )


def ambient_image_metrics(
    strategy: Any,
    prediction: torch.Tensor,
    target: torch.Tensor,
    context: dict[str, Any],
    batch_data: Any,
) -> dict[str, Any]:
    """``val_<m>`` and ``val_zf_<m>`` as SSDU scores them: one pass on the batch's own mask."""
    computer = strategy.validation_metrics_computer
    if not computer or not computer.get_metric_names():
        return {}
    views = strategy._metric_transform_views(
        prediction, target, strategy.config.validation, batch_data=batch_data
    )
    metrics = {f"val_{name}": value for name, value in views.compute(computer).items()}
    metrics.update(ssdu_zero_filled_metrics(strategy, context, target, batch_data))
    # The image capture shows this sample instead of drawing another one.
    strategy._last_visual_pred, strategy._last_visual_target = views.pred, views.target
    return metrics
