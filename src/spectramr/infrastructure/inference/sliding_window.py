"""Sliding-window inference: the model call stays in torch, the stitch is spectramr_io's."""

from collections.abc import Callable, Sequence

import torch

from spectramr.core.native_extension import extension_for, extension_submodule
from spectramr.models.interfaces.bottleneck import partial_views

_SYMBOLS = (
    "window_plan",
    "window_extract_into",
    "window_weight_into",
    "window_accumulate_into",
    "window_finish_into",
    "window_check_pair",
)


extension_for("sliding-window inference", _SYMBOLS)
_window = extension_submodule("sliding-window inference", "window")


def _partial_view(
    predictor: Callable[[torch.Tensor], torch.Tensor], what: str
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Each call sees one window of every sample; declared so an embedding capture refuses it."""

    def call(x: torch.Tensor) -> torch.Tensor:
        with partial_views(what):
            return predictor(x)

    return call


def sliding_window_inference(
    inputs: torch.Tensor,
    roi_size: Sequence[int],
    predictor: Callable[[torch.Tensor], torch.Tensor],
    sw_batch_size: int = 1,
    overlap: float = 0.25,
    mode: str = "gaussian",
) -> torch.Tensor:
    """Stitch ``predictor`` over overlapping windows of ``inputs`` ``(B, C, D, H, W)``.

    ``sw_batch_size`` windows share a predictor call, stacked window-major along dim 0;
    ``mode`` is ``gaussian`` or ``constant`` and anything else raises.
    """
    return _window.sliding_window_inference(
        inputs,
        roi_size,
        _partial_view(predictor, "3-D sliding-window inference"),
        sw_batch_size,
        overlap,
        mode,
    )


def sliding_window_inference_2d(
    inputs: torch.Tensor,
    roi_size: Sequence[int],
    predictor: Callable[[torch.Tensor], torch.Tensor],
    overlap: float = 0.25,
    mode: str = "gaussian",
) -> torch.Tensor:
    """The 2-D stitch of ``inputs`` ``(B, C, H, W)``, one window per predictor call."""
    return _window.sliding_window_inference_2d(
        inputs,
        roi_size,
        _partial_view(predictor, "2-D sliding-window inference"),
        overlap,
        mode,
    )


__all__ = ["sliding_window_inference", "sliding_window_inference_2d"]
