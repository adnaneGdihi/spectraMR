"""Repetition-kernel denoiser: a kernel read from one repetition filters another.

The network sees only ``kernel_source`` (a repetition whose noise is independent
of the input's) and returns a row-stochastic averaging kernel per pixel; the
output is that kernel applied to the input's coil images. Conditionally on the
kernel source the estimate is linear in the input, so its risk is Mallows'
``C_L`` and its noise variance is ``sigma^2 * sum_j w_ij^2`` exactly
(``models/blocks/kernel_prediction.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.kernel_prediction import KernelPredictionHead
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.registry import register_model

_COMPLEX_UNET = ChildNode(type="complex_unet")


@register_model(
    name="kernel_prediction_denoiser",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="kspace",
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class KernelPredictionDenoiser(nn.Module):
    """K-space in, k-space out; one real kernel shared by every coil and by Re/Im.

    Args:
        in_channels: Real channels of the input (``2 * coils``, interleaved).
        out_channels: Must equal ``in_channels``: a kernel cannot change the coil count.
        window_size: Odd side of the averaging window.
        kernel: ``{type, params}`` of the model that maps the kernel source's coil
            images to the logits; the parent builds it with ``feature_domain="image"``.
    """

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "kernel": ChildSlot(forced=frozenset({"in_channels", "out_channels", "feature_domain"})),
    }

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        window_size: int = 9,
        kernel: ChildNode | Mapping[str, Any] = _COMPLEX_UNET,
    ) -> None:
        super().__init__()
        if in_channels != out_channels or in_channels % 2:
            raise ValueError(
                "kernel_prediction_denoiser filters interleaved coil k-space in place: "
                f"in_channels must be even and equal out_channels, got {in_channels}, {out_channels}"
            )
        self.head = KernelPredictionHead(window_size)
        # Interleaved models emit an even channel count; the spare one is dropped.
        logits = self.head.logit_channels
        self.kernel_net = build_child(
            KernelPredictionDenoiser,
            "kernel",
            kernel,
            forced={
                "in_channels": in_channels,
                "out_channels": logits + logits % 2,
                "feature_domain": "image",
            },
        )

    def forward(
        self, x: torch.Tensor, kernel_source: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        """Filter ``x`` with the kernel predicted from ``kernel_source`` (same layout)."""
        del kwargs
        if kernel_source is None:
            raise ValueError(
                "kernel_prediction_denoiser needs `kernel_source`, a repetition other than "
                "the input; set data.n2n_pairing: kernel_source so the strategy supplies it."
            )
        if kernel_source.shape != x.shape:
            raise ValueError(
                f"kernel_source {tuple(kernel_source.shape)} does not match the input "
                f"{tuple(x.shape)}"
            )
        guide = as_interleaved(ifft2c(as_complex_coils(kernel_source, name="kernel_source")))
        logits = self.kernel_net(guide)
        if logits.shape[1] < self.head.logit_channels:
            raise ValueError(
                f"the kernel model returned {logits.shape[1]} channels; a window of "
                f"{self.head.window} needs {self.head.logit_channels}"
            )
        image = as_interleaved(ifft2c(as_complex_coils(x, name="input")))
        filtered, _ = self.head(logits[:, : self.head.logit_channels].float(), image)
        return as_interleaved(fft2c(as_complex_coils(filtered)))
