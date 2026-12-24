"""``HomomorphicBiasFieldDecomposition`` and ``HomomorphicBiasFieldCorrection`` as Rust stages
(``transforms::project::homomorphic``).

The Gaussian low-pass matches the owner's float32 ``conv2d`` to its rounding (allclose, not
bitwise). The constructors' checks run in Rust (``plane_project_check``) with the owner's
messages.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform

__all__ = ["HomomorphicBiasFieldCorrection", "HomomorphicBiasFieldDecomposition"]


@register_transform(
    "homomorphic_bias_field",
    randomness="none",
    placement="declared",
    produces=("log_anatomy", "log_bias"),
)
class HomomorphicBiasFieldDecomposition(NativeStage, Transform):
    _plane_stage = "HomomorphicBiasFieldDecomposition"

    def __init__(
        self,
        epsilon: float = 1e-6,
        smoothness: float = 8.0,
        kernel_size: int = 31,
        image_key: str = "image",
        store_bias_key: str = "log_bias",
        store_anatomy_key: str = "log_anatomy",
        enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "HomomorphicBiasFieldDecomposition",
            {"smoothness": smoothness, "kernel_size": kernel_size},
        )
        self.epsilon = epsilon
        self.smoothness = smoothness
        self.kernel_size = kernel_size
        self.image_key = image_key
        self.store_bias_key = store_bias_key
        self.store_anatomy_key = store_anatomy_key
        self.enabled = enabled


@register_transform(
    "homomorphic_bias_correction",
    randomness="none",
    placement="declared",
    produces=("input_log_bias",),
)
class HomomorphicBiasFieldCorrection(NativeStage, Transform):
    _plane_stage = "HomomorphicBiasFieldCorrection"

    def __init__(
        self,
        smoothness: float = 8.0,
        kernel_size: int = 31,
        foreground_fraction: float = 0.05,
        image_key: str = "input",
        store_bias_key: str = "input_log_bias",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "HomomorphicBiasFieldCorrection",
            {
                "smoothness": smoothness,
                "kernel_size": kernel_size,
                "foreground_fraction": foreground_fraction,
            },
        )
        self.smoothness = smoothness
        self.kernel_size = kernel_size
        self.foreground_fraction = float(foreground_fraction)
        self.image_key = image_key
        self.store_bias_key = store_bias_key
