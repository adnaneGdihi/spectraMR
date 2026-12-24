"""``Blur``/``RandomBlur`` and ``RescaleIntensity`` on the plane: torchio's parameters, Rust stages
(``transforms::stage::filters``).

Blur is scipy's ``gaussian_filter`` per channel (``kernels::conv``; float32 and float64 data
only, as scipy filters in the data's dtype); its weights use libm ``exp``, so a float32 result is
within one ulp of scipy's. Rescale runs torchio's percentile, clip and affine map in numpy's
rounding order; the warnings for an empty mask and a constant image are torchio's. A masking
method runs in Python (a Python step) and hands its masks to the same stage.
"""

from __future__ import annotations

import torch

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import IntensityTransform, NativeStage, RandomTransform


class Blur(NativeStage, IntensityTransform):
    _plane_stage = "Blur"

    def __init__(self, std, **kwargs):
        super().__init__(**kwargs)
        self.std = std
        self.args_names = ["std"]


class RandomBlur(NativeStage, RandomTransform, IntensityTransform):
    _plane_stage = "RandomBlur"

    def __init__(self, std: float | tuple[float, float] = (0, 2), **kwargs):
        super().__init__(**kwargs)
        self.std_ranges = self.parse_params(std, None, "std", min_constraint=0)

    def _plane_options(self) -> dict[str, object]:
        return {
            "std_ranges": self.std_ranges,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        return self._plane_twins(Blur({}, **self._get_base_args()))

    def get_params(self, std_ranges, subject=None) -> tuple[float, float, float]:
        u = draws.uniform("RandomBlur", subject, 3)
        lows, highs = std_ranges[::2], std_ranges[1::2]
        sx, sy, sz = (float(a + (b - a) * v) for a, b, v in zip(lows, highs, u, strict=True))
        return sx, sy, sz


class RescaleIntensity(IntensityTransform):
    _plane_stage = "RescaleIntensity"

    def __init__(
        self,
        out_min_max=(0, 1),
        percentiles=(0, 100),
        masking_method=None,
        in_min_max=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.masking_method = masking_method
        self.out_min_max = out_min_max
        self.in_min_max = in_min_max
        self.out_min, self.out_max = self._parse_range(out_min_max, "out_min_max")
        self.percentiles = self._parse_range(
            percentiles, "percentiles", min_constraint=0, max_constraint=100
        )
        if self.in_min_max is not None:
            self.in_min_max = self._parse_range(self.in_min_max, "in_min_max")
        self.args_names = ["out_min_max", "percentiles", "masking_method", "in_min_max"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "percentiles": tuple(self.percentiles),
            "out_min_max": (self.out_min, self.out_max),
            "in_min_max": None if self.in_min_max is None else tuple(self.in_min_max),
            "masked": self.masking_method is not None,
            **self._plane_select(),
        }

    def apply_transform(self, subject: Subject) -> Subject:
        masks = None
        if self.masking_method is not None:
            masks = {
                name: torch.as_tensor(
                    self.get_mask_from_masking_method(self.masking_method, subject, image.data)
                ).bool()
                for name, image in self.get_images_dict(subject).items()
            }
        return native.plane_stage_apply(self, subject, {"masks": masks})

    _plane_native_apply = apply_transform
