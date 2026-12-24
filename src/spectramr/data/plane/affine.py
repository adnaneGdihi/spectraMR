"""``Affine`` and ``RandomAffine`` on the plane: torchio's parameters, Rust stages
(``transforms::stage::warp``) for the draws, the transform, pad value, resampling and records.

The stage builds torchio's output-to-input chain (scale, then ZXY Euler rotation and
translation, about the image centre in LPS or the origin) in float64, picks each channel's
default value (a number, ``minimum``, or the border ``mean``/``otsu`` of ``get_borders_mean``)
and resamples on the image's own grid, in float32 (float64 for float64 data). ITK composes
vnl-inverted transforms, so the map is allclose to SimpleITK's (about 1e-15 relative).
"""

from __future__ import annotations

import numpy as np

from spectramr.data.plane import draws
from spectramr.data.plane.transform import NativeStage, RandomTransform, SpatialTransform
from spectramr.data.plane_spec.spatial_names import InterpolationMixin
from spectramr.data.stage_common import volume_args as va


def _name(interpolation):
    """An interpolation as the plain name an option carries."""
    return getattr(interpolation, "value", interpolation)


def _triple(v):
    return tuple(float(x) for x in np.asarray(v, dtype=np.float64).reshape(3))


def _warp_options(op) -> dict[str, object]:
    return {
        "default_pad_value": op.default_pad_value,
        "default_pad_label": op.default_pad_label,
        "image_interpolation": _name(op.image_interpolation),
        "label_interpolation": _name(op.label_interpolation),
        "check_shape": bool(op.check_shape),
        **op._plane_select(),
    }


class RandomAffine(NativeStage, RandomTransform, SpatialTransform, InterpolationMixin):
    _plane_stage = "RandomAffine"

    def __init__(
        self,
        scales=0.1,
        degrees=10,
        translation=0,
        isotropic: bool = False,
        center: str = "image",
        default_pad_value: str | float = "minimum",
        default_pad_label: int | float = 0,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        check_shape: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.isotropic = isotropic
        va._parse_scales_isotropic(scales, isotropic)
        self.scales = self.parse_params(scales, 1, "scales", min_constraint=0)
        self.degrees = self.parse_params(degrees, 0, "degrees")
        self.translation = self.parse_params(translation, 0, "translation")
        self.center = va._parse_center(center)
        self.default_pad_value = va._parse_default_value(default_pad_value)
        self.default_pad_label = va._parse_pad_label(default_pad_label)
        self.image_interpolation = self.parse_interpolation(image_interpolation)
        self.label_interpolation = self.parse_interpolation(label_interpolation)
        self.check_shape = check_shape

    def _plane_options(self) -> dict[str, object]:
        return {
            "scales": tuple(float(v) for v in self.scales),
            "degrees": tuple(float(v) for v in self.degrees),
            "translation": tuple(float(v) for v in self.translation),
            "isotropic": bool(self.isotropic),
            "center": self.center,
            "record": bool(self.parse_input),
            **_warp_options(self),
        }

    @staticmethod
    def _sextet(name: str, params, subject) -> tuple[float, float, float]:
        u = draws.uniform(name, subject, 3)
        lows, highs = params[::2], params[1::2]
        return tuple(float(a + (b - a) * v) for a, b, v in zip(lows, highs, u, strict=True))

    def get_params(self, scales, degrees, translation, isotropic: bool, subject=None):
        scaling = self._sextet("RandomAffine.scales", scales, subject)
        if isotropic:
            scaling = (scaling[0],) * 3
        rotation = self._sextet("RandomAffine.degrees", degrees, subject)
        shift = self._sextet("RandomAffine.translation", translation, subject)
        return scaling, rotation, shift

    def _plane_templates(self) -> dict:
        twin = Affine(
            scales=1, degrees=0, translation=0, center=self.center,
            default_pad_value=self.default_pad_value, default_pad_label=self.default_pad_label,
            image_interpolation=self.image_interpolation,
            label_interpolation=self.label_interpolation,
            check_shape=self.check_shape, **self._get_base_args(),
        )  # fmt: skip
        return self._plane_twins(twin)


class Affine(NativeStage, SpatialTransform, InterpolationMixin):
    _plane_stage = "Affine"

    def __init__(
        self,
        scales,
        degrees,
        translation,
        center: str = "image",
        default_pad_value: str | float = "minimum",
        default_pad_label: int | float = 0,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        check_shape: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.scales = self.parse_params(scales, None, "scales", make_ranges=False, min_constraint=0)
        self.degrees = self.parse_params(degrees, None, "degrees", make_ranges=False)
        self.translation = self.parse_params(translation, None, "translation", make_ranges=False)
        self.center = va._parse_center(center)
        self.use_image_center = center == "image"
        self.default_pad_value = va._parse_default_value(default_pad_value)
        self.default_pad_label = va._parse_pad_label(default_pad_label)
        self.image_interpolation = self.parse_interpolation(image_interpolation)
        self.label_interpolation = self.parse_interpolation(label_interpolation)
        self.invert_transform = False
        self.check_shape = check_shape
        self.args_names = [
            "scales", "degrees", "translation", "center", "default_pad_value",
            "default_pad_label", "image_interpolation", "label_interpolation", "check_shape",
        ]  # fmt: skip

    def _plane_options(self) -> dict[str, object]:
        return {
            "scales": _triple(self.scales),
            "degrees": _triple(self.degrees),
            "translation": _triple(self.translation),
            "use_image_center": bool(self.use_image_center),
            "invert_transform": bool(self.invert_transform),
            **_warp_options(self),
        }
