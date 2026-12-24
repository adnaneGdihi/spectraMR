"""``ElasticDeformation`` and ``RandomElasticDeformation`` on the plane: torchio's parameters, Rust
stages (``transforms::stage::warp``) for the field, the control grid, the warp, the folding
warning and the records.

``plane_coarse_field`` (the public ``get_params``) and the stage draw the float32 coarse
displacement field from the plane's stream with torchio's arithmetic (``(u - 0.5) * 2 * max``,
axes 0 and 1 locked); the stage builds ``BSplineTransformInitializer``'s control grid and warps
every channel through the order-3 B-spline in float32 (float64 for float64 data), the default
value the channel minimum.
"""

from __future__ import annotations

import numpy as np

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, RandomTransform, SpatialTransform
from spectramr.data.plane_spec.spatial_names import InterpolationMixin, to_tuple
from spectramr.data.stage_common import volume_args as va


def _name(interpolation):
    """An interpolation as the plain name an option carries."""
    return getattr(interpolation, "value", interpolation)


class RandomElasticDeformation(NativeStage, RandomTransform, SpatialTransform, InterpolationMixin):
    _plane_stage = "RandomElasticDeformation"

    def __init__(
        self,
        num_control_points: int | tuple[int, int, int] = 7,
        max_displacement: float | tuple[float, float, float] = 7.5,
        locked_borders: int = 2,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_control_points = to_tuple(num_control_points, length=3)
        va._parse_num_control_points(self.num_control_points)
        self.max_displacement = to_tuple(max_displacement, length=3)
        va._parse_max_displacement(self.max_displacement)
        self.num_locked_borders = locked_borders
        if locked_borders not in (0, 1, 2):
            raise ValueError("locked_borders must be 0, 1, or 2")
        if locked_borders == 2 and 4 in self.num_control_points:
            raise ValueError(
                "Setting locked_borders to 2 and using less than 5 control"
                "points results in an identity transform. Lock fewer borders"
                " or use more control points."
            )
        self.image_interpolation = self.parse_interpolation(image_interpolation)
        self.label_interpolation = self.parse_interpolation(label_interpolation)

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_control_points": tuple(int(n) for n in self.num_control_points),
            "max_displacement": tuple(float(v) for v in self.max_displacement),
            "num_locked_borders": int(self.num_locked_borders),
            "image_interpolation": _name(self.image_interpolation),
            "label_interpolation": _name(self.label_interpolation),
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    @staticmethod
    def get_params(
        num_control_points, max_displacement, num_locked_borders: int, subject=None
    ) -> np.ndarray:
        return native.plane_coarse_field(
            draws.stream_seed("RandomElasticDeformation", subject),
            [int(n) for n in num_control_points],
            [float(v) for v in max_displacement],
            int(num_locked_borders),
        )

    def _plane_templates(self) -> dict:
        twin = ElasticDeformation(
            control_points=None,
            max_displacement=self.max_displacement,
            image_interpolation=self.image_interpolation,
            label_interpolation=self.label_interpolation,
            **self._get_base_args(),
        )
        return self._plane_twins(twin)


class ElasticDeformation(NativeStage, SpatialTransform, InterpolationMixin):
    _plane_stage = "ElasticDeformation"

    def __init__(
        self,
        control_points: np.ndarray,
        max_displacement,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.control_points = control_points
        self.max_displacement = max_displacement
        self.image_interpolation = self.parse_interpolation(image_interpolation)
        self.label_interpolation = self.parse_interpolation(label_interpolation)
        self.invert_transform = False
        self.args_names = [
            "control_points",
            "image_interpolation",
            "label_interpolation",
            "max_displacement",
        ]

    def _plane_options(self) -> dict[str, object]:
        return {
            "control_points": np.ascontiguousarray(self.control_points, dtype=np.float64),
            "max_displacement": tuple(
                float(v) for v in np.asarray(self.max_displacement, dtype=np.float64).reshape(3)
            ),
            "invert_transform": bool(self.invert_transform),
            "image_interpolation": _name(self.image_interpolation),
            "label_interpolation": _name(self.label_interpolation),
            **self._plane_select(),
        }
