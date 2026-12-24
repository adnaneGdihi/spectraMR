"""``Resample``, ``Resize`` and ``RandomAnisotropy`` on the plane: torchio's protocol as Rust stages
(``transforms::stage::resample``). A ``Resample`` onto a file, an ``Image`` object or with a
``pre_affine_name`` resolves its target in Python (a Python step) and hands it to the stage.

The stage turns the image's RAS affine into SimpleITK's LPS grid, builds the spacing
reference or the ``(shape, affine)`` grid and resamples with ``kernels::interp``: bitwise against
SimpleITK on axis-aligned grids. ``antialias=True`` on an intensity image first smooths it with
ITK's recursive Gaussian (``kernels::conv::recursive``), bitwise against torchio, and returns
float32 as torchio does. The seven windowed-sinc and Gaussian interpolators raise
``NotImplementedError`` by name.
"""

from __future__ import annotations

from collections.abc import Iterable, Sized
from pathlib import Path

import numpy as np

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.crop_or_pad import CropOrPad
from spectramr.data.plane.image import Image, ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import NativeStage, RandomTransform, SpatialTransform
from spectramr.data.plane_spec.spatial_names import (
    InterpolationMixin,
    parse_interpolation,
    to_tuple,
)
from spectramr.data.stage_common import volume_args as va


def _name(interpolation):
    """An interpolation as the plain name an option carries."""
    return getattr(interpolation, "value", interpolation)


def _grid_or_spacing(resolved: tuple) -> tuple:
    """A resolved target with its shape as ints and its affine as float64, as options carry them."""
    kind, value = resolved
    if kind == "spacing":
        return kind, tuple(float(v) for v in value)
    shape, affine = value
    return kind, (tuple(int(n) for n in shape), np.ascontiguousarray(affine, dtype=np.float64))


class Resample(SpatialTransform, InterpolationMixin):
    _plane_stage = "Resample"
    _parse_spacing = staticmethod(va._parse_spacing)
    check_affine = staticmethod(va.check_affine)
    check_affine_key_presence = staticmethod(va.check_affine_key_presence)

    def __init__(
        self,
        target=1,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        pre_affine_name: str | None = None,
        scalars_only: bool = False,
        antialias: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target = target
        self.image_interpolation = parse_interpolation(image_interpolation)
        self.label_interpolation = parse_interpolation(label_interpolation)
        self.pre_affine_name = pre_affine_name
        self.scalars_only = scalars_only
        self.antialias = antialias
        self.args_names = [
            "target", "image_interpolation", "label_interpolation",
            "pre_affine_name", "scalars_only", "antialias",
        ]  # fmt: skip

    def _target_option(self) -> tuple:
        """The target as the stage reads it; ``("python",)`` where a file, an ``Image`` or a
        ``pre_affine_name`` needs the Python step."""
        target = self.target
        if self.pre_affine_name is not None or isinstance(target, (Path, Image)):
            return ("python",)
        if isinstance(target, str):
            return ("python",) if Path(target).is_file() else ("image", target)
        return _grid_or_spacing(self._resolve_target(target, None))

    def _plane_options(self) -> dict[str, object]:
        return {
            "target": self._target_option(),
            "skip": None,
            "image_interpolation": _name(self.image_interpolation),
            "label_interpolation": _name(self.label_interpolation),
            "scalars_only": bool(self.scalars_only),
            "antialias": bool(self.antialias),
            **self._plane_select(),
        }

    def apply_transform(self, subject: Subject) -> Subject:
        if self.pre_affine_name is not None:
            self.check_affine_key_presence(self.pre_affine_name, subject)
        skip = None
        images = subject.get_images_dict(
            intensity_only=False, include=self.include, exclude=self.exclude
        )
        for name, image in images.items():
            if self.target is image or self._is_target_image(image, subject):
                skip = name
                continue
            if self.scalars_only and not isinstance(image, ScalarImage):
                continue
            if self.pre_affine_name is not None and self.pre_affine_name in image:
                self.check_affine(self.pre_affine_name, image)
                image.affine = np.asarray(image[self.pre_affine_name]) @ image.affine
        target = _grid_or_spacing(self._resolve_target(self.target, subject))
        return native.plane_stage_apply(self, subject, {"target": target, "skip": skip})

    _plane_native_apply = apply_transform

    def _is_target_image(self, image: Image, subject: Subject) -> bool:
        if not isinstance(self.target, str):
            return False
        try:
            return subject.get_image(self.target) is image
        except KeyError:
            return False

    def _resolve_target(self, target, subject: Subject) -> tuple[str, object]:
        """``("grid", (shape, affine))`` or ``("spacing", (sx, sy, sz))``, as torchio's."""
        if isinstance(target, (str, Path, Image)):
            if isinstance(target, Image):
                image = target
            elif Path(target).is_file():
                image = ScalarImage(target)
            else:
                try:
                    image = subject.get_image(target)
                except KeyError as error:
                    raise ValueError(
                        f'Image name "{target}" not found in subject. If "{target}" is a path,'
                        " it does not exist or permission has been denied"
                    ) from error
            return "grid", (image.spatial_shape, image.affine)
        if isinstance(target, (int, float)):
            return "spacing", self._parse_spacing(target)
        if isinstance(target, tuple) and len(target) == 2:
            shape, affine = target
            if not (isinstance(shape, Sized) and len(shape) == 3):
                raise RuntimeError(
                    f'Target shape must be a sequence of three integers, but "{shape}" was passed'
                )
            if not isinstance(affine, np.ndarray) or affine.shape != (4, 4):
                raise RuntimeError(
                    f"Target affine must have shape (4, 4) but the following was passed:\n{shape}"
                )
            return "grid", (shape, affine)
        if isinstance(target, Sized) and isinstance(target, Iterable) and len(target) == 3:
            return "spacing", self._parse_spacing(target)
        raise RuntimeError(f'Target not understood: "{target}"')


class Resize(NativeStage, SpatialTransform, InterpolationMixin):
    _plane_records_history = False
    _plane_stage = "Resize"

    def __init__(
        self,
        target_shape,
        image_interpolation: str = "linear",
        label_interpolation: str = "nearest",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_shape = np.asarray(to_tuple(target_shape, length=3))
        self.image_interpolation = parse_interpolation(image_interpolation)
        self.label_interpolation = parse_interpolation(label_interpolation)
        self.args_names = ["target_shape", "image_interpolation", "label_interpolation"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "target_shape": tuple(int(v) for v in self.target_shape),
            "image_interpolation": _name(self.image_interpolation),
            "label_interpolation": _name(self.label_interpolation),
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        base = self._get_base_args()
        interpolations = {
            "image_interpolation": self.image_interpolation,
            "label_interpolation": self.label_interpolation,
        }
        resample = Resample(1, **interpolations, **base)
        return {**self._plane_twins(resample), **CropOrPad(1, **base)._plane_templates()}


class RandomAnisotropy(NativeStage, RandomTransform, InterpolationMixin):
    _plane_stage = "RandomAnisotropy"
    parse_axes = staticmethod(va.parse_axes)

    def __init__(
        self,
        axes: int | tuple[int, ...] = (0, 1, 2),
        downsampling: float | tuple[float, float] = (1.5, 5),
        image_interpolation: str = "linear",
        scalars_only: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.axes = self.parse_axes(axes)
        self.downsampling_range = self._parse_range(downsampling, "downsampling", min_constraint=1)
        self.image_interpolation = self.parse_interpolation(image_interpolation)
        self.scalars_only = scalars_only

    def _plane_options(self) -> dict[str, object]:
        return {
            "axes": tuple(int(a) for a in self.axes),
            "downsampling_range": tuple(self.downsampling_range),
            "image_interpolation": _name(self.image_interpolation),
            "scalars_only": bool(self.scalars_only),
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def get_params(self, axes, downsampling_range, subject: Subject | None = None):
        (index,) = draws.below("RandomAnisotropy.axis", subject, len(axes), 1)
        (downsampling,) = draws.uniform(
            "RandomAnisotropy.downsampling", subject, 1, *downsampling_range
        )
        return axes[index], downsampling

    def _plane_templates(self) -> dict:
        shared = {"scalars_only": self.scalars_only, **self._get_base_args()}
        down = Resample(1, image_interpolation="nearest", **shared)
        up = Resample(1, image_interpolation=self.image_interpolation, **shared)
        return self._plane_twins(down, up, tags=("Resample", "Resample+"))
