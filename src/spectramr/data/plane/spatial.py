"""``Crop``, ``Pad``, ``Flip`` and ``RandomFlip``: the owner's semantics as Rust stages.

Each image's voxels go through one native gather (``transforms::stage::{crop_pad,flip}``) into a
new buffer, bitwise equal to the owner's for every dtype; the affine origin shift is nibabel's
``apply_affine``, also native and bitwise. Pad modes ``mean``, ``median``, ``linear_ramp``,
``empty`` and a callable mode raise NotImplementedError instead of being approximated (``mean``
and ``median`` warn first for integer data, as the owner does). ``RandomFlip``'s draw, selection
and twin record run in Rust; Python resolves axes named by orientation before handing them over.
"""

from __future__ import annotations

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import NativeStage, RandomTransform, SpatialTransform
from spectramr.data.plane_spec.spatial_args import (
    PADDING_MODES,
    _ensure_axes_indices,
    _parse_axes,
    check_padding_mode,
)


def _mode_option(mode):
    """A padding mode as an option: a callable becomes the marker the stage refuses."""
    if callable(mode):
        return {"callable": True}
    return mode


class Crop(SpatialTransform):
    _plane_stage = "Crop"

    def __init__(self, cropping, copy=True, **kwargs):
        self._copy_patch = copy
        # The patch is copied by the cropper, so the base class must not copy the subject.
        super().__init__(copy=False, **kwargs)
        self.bounds_parameters = self.parse_bounds(cropping)
        self.cropping = cropping
        self.args_names = ["cropping"]

    def _plane_options(self) -> dict[str, object]:
        return {"bounds": tuple(int(v) for v in self.bounds_parameters), **self._plane_select()}

    def apply_transform(self, subject: Subject) -> Subject:
        if self._copy_patch:
            subject = subject._plane_copy(False)
        subject = native.plane_stage_apply(self, subject)
        if self._copy_patch:
            subject._plane_materialize()
        return subject

    _plane_native_apply = apply_transform

    def is_invertible(self):
        return True

    def inverse(self):
        return Pad(self.cropping)


class Pad(NativeStage, SpatialTransform):
    PADDING_MODES = PADDING_MODES
    _plane_stage = "Pad"

    def __init__(self, padding, padding_mode: str | float = 0, **kwargs):
        super().__init__(**kwargs)
        self.bounds_parameters = self.parse_bounds(padding)
        self.padding = padding
        self.check_padding_mode(padding_mode)
        self.padding_mode = padding_mode
        self.args_names = ["padding", "padding_mode"]

    @classmethod
    def check_padding_mode(cls, padding_mode):
        check_padding_mode(padding_mode)

    def _plane_options(self) -> dict[str, object]:
        return {
            "bounds": tuple(int(v) for v in self.bounds_parameters),
            "padding_mode": _mode_option(self.padding_mode),
            **self._plane_select(),
        }

    def is_invertible(self):
        return True

    def inverse(self):
        return Crop(self.padding)


class Flip(SpatialTransform):
    _plane_stage = "Flip"

    def __init__(self, axes, **kwargs):
        super().__init__(**kwargs)
        self.axes = _parse_axes(axes)
        self.args_names = ["axes"]

    def _plane_options(self) -> dict[str, object]:
        return {"axes": tuple(self.axes), **self._plane_select()}

    def apply_transform(self, subject: Subject) -> Subject:
        axes = [int(a) for a in _ensure_axes_indices(subject, self.axes)]
        return native.plane_stage_apply(self, subject, {"axes": axes})

    _plane_native_apply = apply_transform

    def is_invertible(self):
        return True

    def inverse(self):
        return self


class RandomFlip(RandomTransform, SpatialTransform):
    _plane_stage = "RandomFlip"

    def __init__(
        self,
        axes: int | tuple[int, ...] = 0,
        flip_probability: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.axes = _parse_axes(axes)
        self.flip_probability = self.parse_probability(flip_probability)

    def _plane_options(self) -> dict[str, object]:
        return {
            "axes": tuple(self.axes),
            "flip_probability": self.flip_probability,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def apply_transform(self, subject: Subject) -> Subject:
        axes = [int(a) for a in _ensure_axes_indices(subject, self.axes)]
        return native.plane_stage_apply(self, subject, {"axes": axes})

    _plane_native_apply = apply_transform

    def _plane_templates(self) -> dict:
        return self._plane_twins(Flip(0, **self._get_base_args()))

    @staticmethod
    def get_params(probability: float, subject: Subject | None = None) -> list[bool]:
        return [probability > u for u in draws.uniform("RandomFlip", subject, 3)]
