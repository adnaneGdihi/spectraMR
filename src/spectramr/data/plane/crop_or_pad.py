"""``CropOrPad`` on the plane: the owner's placement arithmetic, the plane's ``Pad`` and ``Crop``.

A Rust stage (``transforms::stage::crop_pad``): the centred and random placements, with the
target in voxels, mm or cm, and the pad and crop with their records; a random placement draws its
crop starts from the plane's stream, not torch's global generator. The mask-centred placement
(``mask_name``) needs the mask from Python, so it runs as a Python step: this module looks the
mask up, warns and falls back to the centre for a missing or empty mask, and hands the placement
(``plane_mask_crop_or_pad_plan``: the mask's bounding box and the owner's half-voxel centring) to
the same stage.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.spatial import Crop, Pad, _mode_option
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import SpatialTransform
from spectramr.data.stage_common import volume_args as va


class CropOrPad(SpatialTransform):
    _plane_records_history = False
    _plane_stage = "CropOrPad"

    def __init__(
        self,
        target_shape=None,
        padding_mode: str | float = 0,
        mask_name: str | None = None,
        labels: Sequence[int] | None = None,
        only_crop: bool = False,
        only_pad: bool = False,
        location: str = "center",
        units: str = "voxels",
        **kwargs,
    ):
        if target_shape is None and mask_name is None:
            raise ValueError("If mask_name is None, a target shape must be passed")
        super().__init__(**kwargs)
        if units not in ("voxels", "mm", "cm"):
            raise ValueError(f"units must be 'voxels', 'mm', or 'cm', got {units!r}")
        self.units = units
        self.target_shape = (
            None if target_shape is None else va._parse_target_shape(target_shape, units)
        )
        self.padding_mode = padding_mode
        if mask_name is not None and not isinstance(mask_name, str):
            raise ValueError(
                f"If mask_name is not None, it must be a string, not {type(mask_name)}"
            )
        if location not in ("center", "random"):
            raise ValueError(f"location must be 'center' or 'random', got {location!r}")
        if location == "random" and mask_name is not None:
            raise ValueError(
                "location='random' cannot be combined with mask_name;"
                " mask centering and random placement are mutually exclusive"
            )
        self.location = location
        if mask_name is None and labels is not None:
            raise ValueError(
                f'If mask_name is None, labels should be None, but "{labels}" was passed'
            )
        self.mask_name = mask_name
        self.labels = labels
        if only_pad and only_crop:
            raise ValueError("only_crop and only_pad cannot both be True")
        self.only_crop = only_crop
        self.only_pad = only_pad
        self.args_names = [
            "target_shape", "padding_mode", "mask_name", "labels",
            "only_crop", "only_pad", "location", "units",
        ]  # fmt: skip

    def _target(self) -> list[float | None] | None:
        if self.target_shape is None:
            return None
        return [None if v is None else float(v) for v in self.target_shape]

    def _centred(self, subject: Subject, target, units, only_crop, only_pad, seed=None) -> tuple:
        return native.plane_crop_or_pad_plan(
            [int(n) for n in subject.spatial_shape], target, units,
            [float(v) for v in subject.spacing], only_crop, only_pad, seed,
        )  # fmt: skip

    def _center_fallback(self, subject: Subject, message: str) -> tuple:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        target = self._target() or [float(n) for n in subject.spatial_shape]
        units = "voxels" if self.target_shape is None else self.units
        return self._centred(subject, target, units, False, False)

    def _mask_plan(self, subject: Subject) -> tuple:
        if self.mask_name not in subject:
            keys = tuple(subject.keys())
            return self._center_fallback(
                subject,
                f'Mask name "{self.mask_name}" not found in subject keys "{keys}".'
                " Using volume center instead",
            )
        mask = self.get_mask_from_masking_method(
            self.mask_name, subject, subject.get_image(self.mask_name).data, self.labels
        )
        plan = native.plane_mask_crop_or_pad_plan(
            torch.as_tensor(mask).bool(), self._target(), self.units,
            [float(v) for v in subject.spacing],
        )  # fmt: skip
        if plan is None:
            return self._center_fallback(
                subject,
                f'All values found in the mask "{self.mask_name}" are zero.'
                " Using volume center instead",
            )
        return plan

    def _plane_options(self) -> dict[str, object]:
        return {
            "target": self._target(),
            "units": self.units,
            "only_crop": bool(self.only_crop),
            "only_pad": bool(self.only_pad),
            "location": self.location,
            "padding_mode": _mode_option(self.padding_mode),
            "mask_name": self.mask_name,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        base = self._get_base_args()
        return self._plane_twins(Pad(0, padding_mode=self.padding_mode, **base), Crop(0, **base))

    def apply_transform(self, subject: Subject) -> Subject:
        if self.mask_name is None:
            return native.plane_stage_apply(self, subject)
        va._check_consistent_space(subject)
        return native.plane_stage_apply(self, subject, {"plan": self._mask_plan(subject)})

    _plane_native_apply = apply_transform
