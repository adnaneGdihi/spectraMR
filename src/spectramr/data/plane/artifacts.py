"""``Ghosting``/``RandomGhosting`` and ``Spike``/``RandomSpike`` on the plane: torchio's
parameters and its ``fft`` kernel, the k-space work
in Rust stages (``transforms::stage::artifacts`` over ``transforms::kspace`` and ``kernels::fft``'s
centred convention), draws and records included. Axes named by orientation make
``RandomGhosting`` a Python step that checks the orientation and drops them, as torchio does.

The output is float32, or float64 for float64 data (complex data is refused by the plane's
promotion). Spike positions are fractions of each axis, drawn from the plane's stream in
float64 (torchio draws float32); a parameter that leaves the image unchanged (no ghost, zero
intensity, no spike) leaves its data untouched, as torchio does.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import (
    IntensityTransform,
    NativeStage,
    RandomTransform,
    per_image,
)


def _rows(v):
    """``np.asarray(v).astype(float64).reshape(-1, 3)`` as nested lists."""
    return np.asarray(v).astype(np.float64).reshape(-1, 3).tolist()


class Ghosting(NativeStage, IntensityTransform):
    _plane_stage = "Ghosting"

    def __init__(self, num_ghosts, axis, intensity, restore, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
        self.num_ghosts = num_ghosts
        self.intensity = intensity
        self.restore = restore
        self.args_names = ["num_ghosts", "axis", "intensity", "restore"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_ghosts": per_image(self.num_ghosts, int),
            "axis": per_image(self.axis, int),
            "intensity": per_image(self.intensity, float),
            "restore": per_image(self.restore, lambda v: None if v is None else float(v)),
            **self._plane_select(),
        }


class RandomGhosting(RandomTransform, IntensityTransform):
    _plane_stage = "RandomGhosting"

    def __init__(
        self,
        num_ghosts: int | tuple[int, int] = (4, 10),
        axes=(0, 1, 2),
        intensity: float | tuple[float, float] = (0.5, 1),
        restore: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if axes is None:
            raise ValueError("Axes cannot be None")
        axes = (axes,) if isinstance(axes, (int, str)) else tuple(axes)
        assert isinstance(axes, Iterable)
        for axis in axes:
            if not isinstance(axis, str) and axis not in (0, 1, 2):
                raise ValueError(f'Axes must be in (0, 1, 2), not "{axes}"')
        self.axes = axes
        self.num_ghosts_range = self._parse_range(
            num_ghosts, "num_ghosts", min_constraint=0, type_constraint=int
        )
        self.intensity_range = self._parse_range(intensity, "intensity_range", min_constraint=0)
        if restore is None:
            self.restore = None
        else:
            self.restore = self._parse_range(restore, "restore", min_constraint=0, max_constraint=1)

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_ghosts_range": tuple(int(v) for v in self.num_ghosts_range),
            "axes": tuple(self.axes),
            "intensity_range": self.intensity_range,
            "restore": self.restore,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def apply_transform(self, subject: Subject) -> Subject:
        named = any(isinstance(axis, str) for axis in self.axes)
        if named and self.get_images_dict(subject):
            subject.check_consistent_orientation()
        # The stage reads the flag only for a named axis; integer axes take no call value.
        return native.plane_stage_apply(self, subject, {"orientation_checked": True} if named else None)

    def _plane_templates(self) -> dict:
        return self._plane_twins(Ghosting(0, 0, 0, None, **self._get_base_args()))

    _plane_native_apply = apply_transform

    def get_params(self, num_ghosts_range, axes, intensity_range, restore_range, subject=None):
        ng_min, ng_max = num_ghosts_range
        (k,) = draws.below("RandomGhosting.num_ghosts", subject, ng_max - ng_min + 1, 1)
        (a,) = draws.below("RandomGhosting.axis", subject, len(axes), 1)
        (intensity,) = draws.uniform("RandomGhosting.intensity", subject, 1, *intensity_range)
        restore = None
        if restore_range is not None:
            (restore,) = draws.uniform("RandomGhosting.restore", subject, 1, *restore_range)
        return ng_min + k, axes[a], intensity, restore


class Spike(NativeStage, IntensityTransform):
    _plane_stage = "Spike"

    def __init__(self, spikes_positions, intensity, **kwargs):
        super().__init__(**kwargs)
        self.spikes_positions = spikes_positions
        self.intensity = intensity
        self.args_names = ["spikes_positions", "intensity"]
        self.invert_transform = False

    def _plane_options(self) -> dict[str, object]:
        return {
            "spikes_positions": per_image(self.spikes_positions, _rows),
            "intensity": per_image(self.intensity, float),
            "invert": bool(self.invert_transform),
            **self._plane_select(),
        }


class RandomSpike(NativeStage, RandomTransform, IntensityTransform):
    _plane_stage = "RandomSpike"

    def __init__(
        self,
        num_spikes: int | tuple[int, int] = (1, 1),
        intensity: float | tuple[float, float] = (1, 3),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.intensity_range = self._parse_range(intensity, "intensity_range")
        self.num_spikes_range = self._parse_range(
            num_spikes, "num_spikes", min_constraint=0, type_constraint=int
        )

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_spikes_range": tuple(int(v) for v in self.num_spikes_range),
            "intensity_range": self.intensity_range,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        return self._plane_twins(Spike({}, {}, **self._get_base_args()))

    def get_params(self, num_spikes_range, intensity_range, subject=None):
        ns_min, ns_max = (int(v) for v in num_spikes_range)
        (k,) = draws.below("RandomSpike.num_spikes", subject, ns_max - ns_min + 1, 1)
        (intensity,) = draws.uniform("RandomSpike.intensity", subject, 1, *intensity_range)
        n = ns_min + k
        u = draws.uniform("RandomSpike.positions", subject, 3 * n) if n else []
        return np.asarray(u, dtype=np.float64).reshape(n, 3), intensity
