"""``slice_timing_correction``: every slice of a series as if acquired at one time within the
repetition (``spectramr_io.fmri.correct_slice_timing``)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.project.series_target import series_of, target_mode
from spectramr.data.plane.project.volume_options import not_negative, one_of, positive
from spectramr.data.plane.project.volume_step import VolumeItem, VolumeStep
from spectramr.data.readers.slice_times import SOURCES, SliceTimes, read_slice_times

__all__ = ["SliceTimingCorrection"]

_USER = "slice_timing_correction"


@register_transform(
    _USER,
    randomness="none",
    placement="head_augmentation",
    modifies=("input", "target"),
)
class SliceTimingCorrection(VolumeStep):
    """``times`` is ``sidecar``, ``header`` or the acquisition time (s) of every slice."""

    user = _USER

    def __init__(
        self,
        times: str | Sequence[float],
        image: str = "input",
        target: str | None = None,
        slice_axis: int | None = None,
        tr_s: float | None = None,
        reference_s: float | None = None,
    ) -> None:
        super().__init__()
        if isinstance(times, str):
            one_of(_USER, "times", times, SOURCES)
        elif not len(times):
            raise ValueError(f"{_USER}: times names no slice")
        else:
            for t in times:
                not_negative(_USER, times=t)
        self.times = times if isinstance(times, str) else tuple(float(t) for t in times)
        self.image = image
        self.target = one_of(_USER, "target", target, (None, "follow", "keep"))
        self.slice_axis = one_of(_USER, "slice_axis", slice_axis, (None, 0, 1, 2))
        if self.slice_axis is None and not isinstance(times, str):
            raise ValueError(f"{_USER}: a list of times needs slice_axis (0, 1 or 2)")
        if tr_s is not None:
            positive(_USER, tr_s=tr_s)
        if reference_s is not None:
            not_negative(_USER, reference_s=reference_s)
        self.tr_s, self.reference_s = tr_s, reference_s
        if tr_s is not None:
            self.check_within(tr_s, "tr_s")
        self.args_names = ["times", "image", "target", "slice_axis", "tr_s", "reference_s"]

    def check_within(self, tr_s: float, said_by: str) -> None:
        """Refuse a declared time that lies after the repetition of ``tr_s`` seconds."""
        listed = () if isinstance(self.times, str) else self.times
        last = max((*listed, self.reference_s or 0.0))
        if last >= tr_s:
            raise ValueError(
                f"{_USER}: times and reference_s must lie below the repetition time, {tr_s} s by "
                f"{said_by}; got {last}"
            )

    def check(self, item: VolumeItem) -> None:
        series_of(item, self.image)
        target_mode(item, self.image, self.target)

    def run(self, item: VolumeItem) -> None:
        correct = extension_submodule(_USER, "fmri", ("correct_slice_timing",)).correct_slice_timing
        found = self._read(item)
        tr = self._repetition(item, found)
        reference = found.middle_s if self.reference_s is None else self.reference_s
        names = [self.image]
        if target_mode(item, self.image, self.target) == "follow":
            names.append("target")
        for name in names:
            series = series_of(item, name).movedim(0, -1)
            out = correct(series, found.seconds, tr, slice_axis=found.axis, reference_s=reference)
            item.write(name, out.movedim(-1, 0).contiguous())

    def _read(self, item: VolumeItem) -> SliceTimes:
        if not isinstance(self.times, str):
            return SliceTimes(self.times, self.slice_axis, None)
        path = item.entries.get("source_path")
        if not path:
            raise ValueError(f"{_USER}: the sample names no source_path to read slice times from")
        return read_slice_times(str(path), self.times, self.slice_axis)

    def _repetition(self, item: VolumeItem, found: SliceTimes) -> float:
        """The one repetition time that ``tr_s``, the loader's ``tr`` and the file agree on."""
        stamped = item.entries.get("tr")
        said = {
            "tr_s": self.tr_s,
            "the loader's tr (data.fmri.tr_seconds)": None if stamped is None else float(stamped),
            f"the {self.times}": found.tr_s,
        }
        known = {k: v for k, v in said.items() if v is not None}
        if not known:
            raise ValueError(f"{_USER}: no repetition time is known; declare tr_s")
        if not np.allclose([*known.values()], next(iter(known.values())), rtol=1e-3):
            raise ValueError(f"{_USER}: the repetition times (s) disagree: {known}")
        return next(iter(known.values()))
