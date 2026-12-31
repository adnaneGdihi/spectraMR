"""Items of session files (:mod:`spectramr.data.session_file`), one slice an item, with the keys the
``session`` items of ``scanner_twin`` and of the measured sessions have."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.data.plane.datasets._measured_session import measured_session_item
from spectramr.data.plane.datasets._scanner_twin_targets import unit_coils
from spectramr.data.plane.datasets.real_sessions import TRUTH_KEYS
from spectramr.data.session_faults import faults_of
from spectramr.data.session_file import SCANNER_ERRORS, SessionFile, is_session_file
from spectramr.data.session_slots import FileSettings, SessionSlots
from spectramr.infrastructure.physics.calibration_core import core_extent
from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.scan_axes import line_fits, lines_along
from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

__all__ = ["SessionFileDataset", "estimated_maps", "find_session_files", "noise_of", "one_set"]

#: Object maps in the k-space's units, which are served in the item's scale.
_IMAGE_UNITS = ("pd", "perfusion")
#: Object maps served without a flag: a file that lacks them has items without the key.
_OF_THE_OBJECT = ("map_mask", "perfusion")
#: Estimated coil maps one worker holds: 0.5 GB of four coils of 256 x 256.
_KEPT_ESTIMATES = 256


def find_session_files(folder: str | Path) -> list[Path]:
    """The session files directly in ``folder``, by name; none raises."""
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"{folder}: no such folder of session files")
    found = [p for p in sorted(Path(folder).iterdir()) if is_session_file(p)]
    if not found:
        raise ValueError(f"{folder}: holds no session file")
    return found


class SessionFileDataset(torch.utils.data.Dataset):
    """Every slice of ``paths``, in order. ``slots``: the inputs of the arm that reads them.
    ``allow_missing``: serve a file with fewer contrasts, flagged by ``contrast_present``."""

    def __init__(
        self, paths: Sequence[str | Path], slots: SessionSlots, *, allow_missing: bool
    ) -> None:
        self.files = [SessionFile(p) for p in paths]
        self.matched = [slots.match(f) for f in self.files]
        incomplete = [
            str(f.path)
            for f, m in zip(self.files, self.matched, strict=True)
            if any(name not in f.scanned for _, name in m)
        ]
        if incomplete and not allow_missing:
            raise ValueError(
                f"{incomplete[:3]} lack contrasts of the arm, whose network takes no 'present': it "
                "cannot be told that a contrast is missing"
            )
        self._flags_missing = bool(incomplete)
        # What no slice changes; an unusable setting is refused here, not at the first item.
        self._settings = [
            FileSettings.of(f, m) for f, m in zip(self.files, self.matched, strict=True)
        ]
        self._faults = faults_of(
            [(f.faults, f.names) for f in self.files],
            [[name for _, name in m] for m in self.matched],
        )
        self._estimates: dict[tuple[int, int], torch.Tensor] = {}
        self.rows = [(i, s) for i, f in enumerate(self.files) for s in range(f.slices)]

    def refuse_unlike(self) -> None:
        """Raise unless items of all files can be one batch: the same coils, matrix, origin and keys."""

        def layout(file: SessionFile) -> tuple[Any, ...]:
            return (*file.shapes[f"contrasts/{file.scanned[0]}/kspace"][1:], file.origin)

        def keys(at: int) -> set[str]:
            shapes, rows = self.files[at].shapes, self._settings[at].rows
            held = {k for k in (*TRUTH_KEYS, *_OF_THE_OBJECT) if _key_of(k) in shapes}
            pairs = zip(self.matched[at], rows, strict=True)
            return held | {f"{k} of {slot.protocol}" for (slot, _), row in pairs for k in row}

        first = keys(0)
        for at, file in enumerate(self.files):
            if layout(file) != layout(self.files[0]):
                raise ValueError(
                    "files of one batch share (coils, rows, columns, origin); "
                    f"{self.files[0].path.name} has {layout(self.files[0])}, {file.path.name}: {layout(file)}"
                )
            if unlike := sorted(first ^ keys(at)):
                raise ValueError(
                    f"files of one batch hold and state the same: {unlike[:4]} are in one of "
                    f"{self.files[0].path.name} and {file.path.name}, not in the other"
                )

    def __len__(self) -> int:
        return len(self.rows)

    def split_records(self) -> list[dict[str, Any]]:
        return [{"subject_id": f.subject, "file_id": str(f.path.resolve())} for f in self.files]

    def provenance(self) -> dict[str, Any]:
        return {
            "people": len({f.subject for f in self.files}),
            "files": len(self.files),
            "slices": len(self),
        }

    def line_axes(self) -> set[int]:
        """The k-space axes the undersampled lines step along, from each file's first masks."""
        axes: set[int] = set()
        for file in self.files:
            for name in file.scanned:
                mask = _held(file.plane(f"contrasts/{name}/mask", 0))
                fits = line_fits(mask).values()
                # Both: fully sampled, so nothing aliases.
                if any(fits) and not all(fits):
                    axes.add(lines_along(mask, file.stated[name].get("phase_encode_axis")))
        return axes

    @property
    def phase_encode_axis(self) -> int | None:
        """The axis that every scan of the files states, else None."""
        found = {f.stated[n].get("phase_encode_axis") for f in self.files for n in f.scanned}
        (only, *more) = found
        return None if more or only is None else int(only)

    def __getitem__(self, index: int) -> dict[str, Any]:
        which, plane = self.rows[index]
        file, matched, settings = self.files[which], self.matched[which], self._settings[which]
        coils, h, w = file.shapes[f"contrasts/{file.scanned[0]}/kspace"][1:]
        n = len(matched)
        kspace = torch.zeros((n, coils, h, w), dtype=torch.complex64)
        masks, observed, reference = (torch.zeros((n, h, w)) for _ in range(3))
        vectors, present = settings.vectors.clone(), torch.zeros(n)
        shared: torch.Tensor | None = None
        read: str | None = None
        for i, (_, name) in enumerate(matched):
            if name is None or name not in file.scanned:
                continue
            where = f"contrasts/{name}"
            mask = _held(file.plane(f"{where}/mask", plane)).to(torch.float32)
            kspace[i] = _held(file.plane(f"{where}/kspace", plane)) * mask
            key = file.maps_key(name)
            if key is None:
                shared = self._estimated(which, plane) if shared is None else shared
            elif key != read:
                shared, read = one_set(file, shared, _held(file.coil_maps(key, plane))), key
            vectors[i, 10] = noise_of(settings.noise[i], plane, kspace[i], mask)
            masks[i], present[i] = mask, 1.0
            observed[i] = (_held(shared).conj() * ifft2c(kspace[i])).sum(0).abs()
            if (image := file.plane(f"{where}/reference", plane)) is not None:
                reference[i] = image
        if observed.amax() <= 0:
            raise ValueError(f"{file.path} slice {plane}: the k-space is empty")
        item = measured_session_item(
            observed=observed,
            reference=reference,
            kspace=kspace,
            masks=masks,
            maps=_held(shared),
            rows=[dict(row) for row in settings.rows],
            vectors=vectors,
            has_reference=settings.has_reference,
            subject=file.subject,
            file_id=f"{file.path.stem}-slice{plane:02d}",
            plane=plane,
            sources=settings.sources if file.origin == "measured" else None,
        )
        item.update(self._truth(file, plane, item["scale"], [name for _, name in matched]))
        if self._faults is not None:
            item["fault_strength"], item["fault_known"] = (v.clone() for v in self._faults[which])
        if self._flags_missing:
            item["contrast_present"] = present
        return item

    def _estimated(self, which: int, plane: int) -> torch.Tensor:
        """An estimate takes seconds, so it is kept, up to a number of slices."""
        if (key := (which, plane)) not in self._estimates:
            if len(self._estimates) >= _KEPT_ESTIMATES:
                self._estimates.pop(next(iter(self._estimates)))
            self._estimates[key] = estimated_maps(self.files[which], plane)
        return self._estimates[key]

    def _truth(
        self, file: SessionFile, plane: int, scale: torch.Tensor, names: Sequence[str | None]
    ) -> dict[str, torch.Tensor]:
        """What the file knows of the object and the scanner; ``has_<name>`` False says it does not."""
        out = {f"has_{k}": torch.tensor(_key_of(k) in file.shapes) for k in TRUTH_KEYS}
        for name in (*TRUTH_KEYS, *_OF_THE_OBJECT):
            if (value := file.plane(_key_of(name), plane)) is None:
                continue
            value = value / scale if name in _IMAGE_UNITS else value
            if name == "motion_path":
                at = [None if n is None else file.names.index(n) for n in names]
                out[name] = torch.stack(
                    [torch.zeros_like(value[0]) if i is None else value[i] for i in at]
                )
                continue
            out[name] = value[None] if value.ndim == 2 else value
        return out


def _key_of(truth: str) -> str:
    """The dataset of a batch key: ``error_<name>`` or an object map."""
    name = truth.removeprefix("error_")
    return f"scanner_errors/{name}" if name in SCANNER_ERRORS else f"object/{truth}"


def _held(value: torch.Tensor | None) -> torch.Tensor:
    if value is None:
        raise ValueError("a dataset the header lists is not in the session file")
    return value


def one_set(file: SessionFile, shared: torch.Tensor | None, maps: torch.Tensor) -> torch.Tensor:
    if shared is not None and shared is not maps and not torch.equal(shared, maps):
        raise ValueError(
            f"{file.path}: the contrasts have different coil maps; a session item has one set"
        )
    return maps


def estimated_maps(file: SessionFile, plane: int) -> torch.Tensor:
    """ESPIRiT maps of the first scanned contrast, over the lines its mask samples fully."""
    if file.coil_maps_policy != "estimate":
        raise ValueError(
            f"{file.path}: holds no coil_maps and does not ask for them to be estimated "
            "(attribute coil_maps: 'estimate')"
        )
    where = f"contrasts/{file.scanned[0]}"
    mask = _held(file.plane(f"{where}/mask", plane)).to(torch.float32)
    kspace = _held(file.plane(f"{where}/kspace", plane)) * mask
    width = core_extent(mask.bool())[2]
    asked = file.coil_maps_acs_size
    size = min(int(DEFAULT_CALIBRATION["acs_size"]), width) if asked is None else int(asked)
    kernel = int(DEFAULT_CALIBRATION["kernel_size"])
    if not kernel < size <= width:
        raise ValueError(
            f"{file.path}: the central {width} x {width} samples are measured; coil maps need more "
            f"than {kernel}, and the {size} asked for"
        )
    maps = estimate_csm_espirit(
        kspace[None], len(kspace), kernel_size=kernel, acs_size=size,
        eigen_threshold=float(DEFAULT_CALIBRATION["eigen_threshold"]),
    )  # fmt: skip
    if not isinstance(maps, torch.Tensor):
        raise TypeError(f"ESPIRiT gave {type(maps).__name__}, not maps")
    return unit_coils(maps[0].to(torch.complex64))[0]


def noise_of(
    stated: float | tuple[float, ...] | None, plane: int, kspace: torch.Tensor, mask: torch.Tensor
) -> float | torch.Tensor:
    """The noise of a slice: what the file states, of a scan or of each slice, else what is measured."""
    if stated is None:
        return _measured_noise(kspace, mask)
    return stated[plane] if isinstance(stated, tuple) else stated


def _measured_noise(kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Standard deviation of one component of the noise, from the measured samples farthest from the
    centre along both axes, where little signal lies: the outer eighth of the sampled rows and of the
    sampled columns. ``real_sessions._corner_noise`` reads the scan before undersampling."""
    rows, columns = (mask.amax(d).nonzero().flatten() for d in (1, 0))

    def ends(at: torch.Tensor) -> torch.Tensor:
        edge = max(1, len(at) // 8)
        return torch.cat([at[:edge], at[-edge:]])

    corner = (ends(rows)[:, None], ends(columns)[None])
    held = mask[corner]
    power = (kspace[:, corner[0], corner[1]].abs().square() * held).sum()
    return (power / (held.sum() * len(kspace)).clamp_min(1.0)).sqrt() / math.sqrt(2.0)
