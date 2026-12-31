"""The labels that place each line of a raw file in k-space, one adapter per reader.

A file that does not say enough is refused with the reason: nothing is guessed. The adapters read
2-D and 3-D Cartesian scans whose readouts all run forward and are whole.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: EvalInfoMask bit of a Siemens line whose readout ran backwards.
_REFLECT = np.uint64(1 << 24)


@dataclass(frozen=True)
class LineLabels:
    """One entry per line: where it goes; and the matrix of the scan."""

    step1: np.ndarray
    step2: np.ndarray
    center1: int
    center2: int
    size1: int  # the declared phase matrix, 0 when the file states none
    size2: int
    slice: np.ndarray
    average: np.ndarray
    volume: dict[str, np.ndarray]  # labels that separate one volume from the next
    recon_readout: int
    notes: dict[str, Any] = field(default_factory=dict)


def _refuse(path: Path, reason: str) -> ValueError:
    return ValueError(f"{path}: {reason}. Convert the scan to a Cartesian ISMRMRD or HDF5 file.")


def _no_reversed(path: Path, reverse: Any) -> None:
    if reverse is not None and np.any(reverse):
        raise _refuse(
            path, "it has readouts that run backwards (EPI), which need a ghost correction"
        )


def _get(attrs: Mapping[str, Any], name: str, like: np.ndarray) -> np.ndarray:
    value = attrs.get(name)
    return np.zeros(len(like), np.int64) if value is None else np.asarray(value).astype(np.int64)


def _volume(attrs: Mapping[str, Any], names: tuple[str, ...], like: np.ndarray) -> dict[str, Any]:
    return {n: _get(attrs, n, like) for n in names}


def _in_acquisition_order(path: Path, line_order: str) -> None:
    if line_order != "acquisition":
        raise ValueError(
            f"{path}: the file does not say which phase encoding each line holds. If the scan "
            "acquired them in linear order, set data.scan_import.line_order (or --line-order) to "
            "'acquisition'."
        )


def _bruker(path: Path, attrs: Mapping[str, Any], line_order: str) -> LineLabels:
    order, step1 = attrs["line_order"], attrs["kspace_encode_step_1"]
    if order is None or step1 is None:
        raise _refuse(path, "its scans are not a product of the loops acqp and method declare")
    if attrs["slice"] is None and attrs["objects"] > 1:
        raise _refuse(path, "its objects mix slices and echoes")
    step1 = np.asarray(step1).astype(np.int64)
    step2 = _get(attrs, "kspace_encode_step_2", step1)
    center = attrs["kspace_center_step"]
    if order == "acquisition":
        if attrs.get("echo_train_length") not in (None, 1) or step2.any():
            raise _refuse(
                path, "it is no linear 2-D acquisition and declares no phase-encoding steps"
            )
        _in_acquisition_order(path, line_order)
    if order == "acquisition" or center is None:
        center = ((int(step1.max()) + 1) // 2, (int(step2.max()) + 1) // 2)
    samples = int(attrs["samples"])
    return LineLabels(
        step1, step2, int(center[0]), int(center[1]), 0, 0,
        _get(attrs, "slice", step1), np.zeros_like(step1),
        _volume(attrs, ("contrast", "repetition"), step1),
        min(samples, int(attrs["base_resolution"] or samples)),
        {"group_delay_samples": attrs["group_delay_samples"]},
    )  # fmt: skip


def _philips(path: Path, attrs: Mapping[str, Any], line_order: str) -> LineLabels:
    _no_reversed(path, attrs["is_reverse"])
    step1 = np.asarray(attrs["kspace_encode_step_1"]).astype(np.int64)
    step2 = _get(attrs, "kspace_encode_step_2", step1)
    samples, kx = int(attrs["samples"]), attrs["kx_range"]
    if kx is not None and (kx[0] != -(samples // 2) or kx[1] - kx[0] + 1 != samples):
        raise _refuse(path, f"its readouts cover kx {tuple(kx)}, which is not a whole readout")
    if attrs["ky_range"] is None:
        raise _refuse(path, "its .list declares no ky_range")
    center = attrs["kspace_center_step"]
    factors = {float(v) for name, _, v in attrs["general_info"] if name == "kx_oversample_factor"}
    if len(factors) != 1:
        raise _refuse(path, f"its .list declares the readout oversampling {sorted(factors)}")
    names = ("mix", "contrast", "repetition", "phase", "extr1", "extr2")
    return LineLabels(
        step1, step2, int(center[0]), int(center[1]), 0, 0,
        _get(attrs, "slice", step1), _get(attrs, "average", step1),
        _volume(attrs, names, step1), round(samples / factors.pop()),
    )  # fmt: skip


def _ge(path: Path, attrs: Mapping[str, Any], line_order: str) -> LineLabels:
    _in_acquisition_order(path, line_order)
    step1 = np.asarray(attrs["kspace_encode_step_1"]).astype(np.int64)
    zero, frames = np.zeros_like(step1), int(attrs["frames"])
    return LineLabels(
        step1, zero, frames // 2, 0, frames, 1, _get(attrs, "slice", step1), zero,
        _volume(attrs, ("contrast",), step1), int(attrs["samples"]),
    )  # fmt: skip


def _declared_size(path: Path, protocol: str, key: str, steps: np.ndarray) -> int:
    """The protocol's matrix, once the measured steps are seen to span it from its first line."""
    found = re.search(rf"^\s*sKSpace\.{key}\s*=\s*(\d+)", protocol, re.MULTILINE)
    present = np.unique(steps)
    if found is None:
        if len(present) == 1:
            return 1
        raise _refuse(path, f"its protocol declares no sKSpace.{key}")
    size = int(found[1])
    gap = int(np.diff(present).max()) if len(present) > 1 else 1
    if not size - gap <= present[-1] < size:
        raise _refuse(
            path,
            f"its lines reach step {present[-1]} of the {size} that sKSpace.{key} declares, and "
            "the centre line is not read, so a partial Fourier or oversampled scan cannot be placed",
        )
    return size


def _twix(path: Path, attrs: Mapping[str, Any], line_order: str) -> LineLabels:
    kept = np.asarray(attrs["imaging_line_index"])
    _no_reversed(path, np.asarray(attrs["line_flags"])[kept].astype(np.uint64) & _REFLECT)
    text = attrs["protocol_text"]
    protocol = text.decode("latin-1") if isinstance(text, bytes) else text
    columns = np.asarray(attrs["line_counters"])[kept].astype(np.int64)
    named = {n: columns[:, i] for i, n in enumerate(attrs["line_counter_names"])}
    size1 = _declared_size(path, protocol, "lPhaseEncodingLines", named["Lin"])
    size2 = _declared_size(path, protocol, "lPartitions", named["Par"])
    volume = {
        "contrast": named["Eco"],
        "repetition": named["Rep"],
        "phase": named["Phs"],
        "set": named["Set"],
    }
    samples = int(attrs["samples"])
    return LineLabels(
        named["Lin"], named["Par"], size1 // 2, size2 // 2, size1, size2, named["Sli"], named["Ave"],
        volume, min(samples, int(attrs["base_resolution"] or samples)),
    )  # fmt: skip


def _ismrmrd(path: Path, attrs: Mapping[str, Any], line_order: str) -> LineLabels:
    header = attrs["header"]
    if header["trajectory"] != "cartesian":
        raise _refuse(path, f"its trajectory is {header['trajectory']!r}")
    if np.any(attrs["encoding_space_ref"]):
        raise _refuse(path, "it has lines of a second encoding space")
    _no_reversed(path, attrs["is_reverse"])
    step1 = np.asarray(attrs["kspace_encode_step_1"]).astype(np.int64)
    nx, ny, nz = (int(n) for n in header["encoded_matrix"])
    kept = np.asarray(attrs["number_of_samples"]).astype(np.int64)
    samples = kept - np.asarray(attrs["discard_pre"]) - np.asarray(attrs["discard_post"])
    if np.any(samples != nx) or np.any(np.asarray(attrs["k0_sample"]) != nx // 2):
        raise _refuse(path, f"its readouts do not fill the {nx} encoded samples symmetrically")
    limits = header["encoding_limits"]
    center = [
        limits.get(f"kspace_encoding_step_{k}", (0, 0, n // 2))[2] for k, n in ((1, ny), (2, nz))
    ]
    return LineLabels(
        step1, _get(attrs, "kspace_encode_step_2", step1), int(center[0]), int(center[1]), ny, nz,
        _get(attrs, "slice", step1), _get(attrs, "average", step1),
        _volume(attrs, ("contrast", "repetition", "phase", "set"), step1),
        int(header["recon_matrix"][0]),
    )  # fmt: skip


#: Reader name -> its adapter.
LINE_LABELS: dict[str, Callable[[Path, Mapping[str, Any], str], LineLabels]] = {
    "bruker": _bruker,
    "philips": _philips,
    "ge": _ge,
    "twix": _twix,
    "ismrmrd": _ismrmrd,
}


__all__ = ["LINE_LABELS", "LineLabels"]
