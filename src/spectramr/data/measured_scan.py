"""One measured scan with the Pulseq file it was played from: ``sequence.seq``, ``data.mrd`` and
``meta.json`` in a folder, as open low-field consoles write them.

The k-space position of every sample comes from the played events of the ``.seq`` file. The raw file
is ordered onto them, by its labels or by play order, and is refused when the two disagree.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from spectramr.core.dispatch_snapshot import sha256_file
from spectramr.core.native_extension import extension_submodule
from spectramr.data.readers import read

__all__ = ["FILES", "MeasuredScan", "on_axes", "read_measured_scan"]

FILES = ("sequence.seq", "data.mrd", "meta.json")
GAMMA_HZ_PER_T = 42.577_478_92e6
#: Pulseq label -> the ISMRMRD counter that holds it.
_COUNTERS = {
    "LIN": "kspace_encode_step_1", "PAR": "kspace_encode_step_2", "SLC": "slice", "ECO": "contrast",
    "REP": "repetition", "AVG": "average", "PHS": "phase", "SET": "set", "SEG": "segment",
}  # fmt: skip
_OF_ONE_IMAGE = ("LIN", "PAR")


@dataclass(frozen=True)
class MeasuredScan:
    """``signal`` ``(coil, sample)`` in the play order of ``code``. ``image_of`` names the image each
    readout belongs to (an echo, an inversion time). ``matrix`` and ``fov_mm`` are ``(y, x)`` of the
    sequence's axes; ``read_axis`` is the one the readout runs along. ``notes`` are the statements of
    the files that contradict each other."""

    code: Any
    signal: torch.Tensor
    image_of: np.ndarray
    matrix: tuple[int, int]
    fov_mm: tuple[float, float]
    slab_mm: float
    read_axis: str
    field_t: float
    ordered_by: str
    measured_object: str
    sha256: Mapping[str, str]
    notes: tuple[str, ...] = field(default=())


def _library() -> Any:
    names = ("encode", "played_kspace")
    return extension_submodule("a scan folder needs its encoding", "sequence_encoding", names)


def _order(events: list[Any], attrs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    """The raw file's row of each played readout, the image of each, and how they were matched."""
    names = [n for n in _COUNTERS if any(n in e.labels for e in events)]
    if not names:
        # A phase-encode line read for the n-th time belongs to the n-th image.
        times: dict[tuple[float, ...], int] = {}
        image = np.zeros(len(events), dtype=np.int64)
        for i, event in enumerate(events):
            line = tuple(np.rint(event.k[[0, -1]].ravel() * 100).tolist())
            image[i] = times[line] = times.get(line, -1) + 1
        return np.argsort(np.asarray(attrs["scan_counter"]), kind="stable"), image, "play order"
    played = np.array([[e.labels.get(n, 0) for n in names] for e in events])
    stored = np.stack([np.asarray(attrs[_COUNTERS[n]], dtype=np.int64) for n in names], axis=1)
    rows = {tuple(r): i for i, r in enumerate(stored.tolist())}
    wanted = [tuple(r) for r in played.tolist()]
    if len(rows) != len(stored) or set(rows) != set(wanted):
        raise ValueError(
            f"the labels {names} of the .seq file and the counters of the raw file do not name the "
            f"same readouts once each ({len(set(wanted))} against {len(rows)} names)"
        )
    others = played[:, [i for i, n in enumerate(names) if n not in _OF_ONE_IMAGE]]
    image = np.unique(others, axis=0, return_inverse=True)[1].reshape(-1)
    return np.array([rows[w] for w in wanted]), image, "labels " + ", ".join(names)


def _object_name(folder: Path, meta: Mapping[str, Any]) -> str:
    """What was scanned: ``anatomy`` of the nearest ``SOURCE.json`` above, else the scan's note."""
    for parent in list(folder.resolve().parents)[:3]:
        if (source := parent / "SOURCE.json").is_file():
            return str(json.loads(source.read_text()).get("anatomy", "unknown"))
    return str(meta.get("info", {}).get("note") or "unknown")


def _statements(
    code: Any, events: list[Any], attrs: Mapping[str, Any], order: np.ndarray, field_t: float,
    fov: Any,
) -> tuple[str, ...]:  # fmt: skip
    """Where the files contradict what is played."""
    out = []
    stated = attrs["header"].get("system_field_strength_T")
    if stated is not None and abs(stated / field_t - 1) > 0.02:
        out.append(f"field: the raw header says {stated:g} T, the Larmor frequency {field_t:.5f} T")
    definitions = code.sequence.definitions
    for name, played in (("TE", code.te_ms), ("TR", code.tr_ms)):
        said = [1e3 * float(v) for v in definitions.get(name, "").split()]
        if said and min(abs(v - played) for v in said) > 0.01 * played:
            out.append(f"{name}: the .seq file defines {said} ms, its events play {played:.3f} ms")
    dwell = np.array([1e6 * np.diff(e.sample_times_s[:2]).item() for e in events])
    stored = np.asarray(attrs["sample_time_us"])[order]
    if (worst := float(np.abs(stored - dwell).max())) > 0.01:
        out.append(f"dwell time: raw header and .seq file differ by up to {worst:.2f} us")
    path = np.asarray(attrs["trajectory"])
    if path.size:
        path = path[order].reshape(-1, path.shape[-1])
        for axis in range(min(2, path.shape[1])):
            off = float(np.abs(path[:, axis] - code.k[:, axis]).max() * fov[axis] * 1e-3)
            if off > 0.02:
                out.append(
                    f"trajectory: column {axis} of the raw file is up to {off:.1f} grid steps from "
                    f"k{'xy'[axis]} of the .seq file, which is used"
                )
    return tuple(out)


def read_measured_scan(folder: str | Path) -> MeasuredScan:
    """Read the folder; raises when the raw file does not hold the readouts the sequence plays."""
    folder = Path(folder)
    if missing := [n for n in FILES if not (folder / n).is_file()]:
        raise FileNotFoundError(f"{folder}: a scan folder needs {FILES}; missing {missing}")
    code = _library().encode((folder / "sequence.seq").read_bytes())
    events = code.sequence.timeline()
    record = read(folder / "data.mrd")
    attrs, meta = record.attrs, json.loads((folder / "meta.json").read_text())
    samples = {len(e.k) for e in events}
    n, _, stored = record.array.shape
    if n != len(events) or samples != {stored}:
        raise ValueError(
            f"{folder}: the sequence plays {len(events)} readouts of {sorted(samples)} samples, the "
            f"raw file holds {n} of {stored}"
        )
    larmor = meta.get("acquisition_parameter", {}).get("larmor_frequency")
    if not larmor:
        raise ValueError(f"{folder}/meta.json: no acquisition_parameter.larmor_frequency")
    field_t = float(larmor) / GAMMA_HZ_PER_T
    order, image, how = _order(events, attrs)
    # The header's x is the readout, whichever gradient that is.
    header = cast(dict[str, Any], attrs)["header"]
    size, fov = header["encoded_matrix"], header["encoded_fov_mm"]
    read_axis = int(np.abs(events[0].k[-1] - events[0].k[0]).argmax())
    if read_axis == 2 or size[2] != 1:
        raise ValueError(f"{folder}: only 2-D scans in the x-y plane are replayed, matrix {size}")
    xy = (0, 1) if read_axis == 0 else (1, 0)
    notes = _statements(code, events, attrs, order, field_t, [fov[xy[0]], fov[xy[1]]])
    return MeasuredScan(
        code=code,
        signal=record.array[torch.from_numpy(order)].movedim(1, 0).flatten(1),
        image_of=image,
        matrix=(size[xy[1]], size[xy[0]]),
        fov_mm=(float(fov[xy[1]]), float(fov[xy[0]])),
        slab_mm=float(fov[2]),
        read_axis="xy"[read_axis],
        field_t=field_t,
        ordered_by=how,
        measured_object=_object_name(folder, meta),
        sha256={name: sha256_file(folder / name) for name in FILES},
        notes=notes,
    )


def on_axes(signal: torch.Tensor, scan: MeasuredScan) -> tuple[torch.Tensor, torch.Tensor]:
    """``(kspace, sampled)`` of a ``(coil, sample)`` signal in play order: ``(image, coil, y, x)``
    centred and ``(image, y, x)``. Measured and simulated samples go through this one function."""
    if signal.shape[-1] != len(scan.code.k):
        raise ValueError(f"{signal.shape[-1]} samples, the sequence reads {len(scan.code.k)}")
    pairs = []
    image = scan.image_of[scan.code.readout]
    for i in range(int(image.max()) + 1):
        here = np.flatnonzero(image == i)
        part = replace(scan.code, k=scan.code.k[here])
        at = torch.from_numpy(here).to(signal.device)
        pairs.append(_library().played_kspace(signal[:, at], part, scan.matrix, scan.fov_mm))
    return torch.stack([k for k, _ in pairs]), torch.stack([s for _, s in pairs])
