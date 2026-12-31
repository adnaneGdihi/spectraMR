"""One slice of a session file as the differentiable scan reads it: the object, the fields and coils, and
the measured lines beside the sequence that made them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.pulseq import read_pulseq

from spectramr.data.plane._native import native
from spectramr.data.plane.datasets.session_files import estimated_maps, noise_of, one_set
from spectramr.data.session_file import SessionFile
from spectramr.infrastructure.physics.differentiable_scan import Readouts, Slice
from spectramr.infrastructure.physics.fft_ops import sense_adjoint
from spectramr.infrastructure.physics.scan_axes import COLUMNS, as_rows, lines_along
from spectramr.infrastructure.physics.scan_fit import MeasuredScan
from spectramr.infrastructure.physics.scan_lines import match_lines, shot_groups
from spectramr.infrastructure.physics.scan_sequences import playable

__all__ = ["SliceOfScans", "read_scan_slice", "write_corrected"]

#: Readout time a sample of a rebuilt sequence, us.
_DWELL_US = 20.0


@dataclass(frozen=True)
class SliceOfScans:
    """``places`` holds the k-space row of each measured line and the column of each of its samples;
    ``record`` what each scan was taken to be. With ``lines`` -1 (columns of the file) x and y are
    exchanged in everything held here."""

    subject: str
    origin: str
    index: int
    names: list[str]
    matrix: tuple[int, int]
    body: Slice
    scans: list[MeasuredScan]
    places: list[tuple[torch.Tensor, torch.Tensor]]
    record: list[dict[str, Any]]
    lines: int


def _sequence(
    stated: Mapping[str, Any], given: Path | None, matrix: tuple[int, int], dwell_us: float
) -> tuple[Any, dict[str, Any]]:
    """The parsed sequence of a scan and where it is from."""
    if given is not None:
        return read_pulseq(Path(given).read_bytes(), ideal_spoiling=True), {"sequence": given.name}
    y, x, z = stated["voxel_mm"]
    fov = (y * matrix[0], x * matrix[1])
    out = playable(stated, matrix=matrix, fov_mm=fov, slice_mm=z, dwell_us=dwell_us)
    note = {"sequence": f"rebuilt from the settings: {out.family}", "played": dict(out.played)}
    return out.sequence, note | {"assumed_dwell_us": dwell_us}


def _measured(
    file: SessionFile, name: str, stated: Mapping[str, Any], index: int, given: Path | None, shots: int, dwell_us: float,
    device: torch.device, lines_are: int,
) -> tuple[MeasuredScan, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:  # fmt: skip
    if absent := [k for k in ("voxel_mm", "field_t") if k not in stated]:
        raise ValueError(f"{file.path} contrast {name}: {absent} are not stated")
    kspace = file.plane(f"contrasts/{name}/kspace", index)
    mask = file.plane(f"contrasts/{name}/mask", index)
    assert kspace is not None and mask is not None  # SessionFile holds them for a scanned contrast
    kspace, mask = as_rows(kspace, lines_are), as_rows(mask, lines_are)
    if lines_are == COLUMNS:
        y, x, z = stated["voxel_mm"]
        turned: dict[str, Any] = {**stated, "voxel_mm": (x, y, z)}
        stated = turned
    matrix = (kspace.shape[1], kspace.shape[2])
    seq, note = _sequence(stated, given, matrix, dwell_us)
    y, x, _ = stated["voxel_mm"]
    reads = Readouts.of(seq, stated["field_t"], (x * y) ** 0.5)
    try:
        lines, rows, columns = match_lines(mask, reads, (y, x))
    except ValueError as exc:
        raise ValueError(f"{file.path} contrast {name}: {exc}") from exc
    reads = reads.part(lines)
    noise = stated.get("noise_sd")
    note["noise_from"] = "outer k-space" if noise is None else "session file"
    size = float(noise_of(noise, index, kspace, mask))
    if not size > 0:
        raise ValueError(f"{file.path} contrast {name}: no noise is stated or found in the k-space")
    groups = tuple(g.to(device) for g in shot_groups(reads, shots))
    scan = MeasuredScan(
        kspace[:, rows][:, :, columns].to(device), reads.to(device), size, groups
    )  # fmt: skip
    note |= {"lines": len(rows), "groups": len(groups), "noise_sd": size}
    return scan, (rows, columns), {"name": name, **note}


def _lines(file: SessionFile, names: Sequence[str], index: int) -> int:
    """The axis the lines of all ``names`` step along."""
    found = {}
    for name in names:
        mask = file.plane(f"contrasts/{name}/mask", index)
        assert mask is not None  # as in _measured
        try:
            found[name] = lines_along(mask, file.stated[name].get("phase_encode_axis"))
        except ValueError as exc:
            raise ValueError(f"{file.path} contrast {name}: {exc}") from exc
    if len(set(found.values())) > 1:
        raise ValueError(
            f"{file.path}: the lines of the scans step along different axes, {found}; fit them apart "
            "(--contrasts)"
        )
    return next(iter(found.values()))


def read_scan_slice(
    path: Path,
    index: int,
    sequences: Mapping[str, Path],
    *,
    shots: int,
    dwell_us: float | None,
    device: torch.device,
    maps: Mapping[str, torch.Tensor] | None = None,
    settings: Mapping[str, Mapping[str, float]] | None = None,
    contrasts: Sequence[str] | None = None,
    estimated: torch.Tensor | None = None,
) -> SliceOfScans:
    """Slice ``index`` of the session file ``path``. It must hold the maps ``t1_ms``, ``t2_ms`` and ``pd``
    and coil maps, or ask for these to be estimated; ``scanner_errors/b0_hz`` and ``b1`` are taken as the fields to start from.

    A map ``ppm`` is the chemical shift, without which fat is taken for a field error.

    ``contrasts`` are the scans to read, all by default. ``maps`` is an object to use instead, fields
    included; ``settings`` replaces what the file states of every scan. ``estimated``: coil
    maps an earlier read of the slice estimated, as the file has them."""
    file = SessionFile(path)
    if not 0 <= index < file.slices:
        raise ValueError(f"{path} has {file.slices} slices; there is no slice {index}")
    names = list(contrasts or file.scanned)
    if unknown := sorted((set(sequences) | set(names)) - set(file.scanned)):
        raise ValueError(f"{path}: no scans {unknown}; it has {file.scanned}")
    if dwell_us is not None and set(names) <= set(sequences):
        raise ValueError("a dwell time is of rebuilt sequences, and every scan has its own")
    dwell_us = _DWELL_US if dwell_us is None else dwell_us
    lines = _lines(file, names, index)
    if settings is not None and (left := sorted(set(names) - set(settings))):
        raise ValueError(f"no settings are given for {left}")

    def held(key: str, needed: bool = False) -> torch.Tensor | None:
        value = file.plane(key, index) if maps is None else maps.get(key.rsplit("/", 1)[-1])
        if value is None and needed:
            raise ValueError(f"{path} holds no {key}: the scanner is fitted to a known object")
        return None if value is None else as_rows(value, lines).float().to(device)

    pd = held("object/pd", needed=True)
    assert pd is not None
    coils: torch.Tensor | None = None
    for key in dict.fromkeys(file.maps_key(n) for n in names):
        held_maps = None if key is None else file.coil_maps(key, index)
        if held_maps is None:
            held_maps = coils if coils is not None else estimated
            held_maps = estimated_maps(file, index) if held_maps is None else held_maps
        coils = one_set(file, coils, held_maps)
    assert coils is not None
    made = [
        _measured(
            file,
            n,
            {**file.stated[n], **(settings[n] if settings else {})},
            index,
            sequences.get(n),
            shots,
            dwell_us,
            device,
            lines,
        )
        for n in names
    ]
    first = file.stated[names[0]]
    if other := [
        n for n in names if any(file.stated[n][k] != first[k] for k in ("voxel_mm", "field_t"))
    ]:
        raise ValueError(f"{path}: {other} have another voxel or field than {names[0]}")
    matrix = (pd.shape[0], pd.shape[1])
    voxel = first["voxel_mm"][:2]
    y, x = reversed(voxel) if lines == COLUMNS else voxel
    ppm = held("object/ppm")
    fields = {name: held(f"scanner_errors/{name}") for name in ("b0_hz", "b1")}
    b0 = torch.zeros_like(pd) if fields["b0_hz"] is None else fields["b0_hz"]
    shift = None if ppm is None else ppm * GAMMA_MHZ_T * first["field_t"]
    body = Slice(
        t1_ms=held("object/t1_ms", needed=True), t2_ms=held("object/t2_ms", needed=True), pd=pd,
        b0_hz=b0, shift_hz=shift,
        b1=torch.ones_like(pd) if fields["b1"] is None else fields["b1"],
        coils=as_rows(coils, lines).to(device), field_t=first["field_t"], adc=held("object/adc"),
        fov_mm=(y * matrix[0], x * matrix[1]),
    )  # fmt: skip
    return SliceOfScans(
        file.subject, file.origin, index, names, matrix, body,
        [m[0] for m in made], [m[1] for m in made], [m[2] for m in made],
        lines,
    )  # fmt: skip


def write_corrected(
    path: Path, held: SliceOfScans, made: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """``<contrast>/density`` and ``<contrast>/image``, the coil-combined magnitude of the scan without its
    faults, lines that were not measured left at zero."""
    arrays: dict[str, np.ndarray] = {}
    for name, (rows, columns), (density, kspace) in zip(held.names, held.places, made, strict=True):
        full = kspace.new_zeros(len(kspace), *held.matrix)
        rows, columns = rows.to(full.device), columns.to(full.device)
        full[:, rows[:, None], columns] = kspace
        image = sense_adjoint(full[None], held.body.coils[None], normalize=True)[0].abs()
        for what, value in (("density", density.abs()), ("image", image.squeeze())):
            arrays[f"{name}/{what}"] = np.ascontiguousarray(as_rows(value, held.lines).cpu().numpy())
    native.write_h5(path, arrays, attrs={"subject_id": held.subject, "slice": held.index})
