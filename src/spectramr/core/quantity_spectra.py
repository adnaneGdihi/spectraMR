"""``data.scanner_twin.quantity.scan`` ``kind: spectra`` in the terms of ``spectramr_io``: the readout, the
spectra of a voxel or of a slice, and the amounts behind them. SIMULATED."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from spectramr.core.quantity_scan import Shot, drawn, library, pixels, site
from spectramr.core.seeding import generator_from_seed

__all__ = ["ClosedReadout", "Measured", "closed_readout", "take_spectra"]


@dataclass(frozen=True)
class ClosedReadout:
    """What stands for the sequence of a spectrum, which the library computes and does not play: the
    facts a run records of a sequence."""

    te_s: float
    tr_s: float
    duration_s: float
    md5: str
    b: float = 0.0

    def timeline(self) -> tuple[ClosedReadout, ...]:
        return (self,)


class Measured(NamedTuple):
    #: ``[N, K, ny, nx]`` complex: the spectra of each scan, combined over the coils, K points of ``ppm``.
    spectra: Any
    ppm: Any
    #: ``[M, ny, nx]``, mM of the named metabolites.
    truth: Any
    #: The library's fit of them, where there is one of this readout; else 0.
    estimate: Any
    noise_std: float
    facts: dict[str, Any]
    #: ``[h, w]``, the share of each cell in the voxel; None: an image.
    box: Any = None


def closed_readout(protocol: Any, scan: Any, matrix: tuple[int, int]) -> tuple[str, ClosedReadout]:
    """``(text, facts)`` of the readout, the text for the run's folder."""
    own = {k: getattr(protocol, k) for k in ("tr_ms", "te_ms", "flip_deg", "dwell_us")}
    text = "# No Pulseq file: spectramr_io computes these spectra in closed form.\n"
    text += json.dumps(own | {"scan": scan.model_dump(mode="json")}, indent=1, sort_keys=True)
    plays = scan.images * (matrix[0] * matrix[1] if scan.voxel is None else 1)
    tr_s = 1e-3 * protocol.tr_ms
    digest = hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()
    return text, ClosedReadout(1e-3 * protocol.te_ms, tr_s, tr_s * plays, digest)


def _echoes(row: Any, p: Any) -> dict[str, Any]:
    return {
        "te1_ms": row.te1_ms, "te2_ms": p.te_ms - row.te1_ms, "water_residual": row.water_residual,
        "macromolecules": row.macromolecules,
    }  # fmt: skip


def _press(row: Any, p: Any, common: dict[str, Any], gen: Any) -> Any:
    return library("spectroscopy", "Press").Press(**common, **_echoes(row, p))


def _mega(row: Any, p: Any, common: dict[str, Any], gen: Any) -> Any:
    lib = library("edited_spectra", "MegaPress")
    pulses = {k: getattr(row, k) for k in ("edit_ppm", "other_ppm", "edit_width_hz")}
    return lib.MegaPress(**common, **_echoes(row, p), **pulses)


def _phosphorus(row: Any, p: Any, common: dict[str, Any], gen: Any) -> Any:
    lib = library("phosphorus", "PulseAcquire")
    return lib.PulseAcquire(**common, flip_deg=p.flip_deg, delay_ms=p.te_ms)


def _deuterium(row: Any, p: Any, common: dict[str, Any], gen: Any) -> Any:
    lib = library("deuterium", "DeuteriumPulse")
    own = drawn({"minutes": row.minutes}, gen)
    return lib.DeuteriumPulse(**common, flip_deg=p.flip_deg, delay_ms=p.te_ms, **own)


class _Kind(NamedTuple):
    make: Any
    #: The library's module of its lines, and the table of their names.
    module: str
    names: str


_READOUTS = {
    "press": _Kind(_press, "spin_systems", "SPINS"),
    "mega_press": _Kind(_mega, "spin_systems", "SPINS"),
    "phosphorus": _Kind(_phosphorus, "phosphorus", "LINES"),
    "deuterium": _Kind(_deuterium, "deuterium", "LINES"),
}


def _refuse_unknown(scan: Any, kind: _Kind) -> None:
    known = set(getattr(library(kind.module, kind.names), kind.names))
    if getattr(scan.readout, "macromolecules", False):
        known |= set(library("macromolecules", "LINES").LINES)
    if unknown := sorted(set(scan.metabolites) - known):
        raise ValueError(f"no metabolites {unknown}; known: {sorted(known)}")


def _stacked(truth: dict[str, Any], names: tuple[str, ...], like: Any) -> Any:
    """``[M, ny, nx]``; a metabolite that no tissue of the patient holds is 0."""
    zero = like.new_zeros(())
    rows = [torch.as_tensor(truth.get(name, zero)).to(like).expand(like.shape) for name in names]
    return torch.stack(rows)


def _shown(spectra: Any, signal: Any, scan: Any) -> tuple[Any, Any]:
    """``(ppm, spectrum)`` of ``signal`` ``[..., S]``, the points of ``scan.ppm`` first."""
    ppm, values = spectra.spectrum(signal)
    if scan.ppm is not None:
        ends = torch.searchsorted(ppm, torch.tensor(scan.ppm, dtype=ppm.dtype)).tolist()
        if ends[1] - ends[0] < 2:
            raise ValueError(f"ppm {scan.ppm} holds fewer than two points of the spectrum")
        ppm, values = ppm[ends[0] : ends[1]], values[..., ends[0] : ends[1]]
    return ppm, values.movedim(-1, 0)


def take_spectra(shot: Shot) -> Measured:
    """The spectra of ``shot.scan``; its ``sequence`` is not read."""
    scan, p, gen = shot.scan, shot.protocol, generator_from_seed(shot.seed)
    kind = _READOUTS[scan.readout.kind]
    _refuse_unknown(scan, kind)
    common = {
        "tr_ms": p.tr_ms, "samples": scan.samples, "bandwidth_hz": 1e6 / p.dwell_us,
        **drawn({"linewidth_hz": scan.linewidth_hz}, gen),
    }  # fmt: skip
    readout = kind.make(scan.readout, p, common, gen)
    given = {tissue: drawn(rows, gen) for tissue, rows in scan.concentrations.items()}
    facts: dict[str, Any] = {"mM": given, "linewidth_hz": common["linewidth_hz"]}
    if hasattr(readout, "minutes"):
        facts["minutes"] = readout.minutes
    taken = _image if scan.voxel is None else _voxel
    return taken(shot, readout, given, gen, facts)


def _image(shot: Shot, readout: Any, given: Any, gen: Any, facts: dict[str, Any]) -> Measured:
    out = library("spectroscopy", "spectroscopic_image").spectroscopic_image(
        shot.maps, shot.scanner, readout, matrix=shot.matrix, noise_seed=shot.noise_seed,
        concentrations=given,
    )  # fmt: skip
    coils = library("image_grid", "image_coils").image_coils(shot.scanner, shot.maps, shot.matrix)
    ppm, values = _shown(out, (coils.conj()[..., None] * out.image()).sum(0), shot.scan)
    truth = _stacked(out.truth, shot.scan.metabolites, pixels(shot.maps, shot.maps.pd))
    return Measured(values[None], ppm, truth, torch.zeros_like(truth), out.noise_std, facts)


def _voxel(shot: Shot, readout: Any, given: Any, gen: Any, facts: dict[str, Any]) -> Measured:
    scan, maps, (dy, dx) = shot.scan, shot.maps, shot.scan.voxel.size_mm
    x, y, _ = site(maps, gen, scan.voxel.tissues)
    # The box stays in the field of view, wherever its centre was drawn.
    room = [0.5 * (fov - d) for fov, d in zip(maps.fov_mm, (dy, dx), strict=True)]
    y, x = (min(max(v, -r), r) for v, r in zip((y, x), room, strict=True))
    edited = None
    if scan.readout.kind == "mega_press":
        lib = library("edited_spectra", "edited_voxel", "fit_edited")
        edited = lib.edited_voxel(
            maps, shot.scanner, readout, centre_mm=(y, x), size_mm=(dy, dx),
            noise_seed=shot.noise_seed, concentrations=given,
        )  # fmt: skip
        scans = [edited.on, edited.off]
    else:
        lib = library("spectroscopy", "single_voxel")
        one = lib.single_voxel(
            maps, shot.scanner, readout, centre_mm=(y, x), size_mm=(dy, dx),
            noise_seed=shot.noise_seed, concentrations=given,
        )  # fmt: skip
        scans = [one]
    where = library("slice_layout", "cell_positions").cell_positions(maps)
    box = ((where[0] - x).abs() <= dx / 2) & ((where[1] - y).abs() <= dy / 2)
    coils = library("scanner_twin", "object_coils").object_coils(shot.scanner, maps, shot.matrix)
    weights = (coils * box).sum((1, 2)) / box.sum()
    weights = weights.conj() / weights.abs().square().sum()
    shown = [_shown(s, (weights[:, None] * s.signal).sum(0), scan) for s in scans]
    values = torch.stack([v for _, v in shown])[..., None, None]
    truth = _stacked(scans[0].truth, scan.metabolites, values.real[0, 0])
    estimate = _fitted(shot, readout, edited or scans[0], weights)
    facts |= {"centre_mm": [y, x], "size_mm": [dy, dx]}
    return Measured(
        values, shown[0][0], truth, _stacked(estimate, scan.metabolites, truth[0]),
        scans[0].noise_std, facts, box,
    )  # fmt: skip


def _fitted(shot: Shot, readout: Any, scan: Any, weights: Any) -> dict[str, float]:
    """The library's fit of a voxel with the relaxation of its default tissue; empty where the readout has
    none."""
    if shot.scan.readout.kind == "mega_press":
        lib = library("edited_spectra", "fit_edited")
        return lib.fit_edited(scan, readout, coil_weights=weights)
    if shot.scan.readout.kind == "deuterium":
        lib = library("deuterium", "fit_deuterium")
        return lib.fit_deuterium(scan, readout, coil_weights=weights)
    return {}
