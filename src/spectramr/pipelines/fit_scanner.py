"""``spectramr fit-scanner``: a measured session of a known object to the scanner that made it.

Reads one slice of a session file with its tissue maps, fits the field, gradient errors, settings and
movement that explain the k-space, and writes what the data told: ``fit.json`` with an error bar for each
value, ``scanner.yaml`` as a preset of ``data.scanner_twin.scanners`` that plays the same scanner, and
``corrected.h5`` with each scan as it would have been without its faults.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import yaml
from spectramr_io.patient_susceptibility import shim_fit

from spectramr.config.schemas.data.scanner_twin import ScannerTwinPresetSchema
from spectramr.data.scan_slice import SliceOfScans, write_corrected
from spectramr.infrastructure.physics.differentiable_scan import NotPlayableError
from spectramr.infrastructure.physics.scan_axes import COLUMNS, exchanged, in_file_axes
from spectramr.infrastructure.physics.scan_correction import corrected_scan
from spectramr.infrastructure.physics.scan_fit import Estimate, ScanFit, fit_scans, probabilities
from spectramr.infrastructure.physics.scan_unknowns import (
    B0_TERMS,
    RADIUS_MM,
    UNKNOWNS,
    ScanState,
    b0_shapes,
)
from spectramr.pipelines.fit_proposals import Proposer, proposed_slices

__all__ = ["DEFAULT_UNKNOWNS", "fit_scanner", "scanner_preset"]

#: Written above the preset: the noise of a scan gives no SNR while the scale of the density is free.
_ADD = "# To use under data.scanner_twin.scanners, add snr0 or snr_preset.\n"
_ADD_COLUMNS = "# The lines of these scans are columns: data.scanner_twin.phase_encode_axis: -1.\n"
DEFAULT_UNKNOWNS = ("b0", "b1", "gradient_delay", "motion")


def _harmonics(held: SliceOfScans) -> tuple[dict[str, float], float]:
    """The field the fit started from as harmonics over the tissue, and the rms of what they leave, Hz."""
    tissue = held.body.pd != 0
    basis = b0_shapes(ScanState(held.body, held.scans[0].reads, held.matrix))[:, tissue].double()
    field = held.body.b0_hz[tissue].double()
    found = shim_fit(basis, field)
    left = (field - found.double() @ basis).square().mean().sqrt()
    values, names = found.tolist(), B0_TERMS
    if held.lines == COLUMNS:
        at, sign, names = exchanged(B0_TERMS)
        values = [values[i] * s for i, s in zip(at, sign, strict=True)]
    return dict(zip(names, values, strict=True)), float(left)


def scanner_preset(fit: ScanFit, field_t: float, start: Mapping[str, float]) -> dict[str, Any]:
    """What a preset of the simulator can hold of the scanner, checked by its schema: ``start``, the
    harmonics (Hz) of the field the fit started from, with the told changes, and the told gradient errors."""
    preset: dict[str, Any] = {"field_t": field_t, "b0_hz_max": 0.0}

    def told(name: str) -> dict[str, float]:
        if name not in fit.estimates:
            return {}
        (one,) = fit.estimates[name]
        rows = zip(one.names, one.value[0].tolist(), one.told[0].tolist(), strict=True)
        return {term: round(value, 4) for term, value, known in rows if known}

    harmonics = dict(start)
    for term, value in told("b0").items():
        harmonics[term] += value
    if harmonics := {term: round(hz, 4) for term, hz in harmonics.items() if abs(hz) > 1e-3}:
        preset |= {"b0_harmonics": harmonics, "b0_radius_mm": RADIUS_MM}
    errors: dict[str, Any] = {}
    if delay := told("gradient_delay"):
        errors["gradient_delay_us"] = [delay.get(axis, 0.0) for axis in ("x", "y", "z")]
    if scale := told("gradient_scale"):
        errors["gradient_scale_error"] = [scale.get(axis, 0.0) for axis in ("x", "y", "z")]
    if errors:
        preset["errors"] = errors
    # A preset also needs its noise, which the reader of the file adds (_ADD).
    ScannerTwinPresetSchema.model_validate(preset | {"snr0": {"brain": 1.0}})
    return preset


def _rows(one: Estimate) -> list[dict[str, Any]]:
    parts = (one.value.tolist(), one.error.tolist(), one.told.tolist())
    return [
        {"index": i, "name": name, "value": v, "error": e, "unit": u, "told": t}
        for i, row in enumerate(zip(*parts, strict=True))
        for name, u, v, e, t in zip(one.names, one.units, *row, strict=True)
    ]


def _report(fit: ScanFit, held: SliceOfScans, left: float) -> dict[str, Any]:
    estimates: dict[str, Any] = {}
    for name, found in fit.estimates.items():
        of = ["session"] if UNKNOWNS[name].shared else held.names
        estimates[name] = {s: _rows(one) for s, one in zip(of, found, strict=True) if one}
    b0, b1 = held.body.b0_hz[held.body.pd != 0], held.body.b1[held.body.pd != 0]
    return {
        "subject_id": held.subject,
        "origin": held.origin,
        "slice": held.index,
        "phase_encode_axis": held.lines,
        "scans": held.record,
        "misfit": {"before": fit.misfit[0], "after": fit.misfit[1], "noise_alone": 1.0},
        "started_from": {
            "b0_hz_rms": float(b0.square().mean().sqrt()),
            "b0_hz_rms_not_in_preset": left,
            "b1_rms_from_1": float((b1 - 1.0).square().mean().sqrt()),
        },
        "estimates": estimates,
    }


def fit_scanner(
    path: Path,
    output: Path,
    *,
    device: torch.device,
    index: int = 0,
    unknowns: Sequence[str] = DEFAULT_UNKNOWNS,
    sequences: Mapping[str, Path] | None = None,
    contrasts: Sequence[str] | None = None,
    proposer: Proposer | None = None,
    shots: int = 4,
    dwell_us: float | None = None,
) -> dict[str, Any]:
    """Fit slice ``index`` of the session file ``path`` and write the three files into ``output``.

    ``contrasts`` are the scans to explain, all by default: spin, gradient and fast spin echoes without a
    diffusion weighting. ``sequences`` names the ``.seq`` file a contrast was made with; without it the
    sequence is rebuilt from the stated settings with a readout of ``dwell_us`` (20) a sample, lines in the library's order. ``shots``:
    the groups of lines between which the patient is taken to lie still. With ``proposer`` the object is
    what a scan world model reads off the images; its proposals are fitted one by one and ranked, and the
    three files are those of the most probable one.
    """
    output = Path(output)
    if taken := [n for n in ("fit.json", "scanner.yaml", "corrected.h5") if (output / n).exists()]:
        raise FileExistsError(f"{output} already holds {taken}")
    notes, tried = [], []
    for held, note in proposed_slices(
        Path(path),
        index,
        sequences or {},
        proposer,
        device,
        shots=shots,
        dwell_us=dwell_us,
        contrasts=contrasts,
    ):
        notes.append(note)
        if held is None:
            continue
        try:
            fit = fit_scans(held.scans, held.body, unknowns, matrix=held.matrix)
        except NotPlayableError as exc:
            if proposer is None:
                raise
            note["left_out"] = str(exc)
        else:
            tried.append((held, fit, note))
    if not tried:
        raise ValueError(f"no proposal can be played: {[n['left_out'] for n in notes]}")
    for (_, fit, note), share in zip(tried, probabilities([t[1] for t in tried]), strict=True):
        note |= {"probability": share, "misfit": fit.misfit[1]}
    held, fit, _ = max(tried, key=lambda t: t[2]["probability"])
    if held.lines == COLUMNS:
        fit = replace(fit, estimates={
            name: tuple(one and in_file_axes(one) for one in found) for name, found in fit.estimates.items()
        })  # fmt: skip
    start, left = _harmonics(held)
    report = _report(fit, held, left) | {"proposals": notes}
    preset = scanner_preset(fit, held.body.field_t, start)
    fixed = [corrected_scan(s, f) for s, f in zip(held.scans, fit.states, strict=True)]
    for row, one in zip(report["scans"], fixed, strict=True):
        row["misfit_after_correction"] = one.misfit
    output.mkdir(parents=True, exist_ok=True)
    write_corrected(output / "corrected.h5", held, [(one.density, one.kspace) for one in fixed])
    (output / "fit.json").write_text(json.dumps(report, indent=1) + "\n")
    add = _ADD + (_ADD_COLUMNS if held.lines == COLUMNS else "")
    (output / "scanner.yaml").write_text(add + yaml.safe_dump({"fitted": preset}, sort_keys=False))
    return report
