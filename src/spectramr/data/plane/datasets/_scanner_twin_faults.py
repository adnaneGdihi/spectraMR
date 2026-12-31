"""``data.scanner_twin.scan_record``: the faults of each scan of an item, read off the condition that the
simulator played and not off the ranges it was drawn from. All data is SIMULATED."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.scan_faults import FAULTS, MOTION_STEPS, encode_strength, fault_vectors
from spectramr.data.plane.datasets._scanner_twin_carried import total_b0
from spectramr.data.plane.datasets._scanner_twin_heart import moves
from spectramr.data.plane.datasets._scanner_twin_targets import pooled
from spectramr.data.plane.datasets._scanner_twin_truth import nonlinear_shift

__all__ = ["PER_SCAN", "record_facts", "scan_record"]

#: Keys of the record with one row per scan.
PER_SCAN = ("fault_strength", "fault_known", "motion_path")
#: Distance (mm) from the isocentre at which a rotation is counted as a displacement.
_ARM_MM = 50.0


@dataclass(frozen=True)
class _Scene:
    """What the scans of one item share."""

    config: Any
    anatomy: str
    condition: Any
    maps: Any

    @cached_property
    def inside(self) -> torch.Tensor:
        """The object on its own grid, 0 or 1."""
        return (self.maps.pd > 0).float()

    @cached_property
    def on_image(self) -> torch.Tensor:
        """Where the image grid holds some of the object, 0 or 1."""
        return (pooled(self.maps, self.inside)[0] > 0).float()

    def rms(self, value: Any) -> torch.Tensor:
        """Of a number or a map of the object grid, over the object."""
        value = torch.as_tensor(value, device=self.inside.device, dtype=torch.float32)
        return _mean(value.square(), self.inside).sqrt()


@dataclass(frozen=True)
class _Scan:
    """One scan of a scene. ``index``: its place in the session."""

    scene: _Scene
    protocol: str
    scan: Any
    index: int

    @cached_property
    def poses(self) -> np.ndarray | None:
        """``(T, 6)`` of every excitation of every repetition: displacement along x, y, z (mm) and
        rotation about them (degrees); None: the patient lay still."""
        errors = [a.errors for a in self.scan.applied if a.errors is not None]
        found = [e.motion for e in errors if e.motion is not None]
        if not found:
            return None
        return np.concatenate([np.hstack([m.translation_mm, m.rotation_deg]) for m in found])


def _mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def _motion(s: _Scan) -> float:
    if s.poses is None:
        return 0.0
    move, turn = s.poses[:, :3], s.poses[:, 3:]
    return math.sqrt(
        float((move**2).sum(1).mean() + ((_ARM_MM * np.radians(turn)) ** 2).sum(1).mean())
    )


def _largest(s: _Scan, name: str) -> float:
    errors = s.scan.applied[0].errors
    return 0.0 if errors is None else max(abs(v) for v in getattr(errors, name))


def _eddy(s: _Scan) -> float:
    errors = s.scan.applied[0].errors
    return 0.0 if errors is None else sum(abs(a) for a, _ in errors.eddy)


def _nonlinearity(s: _Scene) -> Any:
    row = s.condition.errors and s.condition.errors.gradient_nonlinearity
    if row is None:
        return 0.0
    shift = nonlinear_shift(s.config, row, s.maps, s.condition.offset_mm)
    return (shift.norm(dim=0) * s.inside).amax()


def _b1(s: _Scene) -> torch.Tensor:
    value = torch.as_tensor(s.condition.scanner.b1_scale)
    return s.rms((value.abs() if value.is_complex() else value) - 1.0)


def _t2star(s: _Scene) -> Any:
    spread = s.condition.scanner.b0_spread_hz
    return 0.0 if spread is None else s.rms(spread.square().sum(0).sqrt())


def _shading(s: _Scan) -> Any:
    if s.scan.shading is None:
        return 0.0
    seen, inside = s.scan.shading[0], s.scene.on_image
    mean = _mean(seen, inside)
    return _mean((seen - mean).square(), inside).sqrt() / mean.clamp_min(1e-9)


def _noise(s: _Scan) -> torch.Tensor:
    # A coil combination of unit-norm maps keeps the noise of a k-space sample, a line left out has none.
    level = s.scan.noise_std * _sampled(s).sqrt()
    return level / _mean(s.scan.resolved()[0], s.scene.on_image).clamp_min(1e-12)


def _sampled(s: _Scan) -> torch.Tensor:
    return (s.scan.mask.sum() / math.prod(pair(s.scan.matrix))).clamp_max(1.0)


def _undersampling(s: _Scan) -> torch.Tensor:
    return 1.0 - _sampled(s)


def _resolution(s: _Scan) -> float:
    full, own = pair(s.scene.config.matrix), pair(s.scan.matrix)
    return max(n / m for n, m in zip(full, own, strict=True)) - 1.0


def _digitiser(s: _Scene) -> float:
    if (row := s.condition.digitiser) is None:
        return 0.0
    return 2.0 ** (1 - row.bits) + max(0.0, row.fill - 1.0)


def _artefacts(s: _Scan) -> float:
    total = float(sum((s.scene.condition.artefacts or {}).values()))
    if (outside := s.scan.applied[0].interference) is None:
        return total
    spikes = 0.0 if outside.spikes is None else outside.spikes.strength
    return total + sum(line.strength for line in outside.lines) + spikes


def _drift(s: _Scan) -> float:
    errors, change = s.scan.applied[0].errors, 0.0
    if errors is not None and errors.field_drift is not None:
        times = np.linspace(0.0, s.scan.applied[-1].duration_s, 65)
        change = float(np.abs(errors.field_drift.at(times)).max())
    if (session := s.scene.condition.session) is not None:
        change += abs(session._replace(scan=s.index).change_hz(s.scene.condition.scanner))
    return change


def _echo(s: _Scan) -> float:
    echo = s.scan.applied[0].echo
    return 0.0 if echo is None else max(abs(v) for v in echo.shift)


def _band(s: _Scan) -> float:
    band = s.scan.applied[0].receive_band
    if band is None or not band.signal:
        return 0.0
    dwell_s = s.scene.config.protocols[s.protocol].dwell_us * 1e-6
    f = np.linspace(-0.5 / dwell_s, 0.5 / dwell_s, 257)
    gain = np.abs(np.asarray(band.response(f, dwell_s, s.scene.condition.field_t)))
    return float(1.0 - gain.min() / gain.max())


#: Fault to its strength in the unit of ``FAULTS``: those of the scanner and the patient, the same in
#: every scan of an item, and those of one scan.
_OF_SCENE = {
    "gradient_nonlinearity": _nonlinearity,
    "b0": lambda s: s.rms(total_b0(s.condition)),
    "b1": _b1,
    "concomitant": lambda s: 1.0 / s.condition.field_t if s.condition.scanner.concomitant else 0.0,
    "t2star": _t2star,
    "digitiser": _digitiser,
    "physiology": lambda s: float(any(moves(s.config, s.anatomy))),
}
_OF_SCAN = {
    "motion": _motion,
    "gradient_delay": lambda s: _largest(s, "gradient_delay_us"),
    "eddy": _eddy,
    "receive_bias": _shading,
    "noise": _noise,
    "undersampling": _undersampling,
    "resolution": _resolution,
    "artefacts": _artefacts,
    "drift": _drift,
    "echo": _echo,
    "gradient_scale": lambda s: _largest(s, "gradient_scale_error"),
    "receive_band": _band,
}


def _path(s: _Scan) -> torch.Tensor:
    """``[6, MOTION_STEPS]``: displacement along x, y, z (mm) and rotation about them (degrees)."""
    if s.poses is None:
        return torch.zeros(6, MOTION_STEPS)
    at = np.linspace(0, len(s.poses) - 1, MOTION_STEPS).round().astype(int)
    return torch.from_numpy(s.poses[at].T.astype(np.float32))


def scan_record(
    config: Any, anatomy: str, names: list[str], condition: Any, maps: Any, scans: list[Any]
) -> dict[str, torch.Tensor]:
    """``fault_strength`` and ``fault_known`` ``[N, F]`` and ``motion_path`` ``[N, 6, 32]`` of ``scans``, one
    row for each of the protocols ``names``; ``error_faults`` ``[F]``, the encoded largest strength of the
    item."""
    scene = _Scene(config, anatomy, condition, maps)
    rows = [_Scan(scene, *row, i) for i, row in enumerate(zip(names, scans, strict=True))]
    shared = {name: of(scene) for name, of in _OF_SCENE.items()}
    device = maps.pd.device
    pairs = [
        fault_vectors(shared | {k: of(row) for k, of in _OF_SCAN.items()}, device) for row in rows
    ]
    strength, known = (torch.stack(part) for part in zip(*pairs, strict=True))
    return {
        "fault_strength": strength,
        "fault_known": known,
        "motion_path": torch.stack([_path(row) for row in rows]).to(device),
        "error_faults": encode_strength(strength.amax(0)),
    }


def record_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the record: the order, unit and meaning of its columns."""
    if not config.scan_record:
        return {}
    return {"scan_record": {name: row._asdict() for name, row in FAULTS.items()}}
