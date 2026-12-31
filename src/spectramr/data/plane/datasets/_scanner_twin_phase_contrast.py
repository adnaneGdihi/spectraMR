"""The ``phase_contrast`` item: one slice scanned once per velocity encoding and heart phase, with the
true velocity of its blood. ``spectramr_io.phase_contrast`` plays it. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_csf import leaves_reference
from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.data.plane.datasets._scanner_twin_blood import blood_of, flow_library
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_errors
from spectramr.data.plane.datasets._scanner_twin_csf import (
    csf_entry,
    csf_field,
    csf_mask,
    csf_part,
    with_csf,
)
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased
from spectramr.data.plane.datasets._scanner_twin_drawn_patient import DrawnPatients
from spectramr.data.plane.datasets._scanner_twin_flow_field import VESSEL, in_slice
from spectramr.data.plane.datasets._scanner_twin_flow_volume import (
    FlowVolumeScanner,
    flow_volume_item,
)
from spectramr.data.plane.datasets._scanner_twin_frames import frame_mask, frame_plays, received
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_library import part, sequences, twin_library
from spectramr.data.plane.datasets._scanner_twin_play import coils_of
from spectramr.data.plane.datasets._scanner_twin_targets import pooled, unit_coils, unshaded
from spectramr.infrastructure.physics.fft_ops import sense_adjoint

__all__ = ["PhaseContrastScanner", "phase_contrast_item"]

_KNOB = "item: phase_contrast"


class PhaseContrastScanner(TwinScanner):
    """A protocol is the sequence of one encoding, repeated over the encodings and heart phases. Its
    lines are the ``(heart phase, ky)`` positions, the phase outer."""

    #: The ``VelocityEncoding`` of ``data.phase_contrast``; the route sets it.
    encoding: Any = None

    def render(
        self, patient_class: str, seed: int, volunteer: str | None = None,
        preset: str | None = None, *, disease: bool = False,
    ) -> Any:  # fmt: skip
        """The patient, with large vessels added to a brain, which is drawn without any."""
        maps, row = super().render(patient_class, seed, volunteer, preset, disease=disease), self.config.phase_contrast
        if row.csf is not None:
            [maps] = with_csf(row.csf, [maps], seed)
        if self.classes[patient_class][0] == "brain" and not (leaves_reference(row) or row.flow_field):
            drawn = row.cerebral_vessels
            how = {} if drawn == "disc" else {"footprint": drawn}
            maps = flow_library().add_cerebral_vessels(maps, **how)
        return dephased(self.config, maps)

    def patient_library(self) -> Any:
        row = self.config.phase_contrast
        if not leaves_reference(row):
            return super().patient_library()
        return DrawnPatients({"slice_z_mm": row.csf.slice_z_mm})

    def reads_timeline(self, protocol: str) -> bool:
        return True

    def stamp(self, protocol: str) -> dict[str, Any]:
        row, p = self.config.phase_contrast, self.config.protocols[protocol]
        shots = row.heart_phases * (len(self.encoding.axes) + 1)
        return {"family": p.family, "flip_deg": p.flip_deg, "scans": shots}

    def full_sequence(self, anatomy: str, protocol: str, slice_mm: float) -> tuple[str, Any]:
        """The sequence of the first encoded direction; the others differ in the axis alone."""
        key = (anatomy, protocol)
        if key not in self._full:
            p, row, pc = self.config.protocols[protocol], self.config.phase_contrast, self.encoding
            try:
                text = sequences()[0].write_sequence(
                    p.family, matrix=pair(self.config.matrix), fov_mm=fov_of(self.config, anatomy),
                    slice_mm=slice_mm, dwell_us=p.dwell_us, venc_cm_s=100.0 * pc.venc_m_s,
                    venc_axis=pc.axes[0], venc_state="encoded", venc_reference=row.reference,
                    **p.options(),
                )  # fmt: skip
            except ValueError as exc:
                raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
            self._full[key] = (text, twin_library()[0].read_pulseq(text.encode()))
        return self._full[key]

    def plays(
        self, anatomy: str, protocol: str, preset: str, item_seed: int
    ) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
        row = self.config.phase_contrast
        own = "phase_contrast.lines" if row.line_sampling == "per_phase" else None
        return frame_plays(
            self.config, protocol, preset, item_seed, frames=row.heart_phases, own=own
        )


class _Beat(NamedTuple):
    #: The library's ``VelocityField`` of the item.
    field: Any
    #: The vessel whose volume flow is served.
    vessel: str
    #: The patient, with the blood that a file adds.
    maps: Any
    #: The cells ``[y, x]`` of that blood; None for a vessel of the patient.
    lumen: Any = None


def _blood(row: Any, anatomy: str, maps: Any, patient_seed: int) -> _Beat:
    """The blood of one patient: their speeds and stenosis are the same on every scanner."""
    if row.flow_field is not None:
        painted, field, lumen = in_slice(row, maps)
        return _Beat(field, VESSEL, painted, lumen)
    if leaves_reference(row):
        return _Beat(csf_field(row, maps, patient_seed), csf_part(row), maps)
    blood = blood_of(row, anatomy, patient_seed)
    beat, frames = None, {}
    if row.heart_phases > 1:
        # The waveform is a function of the share of the beat, so its length changes nothing.
        beat = part(_KNOB, "patient_motion", ("Heartbeat",)).Heartbeat(rr_ms=1000.0)
        frames = {"frames": row.heart_phases}
    field = flow_library().vessel_velocity(
        maps,
        profile=row.profile,
        speeds=blood.speeds,
        jet=blood.jet,
        heartbeat=beat,
        inflow=row.inflow,
        **frames,
    )
    if row.csf is not None:
        return _Beat(csf_field(row, maps, patient_seed, field), csf_part(row), maps)
    return _Beat(field, blood.through, maps)


def _lumen(maps: Any, vessel: str) -> torch.Tensor:
    """Where ``vessel`` is on the object grid: what moves when its blood alone does."""
    library = flow_library()
    speeds = {
        n: replace(v, systolic_cm_s=float(n == vessel), diastolic_cm_s=float(n == vessel))
        for n, v in library.VESSELS.items()
    }
    alone = library.vessel_velocity(maps, frames=1, profile="plug", speeds=speeds)
    return alone.velocity_cm_s[0].abs().amax(0) > 0


class _Shots(NamedTuple):
    """``[C, E, T, H, W]`` k-space of the input, fully sampled, and of the noise-free reference."""

    observed: torch.Tensor
    reference: torch.Tensor
    scan: Any


def _acquired(
    scanner: PhaseContrastScanner, protocol: str, maps: Any, condition: Condition, noise_seed: int,
    sequence: Any,
) -> _Shots:  # fmt: skip
    """Every encoding of every heart phase. Errors of the input scan alone are played apart."""
    p, row, pc = scanner.config.protocols[protocol], scanner.config.phase_contrast, scanner.encoding
    library = part(_KNOB, "phase_contrast", ("acquire_phase_contrast",))
    size = pair(scanner.config.matrix)
    spoiled = {"ideal_spoiling": True} if p.ideal_spoiling else {}

    def played(by: Any) -> Any:
        return library.acquire_phase_contrast(
            maps, by, matrix=size, venc_cm_s=100.0 * pc.venc_m_s, noise_seed=None, axes=pc.axes,
            reference=row.reference, min_amplitude=p.min_amplitude, dwell_us=p.dwell_us, **p.options(),
            **spoiled,
        )  # fmt: skip

    clean = played(condition.scanner)
    seen = input_errors(condition, sequence, noise_seed)
    signal = (clean if seen is condition.scanner else played(seen)).kspace
    shape = signal.movedim(2, 0).shape
    flat = signal.movedim(2, 0).reshape(shape[0], -1)
    std = float(clean.noise_std[0, 0, 0])  # one readout, so one level
    flat = received(flat, std, noise_seed, condition.digitiser)
    observed = flat.reshape(shape).transpose(1, 2)
    return _Shots(observed, clean.kspace.movedim(2, 0).transpose(1, 2), clean)


def _scanner(config: Any) -> type[TwinScanner]:
    """The scanner of a slice or, with ``phase_contrast.volume``, of a slab."""
    return PhaseContrastScanner if config.phase_contrast.volume is None else FlowVolumeScanner


@register_item_kind("phase_contrast", scanner=_scanner)
def phase_contrast_item(
    scanner: PhaseContrastScanner | FlowVolumeScanner, *, protocol: str, patient_class: str, preset: str,
    patient_seed: int, item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The keys ``phase_contrast_recon`` reads (``data.domain.output: kspace``) or those of
    ``phase_contrast_flow`` (image); ``docs/scanner_twin.rst`` lists them."""
    if isinstance(scanner, FlowVolumeScanner):
        return flow_volume_item(
            scanner, protocol=protocol, patient_class=patient_class, preset=preset,
            patient_seed=patient_seed, item_seed=item_seed, coil_seed=coil_seed, volunteer=volunteer,
        )  # fmt: skip
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    n, frames = config.matrix, config.phase_contrast.heart_phases
    maps = scanner.render(patient_class, patient_seed, volunteer, preset)
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(gen, maps, preset, anatomy, coil_seed)
    beat = _blood(config.phase_contrast, anatomy, maps, patient_seed)
    maps = beat.maps
    sequence = scanner.full_sequence(anatomy, protocol, maps.slice_mm)[1]
    shots = _acquired(
        scanner, protocol, replace(maps, flow=beat.field), condition, noise_seed, sequence
    )
    device, encodings = shots.observed.device, shots.observed.shape[1]
    mask = frame_mask(lines, frames, n, device).repeat(encodings, 1, 1, 1)
    coils, shading = coils_of(condition.scanner, n), None
    if condition.shaded:
        coils, shading = unit_coils(coils)

    def combined(kspace: torch.Tensor) -> torch.Tensor:  # [C, E, T, H, W] -> [E, T, H, W]
        return sense_adjoint(kspace[None], coils[None, :, None, None])[0, 0]

    measured = shots.observed * mask
    zero_filled = combined(measured)
    scale = HEADROOM * zero_filled.abs().amax()
    truth = shots.scan.velocity_cm_s.movedim(1, 0).to(torch.float32)  # [n_dir, T, H, W]
    venc = truth.new_full((encodings - 1,), shots.scan.venc_cm_s)
    height, width = (f / m for f, m in zip(maps.fov_mm, pair(n), strict=True))
    item = {
        "coil_maps": coils,
        "velocity_cm_s": truth,
        "venc": venc / 100.0,
        "venc_cm_s": venc,
        "vessel_mask": shots.scan.vessel_mask.to(torch.float32),
        "voxel_size_mm": truth.new_tensor([float(maps.slice_mm), height, width]),
        "n_slices": torch.tensor(1, dtype=torch.int64),
        "scale": scale,
        "metadata": {"flow_vessel": beat.vessel, **csf_entry(config, patient_seed)},
    }
    if "z" in (axes := scanner.encoding.axes):  # mm^2 of the lumen in each pixel: velocity to mL/s
        plane = torch.zeros((len(axes), n, n), device=device)
        if (lumen := beat.lumen) is None:
            csf = config.phase_contrast.csf is not None
            lumen = (csf_mask if csf else _lumen)(maps, beat.vessel)
        plane[axes.index("z")] = pooled(maps, lumen.float())[0] * (height * width)
        item["inlet_mask"] = plane
    if scanner.serves_kspace:
        reference = combined(shots.reference) / scale
        if shading is not None and config.scanners[preset].target_receive == "uniform":
            reference = unshaded(reference, shading)
        return item | {
            "input": measured / scale,
            "mask": mask,
            "target": reference,
            "image_ref": reference,
            "velocity": truth / 100.0,
        }
    return item | {"input": zero_filled[:, 0].angle(), "target": truth[:, 0] / 100.0}
