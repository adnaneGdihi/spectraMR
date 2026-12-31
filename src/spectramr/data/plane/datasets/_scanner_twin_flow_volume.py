"""The ``phase_contrast`` item with partitions ("4-D flow"): a slab scanned once per velocity encoding
and heart phase, with the true velocity of its blood along x, y and z.

``spectramr_io.phase_contrast_volume`` scans it. The readout is sampled in full, so it is transformed
here: every readout position is a k-space over ky-kz of its own. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_vessel_physics import loses_blood, moving_walls
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets import _scanner_twin_blood as blood
from spectramr.data.plane.datasets import _scanner_twin_csf as csf
from spectramr.data.plane.datasets import _scanner_twin_flow_field as field
from spectramr.data.plane.datasets import _scanner_twin_vessel_physics as physics
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_errors
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased
from spectramr.data.plane.datasets._scanner_twin_frames import received
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM
from spectramr.data.plane.datasets._scanner_twin_library import (
    part,
    sequences,
    twin_library,
)
from spectramr.data.plane.datasets._scanner_twin_lines import slab_lines
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from spectramr.data.plane.datasets._scanner_twin_play import coils_of
from spectramr.data.plane.datasets._scanner_twin_slab_flow import (
    by_readout,
    moving_layers,
    served_planes,
    stream_of,
)
from spectramr.data.plane.datasets._scanner_twin_targets import unit_coils, unshaded
from spectramr.data.plane.datasets._scanner_twin_volume_scan import ask_library
from spectramr.data.plane.datasets._twin_generators import derived_seed
from spectramr.infrastructure.physics.fft_ops import sense_adjoint

__all__ = ["FlowVolumeScanner", "flow_volume_item"]

_KNOB = "phase_contrast.volume"
#: ``volume.imaging`` to the library's name of it.
_METHODS = {"closed_form": "closed", "engine": "played"}


class FlowVolumeScanner(TwinScanner):
    """A protocol is the 3-D sequence of one encoding, repeated over the encodings and heart phases.
    Its lines are the ``(heart phase, kz, ky)`` positions, the phase outer."""

    #: The ``VelocityEncoding`` of ``data.phase_contrast``; the route sets it.
    encoding: Any = None

    @property
    def slab(self) -> Any:
        return self.config.phase_contrast.volume

    def render(
        self, patient_class: str, seed: int, volunteer: str | None = None,
        preset: str | None = None, *, disease: bool = False,
    ) -> Any:  # fmt: skip
        maps = super().render(patient_class, seed, volunteer, preset, disease=disease)
        return replace(maps, slice_mm=self.slab.slice_mm)

    def layers(self, patient_class: str, seed: int, preset: str) -> list[Any]:
        """The tissue maps of every partition, or of its thinner layers, with their vessels."""
        fold = self.slab.layers_per_partition
        layers = render_slab(
            self, patient_class, seed, slices=self.slab.partitions * fold,
            slice_mm=self.slab.slice_mm / fold, field_t=self.field_t(preset),
        )  # fmt: skip
        anatomy, row = self.classes[patient_class][0], self.config.phase_contrast
        if row.csf is not None:
            layers = csf.with_csf(row.csf, layers, seed)
        elif row.flow_field is None:
            layers = blood.with_vessels(row, anatomy, layers, seed)
        return dephased(self.config, layers)

    def reads_timeline(self, protocol: str) -> bool:
        return True

    def stamp(self, protocol: str) -> dict[str, Any]:
        row, p = self.config.phase_contrast, self.config.protocols[protocol]
        return {
            "family": p.family,
            "flip_deg": p.flip_deg,
            "scans": row.heart_phases * (len(self.encoding.axes) + 1),
            "ideal_spoiling": self.slab.imaging == "closed_form",
            **self.slab.model_dump(include={"partitions", "slice_mm", "imaging"}),
        }

    def geometry(self, anatomy: str) -> dict[str, Any]:
        n, fov = self.config.matrix, self.config.fov_mm[anatomy]
        return {
            "matrix": (n, n), "fov_mm": (fov, fov), "partitions": self.slab.partitions,
            "slice_mm": self.slab.partitions * self.slab.slice_mm,
        }  # fmt: skip

    def full_sequence(self, anatomy: str, protocol: str, slice_mm: float) -> tuple[str, Any]:
        """The sequence of the first encoded direction; the others differ in the axis alone."""
        key = (anatomy, protocol)
        if key not in self._full:
            p, row, pc = self.config.protocols[protocol], self.config.phase_contrast, self.encoding
            venc = 100.0 * pc.venc_m_s
            try:
                text = sequences()[0].write_sequence(
                    p.family, dwell_us=p.dwell_us, venc_cm_s=venc, venc_axis=pc.axes[0],
                    venc_state="encoded", venc_reference=row.reference, **self.geometry(anatomy),
                    **p.options(),
                )  # fmt: skip
                seq = twin_library()[0].read_pulseq(text.encode())
                if hasattr(self, "classes"):  # one that only writes sequences has no patients
                    self._require_flow(anatomy, protocol, seq)
            except ValueError as exc:
                raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
            self._full[key] = (text, seq)
        return self._full[key]

    def _require_flow(self, anatomy: str, protocol: str, seq: Any) -> None:
        """Ask, before any step, whether the library scans the blood of a patient on this grid. Every
        encoding has the timing of ``seq``."""
        row = self.config.phase_contrast
        name = next(k for k, c in self.classes.items() if c[0] == anatomy)
        for preset in self.config.scanners:
            layers = self.layers(name, 0, preset)
            if row.csf is None and row.flow_field is None:
                drawn = blood.blood_of(row, anatomy, 0)
                blood.require_resolved(self.config, layers, drawn, self.slab, _KNOB)
            condition = self.condition(
                generator_from_seed(0), layers[len(layers) // 2], preset, anatomy, 0
            )
            layers, moving, _ = moving_layers(row, anatomy, layers, 0)
            flow = stream_of(row, moving)
            n, scans = self.config.matrix, len(self.encoding.axes) + 1
            lines = self.slab.partitions * n
            physics.require_views(row, self.config.protocols[protocol], lines, scans, flow)
            if row.heart_phases > 1:
                flow = replace(flow, frame=0)
            wrong = input_errors(condition, seq, 0)
            ask_library(self.slab, self.config.matrix, seq, layers, wrong, flow, True)

    def scan(
        self, protocol: str, layers: list[Any], by: Any, flow: Any, sampling: Any = None
    ) -> Any:
        """The library's noise-free scan of every encoding and heart phase; ``sampling`` is bool
        ``[(phase,) kz, ky]``."""
        p, pc, slab = self.config.protocols[protocol], self.encoding, self.slab
        row = self.config.phase_contrast
        n, nz = self.config.matrix, slab.partitions
        how = {
            "matrix": (nz, n, n), "slab_mm": nz * slab.slice_mm, "venc_cm_s": 100.0 * pc.venc_m_s,
            "axes": pc.axes, "reference": row.reference,
            "method": _METHODS[slab.imaging], "min_amplitude": p.min_amplitude, "dwell_us": p.dwell_us,
            **p.options(),
        }  # fmt: skip
        if row.flow_field is not None:  # one scan a phase, whose lines are taken afterwards
            return field.acquire_field(row, layers, by, flow, how)
        library = part(_KNOB, "phase_contrast_volume", ("acquire_volume_phase_contrast",))
        views = {"views": row.views} if row.views else {}
        return library.acquire_volume_phase_contrast(
            layers, by, flow=flow, noise_seed=None, sampling=sampling, **how, **views
        )

    def plays(
        self, anatomy: str, protocol: str, preset: str, item_seed: int
    ) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
        gen = generator_from_seed(item_seed)
        noise_seed, key = torch.randint(0, 2**62, (2,), generator=gen).tolist()
        row, scanner = self.config.phase_contrast, self.config.scanners[preset]
        n, nz, frames = self.config.matrix, self.slab.partitions, row.heart_phases
        if row.line_sampling == "per_phase":
            keys = [derived_seed(key, f"phase_contrast.lines.{t}") for t in range(frames)]
            drawn = [slab_lines(scanner, n, nz, k) for k in keys]
        else:
            drawn = [slab_lines(scanner, n, nz, key)] * frames
        lines = [t * nz * n + at for t, rows in enumerate(drawn) for at in rows]
        return gen, [(protocol, noise_seed, lines)]






class _Shots(NamedTuple):
    """``[C, E, T, kz, ky, kx]`` of the input, the lines of its scan alone, and of the noise-free
    reference, fully sampled."""

    observed: torch.Tensor
    reference: torch.Tensor
    scan: Any


def _acquired(
    scanner: FlowVolumeScanner, anatomy: str, protocol: str, layers: list[Any],
    condition: Condition, flow: Any, mask: torch.Tensor, noise_seed: int,
) -> _Shots:  # fmt: skip
    """``mask``: ``[T, nz, ny]`` bool. Errors of the input scan alone are scanned apart."""
    clean = scanner.scan(protocol, layers, condition.scanner, flow)
    sequence = scanner.full_sequence(anatomy, protocol, scanner.slab.slice_mm)[1]
    seen = input_errors(condition, sequence, noise_seed)
    # Over real beats the lines that are left out make the scan shorter.
    views, wrong = scanner.config.phase_contrast.views, clean
    if views or seen is not condition.scanner:
        wrong = scanner.scan(protocol, layers, seen, flow, mask[0] if views else mask)
    signal = wrong.kspace
    signal = signal.permute(2, 1, 0, 3, 4, 5)
    std = float(clean.noise_std.flat[0])  # one readout, so one level
    share = None
    if views:  # two phases of a short beat may take the same readout
        share = lambda v: physics.share_noise(v.view(signal.shape), wrong.readouts).flatten(1)  # noqa: E731
    observed = received(signal.flatten(1), std, noise_seed, condition.digitiser, share)
    observed = observed.reshape(signal.shape) * mask[..., None]
    return _Shots(observed, clean.kspace.permute(2, 1, 0, 3, 4, 5), clean)




def flow_volume_item(
    scanner: FlowVolumeScanner, *, protocol: str, patient_class: str, preset: str,
    patient_seed: int, item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The keys of ``phase_contrast_item`` with a readout axis ``X``; ``docs/scanner_twin.rst`` lists
    them. ``H`` and ``W`` are the phase-encoded axes, y and z."""
    del volunteer  # no phase contrast item is of a measured patient
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    row, n, nz = config.phase_contrast, config.matrix, scanner.slab.partitions
    layers = scanner.layers(patient_class, patient_seed, preset)
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(
        gen, layers[len(layers) // 2], preset, anatomy, coil_seed, layers=layers
    )
    layers, flow, vessel = moving_layers(row, anatomy, layers, patient_seed)
    device = layers[0].pd.device
    mask = torch.zeros(row.heart_phases * nz * n, dtype=torch.bool, device=device)
    mask[torch.as_tensor(lines, device=device)] = True
    mask = mask.reshape(row.heart_phases, nz, n)
    shots = _acquired(scanner, anatomy, protocol, layers, condition, flow, mask, noise_seed)
    entry = field.field_entry(flow) if row.flow_field is not None else {}
    flow = stream_of(row, flow)
    coils, shading = coils_of(condition.scanner, n), None
    if condition.shaded:
        coils, shading = unit_coils(coils)
    coils = coils.transpose(-1, -2)[..., None].repeat(1, 1, 1, nz)  # [C, x, y, z]

    def combined(kspace: torch.Tensor) -> torch.Tensor:  # [C, E, T, X, H, W] -> [E, T, X, H, W]
        return sense_adjoint(kspace[None], coils[None, :, None, None])[0, 0]

    measured = by_readout(shots.observed)
    zero_filled = combined(measured)
    scale = HEADROOM * zero_filled.abs().amax()
    truth = shots.scan.velocity_cm_s.permute(1, 0, 4, 3, 2).to(torch.float32) / 100.0
    venc = truth.new_full((len(scanner.encoding.axes),), shots.scan.venc_cm_s / 100.0)
    pixel = config.fov_mm[anatomy] / n
    item = {
        "coil_maps": coils,
        "venc": venc,
        "vessel_mask": shots.scan.vessel_mask.to(torch.float32).transpose(-1, -3),  # [(T,) X, H, W]
        "voxel_size_mm": truth.new_tensor([pixel, pixel, float(scanner.slab.slice_mm)]),
        "n_slices": torch.tensor(n, dtype=torch.int64),
        "scale": scale,
        "metadata": {
            "flow_vessel": vessel,
            **entry,
            **csf.csf_entry(config, patient_seed),
            **blood.blood_entry(config, anatomy, patient_seed, layers),
        },
    }
    if not scanner.serves_kspace:  # [channels, y, x, z], as the volume item serves its images
        return item | {
            "input": zero_filled[:, 0].angle().transpose(1, 2),
            "target": truth[:, 0].transpose(1, 2),
        }
    item |= physics.physics_truth(row, shots.scan, flow, vessel)
    if "z" in (axes := scanner.encoding.axes):  # mm^2 of the lumen in each voxel: m/s to mL/s
        found = served_planes(flow, vessel, layers, shots.scan, scanner.slab.layers_per_partition)
        # An outlet promises the flow of the inlet.
        keys = (
            ("inlet_mask",) if loses_blood(row, anatomy, vessel) else ("inlet_mask", "outlet_mask")
        )
        phases = (row.heart_phases,) if moving_walls(row) else ()
        for key, (at, share) in zip(keys, found, strict=False):
            plane = torch.zeros((len(axes), *phases, n, n, nz), device=device)
            plane[axes.index("z"), ..., at] = share.mT * pixel**2
            item[key] = plane
    reference = combined(by_readout(shots.reference)) / scale
    if shading is not None and config.scanners[preset].target_receive == "uniform":
        reference = unshaded(reference, shading.mT[..., None])  # [y, x] to [x, y, z]
    encodings = reference.shape[0]
    return item | {
        "input": measured / scale,
        # The same for every readout position.
        "mask": mask.float().transpose(-1, -2)[None, :, None].repeat(encodings, 1, 1, 1, 1),
        "target": reference,
        "image_ref": reference,
        "velocity": truth,
    }
