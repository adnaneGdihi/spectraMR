"""The ``volume`` item: a 3-D encoded slab, undersampled in ky-kz; a spoiled gradient echo or a fast
spin echo.

``_scanner_twin_volume_scan`` images it. All data is SIMULATED.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_families import thinned
from spectramr.config.schemas.data.scanner_twin_vessels import slab_blood
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets import _scanner_twin_blood as blood
from spectramr.data.plane.datasets._scanned_patients import volunteer_slab
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_errors
from spectramr.data.plane.datasets._scanner_twin_images import image_of
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_library import (
    encoded_text,
    part,
    sequences,
)
from spectramr.data.plane.datasets._scanner_twin_lines import slab_lines
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from spectramr.data.plane.datasets._scanner_twin_play import timing_of
from spectramr.data.plane.datasets._scanner_twin_pulses import pulse_options, require_played
from spectramr.data.plane.datasets._scanner_twin_receiver import as_received
from spectramr.data.plane.datasets._scanner_twin_slab import (
    slab_options,
    slab_timing,
    slices_encoded,
)
from spectramr.data.plane.datasets._scanner_twin_targets import (
    Acquisition,
    Timing,
    map_targets,
    pooled,
)
from spectramr.data.plane.datasets._scanner_twin_tissue import tissue_prepared
from spectramr.data.plane.datasets._scanner_twin_volume_scan import IMAGING, ask_library, scan_slab
from spectramr.infrastructure.physics.fft_ops import ifftnc

__all__ = ["VolumeAcquisition", "VolumeScanner", "volume_item"]


class _Family(NamedTuple):
    #: What the items are conditioned on.
    timing: Callable[[Any], Timing]
    #: What provenance says besides the first readout of the sequence, which it overrides.
    stamp: Callable[[Any], dict[str, Any]]


def _stated(row: Any) -> dict[str, Any]:
    return {"family": row.family, "image": row.image, **row.options()}


#: One row per family that the closed form serves; the timing of the others is read from their sequence.
_FAMILIES: dict[str, _Family] = {
    "gradient_echo": _Family(lambda p: Timing(p.tr_ms, p.te_ms, 0.0, p.flip_deg, 1), lambda p: {}),
    # ``te_ms`` is that of the k-space centre; the first readout comes one echo spacing in.
    "fast_spin_echo": _Family(
        lambda p: Timing(p.tr_ms, p.te_ms, p.ti_ms or 0.0, 90.0, p.echo_train),
        lambda p: {"family": p.family, "view_order": p.view_order, **p.options()},
    ),
}


class VolumeAcquisition(Acquisition):
    """``[coils, kz, ky, kx]`` of a slab; its images are ``[1, z, y, x]`` root sums of squares."""

    __slots__ = ()

    def combine(self, kspace: torch.Tensor) -> torch.Tensor:
        return ifftnc(kspace, dims=(-3, -2, -1)).abs().square().sum(0, keepdim=True).sqrt()


class VolumeScanner(TwinScanner):
    """A protocol is one 3-D sequence; its lines are the ``(kz, ky)`` positions, ``kz`` outer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: Per written sequence, the sample at each place of its k-space grid.
        self._orders: dict[int, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {**super().__getstate__(), "_orders": {}}  # keyed by the identity of a sequence

    def render(
        self,
        patient_class: str,
        seed: int,
        volunteer: str | None = None,
        preset: str | None = None,
        *,
        disease: bool = False,
    ) -> Any:
        maps = super().render(patient_class, seed, volunteer, preset, disease=disease)
        return replace(maps, slice_mm=self.config.volume.slice_mm)

    def volume(
        self, patient_class: str, seed: int, volunteer: str | None, preset: str
    ) -> list[Any]:
        """The tissue maps of every partition."""
        vol = self.config.volume
        grid = (vol.partitions, vol.slice_mm, self.field_t(preset))
        if (layers := volunteer_slab(self, patient_class, seed, volunteer, *grid)) is not None:
            return layers
        layers = render_slab(
            self, patient_class, seed,
            slices=vol.partitions, slice_mm=vol.slice_mm, field_t=self.field_t(preset),
        )  # fmt: skip
        if self.config.blood_flow is None:
            return layers
        row, anatomy = slab_blood(self.config), self.classes[patient_class][0]
        return blood.with_vessels(row, anatomy, layers, seed)

    def with_blood(
        self, condition: Condition, anatomy: str, layers: list[Any], patient_seed: int
    ) -> Condition:
        """``condition`` with the moving blood of the patient of ``layers``."""
        if (row := slab_blood(self.config)) is None:
            return condition
        state = self.config.blood_flow
        flow = blood.slab_flow(
            layers, blood.blood_of(row, anatomy, patient_seed),
            profile=state.profile, inflow=state.inflow,
        )  # fmt: skip
        return condition._replace(flow=replace(flow, velocity_phase=state.velocity_phase))

    def encoded(
        self, anatomy: str, protocol: str, slice_mm: float, matrix: int, whole: bool = False
    ) -> tuple[str, Any]:
        p, n = self.config.protocols[protocol], self.config.matrix
        key = (anatomy, protocol, n, whole and bool(thinned(p)))
        if key not in self._codes:
            fov = self.config.fov_mm[anatomy]
            try:
                text = sequences()[0].write_sequence(
                    p.family, matrix=(n, n), fov_mm=(fov, fov), dwell_us=p.dwell_us,
                    **slab_options(self.config, p, slice_mm), **p.options(whole=whole),
                    **pulse_options(p),
                )  # fmt: skip
            except TypeError as exc:  # names an option that is missing
                raise ValueError(f"scanner_twin.protocols.{protocol}: {exc}") from exc
            # The closed form is told of ideal spoiling when it scans.
            ideal = p.ideal_spoiling and self.config.volume.imaging == "engine"
            code = image_of(p, encoded_text(text, ideal))
            require_played(p, code.sequence)
            self._codes[key] = (text, code)
        return self._codes[key]

    def full_sequence(self, anatomy: str, protocol: str, slice_mm: float) -> tuple[str, Any]:
        key = (anatomy, protocol)
        if key not in self._full:
            text, code = self.encoded(anatomy, protocol, slice_mm, self.config.matrix)
            self._require_flow(anatomy, protocol, code.sequence)
            self._full[key] = (text, code.sequence)
        return self._full[key]

    def _require_flow(self, anatomy: str, protocol: str, seq: Any) -> None:
        """Ask, before any step, whether the library scans the blood of a patient on this grid."""
        if (row := slab_blood(self.config)) is None:
            return
        where = f"scanner_twin.protocols.{protocol} with blood_flow"
        name = next(n for n, c in self.classes.items() if c[0] == anatomy)
        for preset in self.config.scanners:
            try:
                layers = self.volume(name, 0, None, preset)
                drawn = blood.blood_of(row, anatomy, 0)
                blood.require_resolved(self.config, layers, drawn, self.config.volume, where)
                gen = generator_from_seed(0)
                condition = self.condition(
                    gen, layers[len(layers) // 2], preset, anatomy, 0, layers=layers
                )
                condition = self.with_blood(condition, anatomy, layers, 0)
                scanner = input_errors(condition, seq, 0)
                ask_library(
                    self.config.volume, self.config.matrix, seq, layers, scanner, condition.flow,
                    self.config.protocols[protocol].ideal_spoiling,
                )  # fmt: skip
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc

    def plays(
        self, anatomy: str, protocol: str, preset: str, item_seed: int
    ) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
        gen = generator_from_seed(item_seed)
        noise_seed, mask_key = torch.randint(0, 2**62, (2,), generator=gen).tolist()
        lines = slab_lines(
            self.config.scanners[preset],
            self.config.matrix,
            self.config.volume.partitions,
            mask_key,
        )
        return gen, [(protocol, noise_seed, lines)]

    def _scan(
        self, anatomy: str, protocol: str, maps: Any, condition: Any, lines: list[int],
        noise: int,
    ) -> VolumeAcquisition:  # fmt: skip
        """``maps``: the slab's layers."""
        n, vol, row = self.config.matrix, self.config.volume, self.config.protocols[protocol]
        code, fine = (
            self.encoded(anatomy, protocol, vol.slice_mm, n, whole)[1] for whole in (False, True)
        )
        scan = scan_slab(
            self.config, anatomy, row, code, fine, maps, condition, lines, noise, self._orders,
            redraw=self.lesions.redraw_slab,
            tissue=partial(tissue_prepared, self, anatomy, protocol),
        )  # fmt: skip
        shape, device = (-1, vol.partitions, n, n), scan.measured.device
        coils = torch.as_tensor(condition.scanner.coil_maps, device=device)
        mask = torch.zeros(vol.partitions * n, device=device)
        mask[torch.as_tensor(lines, device=device)] = 1.0
        mask = mask.reshape(1, vol.partitions, n, 1)
        return VolumeAcquisition(
            slices_encoded(scan.measured.reshape(shape) * mask, row) * scan.read,
            slices_encoded(scan.reference.reshape(shape), row, whole=True), mask * scan.read,
            as_received(condition.scanner, coils), 0.0,
            torch.as_tensor(scan.noise_std, dtype=torch.float32, device=device), n,
            _FAMILIES[row.family].timing(row) if row.family in _FAMILIES
            else slab_timing(row, timing_of(code)),
        )  # fmt: skip

    def reads_timeline(self, protocol: str) -> bool:
        return True

    def stamp(self, protocol: str) -> dict[str, Any]:
        vol, row = self.config.volume, self.config.protocols[protocol]
        played = IMAGING[vol.imaging][2](self.config, row)
        played.pop("pulses", None)  # recorded with the protocol
        if row.ideal_spoiling:
            played["ideal_spoiling"] = True
        return {
            "partitions": vol.partitions,
            "slice_mm": vol.slice_mm,
            "imaging": vol.imaging,
            **played,
            **self._accuracy(row.family),
            **(_FAMILIES[row.family].stamp(row) if row.family in _FAMILIES else _stated(row)),
        }

    def _accuracy(self, family: str) -> dict[str, float]:
        """The relative error the closed form allows its expansion of scanner errors and motion."""
        if self.config.volume.imaging != "closed_form" or family != "gradient_echo":
            return {}
        return {
            "error_tolerance": part("volume.imaging", "scanner_lines", ("TOLERANCE",)).TOLERANCE
        }


@register_item_kind("volume", scanner=VolumeScanner)
def volume_item(
    scanner: VolumeScanner, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` (zero-filled) and ``target`` ``[1, H, W, D]``, root sum of squares over the coils,
    with the maps and the lesion mask of every partition. Depth is last, as volumes are served."""
    anatomy = scanner.classes[patient_class][0]
    nz = scanner.config.volume.partitions
    layers = scanner.volume(patient_class, patient_seed, volunteer, preset)
    gen, [(_, noise_seed, lines)] = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(
        gen, layers[nz // 2], preset, anatomy, coil_seed, layers=layers
    )
    condition = scanner.with_blood(condition, anatomy, layers, patient_seed)
    scan = scanner.acquire(anatomy, protocol, layers, condition, lines, noise_seed)

    def image(kspace: torch.Tensor) -> torch.Tensor:
        return scan.combine(kspace).movedim(1, -1)

    observed = image(scan.measured)
    scale = HEADROOM * observed.amax()

    item = {
        "input": observed / scale,
        "target": image(scan.reference) / scale,
        "lesion_mask": torch.stack([pooled(m, m.lesion) for m in layers], -1),
        "b_values": scale.new_zeros(()),
        "scale": scale,
        "metadata": blood.blood_entry(scanner.config, anatomy, patient_seed, layers),
    }
    if layers[0].adc_known:
        coils = condition.scanner.coil_maps
        shading = None
        if coils is not None:
            coils = as_received(condition.scanner, torch.as_tensor(coils, device=scale.device))
            shading = pooled(layers[0], coils.abs().square().sum(0).sqrt())
        rows = [map_targets(m, scale, shading) for m in layers]
        item |= {name: torch.stack([row[name] for row in rows], -1) for name in rows[0]}
    return item
