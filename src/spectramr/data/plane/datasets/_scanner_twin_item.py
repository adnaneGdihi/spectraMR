"""One simulated scan of one virtual patient: spectramr_io renders the patient and plays the
sequence, this module draws the item's conditions and shapes the batch keys. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, cast

import torch

from spectramr.config.schemas.data.scanner_twin_families import thinned
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets import _scanned_patients as scanned
from spectramr.data.plane.datasets import _scanner_twin_conditions as states
from spectramr.data.plane.datasets import _scanner_twin_reception as reception
from spectramr.data.plane.datasets._head_patients import HeadPatients
from spectramr.data.plane.datasets._labelled_patients import LabelledPatients
from spectramr.data.plane.datasets._measured_patients import MeasuredPatients
from spectramr.data.plane.datasets._scanner_twin_averages import averaged, once
from spectramr.data.plane.datasets._scanner_twin_body import moving_play, prepared
from spectramr.data.plane.datasets._scanner_twin_build import build_item
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction, wanted
from spectramr.data.plane.datasets._scanner_twin_coil_maps import CoilMaps
from spectramr.data.plane.datasets._scanner_twin_contrast_sets import kept_plays
from spectramr.data.plane.datasets._scanner_twin_disease import classes_of
from spectramr.data.plane.datasets._scanner_twin_drawable import require_drawable
from spectramr.data.plane.datasets._scanner_twin_fat_lines import with_fat_lines
from spectramr.data.plane.datasets._scanner_twin_fields import require_fields
from spectramr.data.plane.datasets._scanner_twin_gas import GasFields
from spectramr.data.plane.datasets._scanner_twin_gridding import play_of
from spectramr.data.plane.datasets._scanner_twin_heart import engine_plays, moves
from spectramr.data.plane.datasets._scanner_twin_inserted import with_additions
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_library import twin_library
from spectramr.data.plane.datasets._scanner_twin_lines import sampled_lines, with_lines_along
from spectramr.data.plane.datasets._scanner_twin_magnet import adjusted
from spectramr.data.plane.datasets._scanner_twin_play import (
    engine_options, played_acquisition, within_play_memory,
)  # fmt: skip
from spectramr.data.plane.datasets._scanner_twin_receiver import noise_level
from spectramr.data.plane.datasets._scanner_twin_sequences import write_spin_echo, written
from spectramr.data.plane.datasets._scanner_twin_targets import (
    Acquisition, Applied, Timing, line_mask, on_grid,
)  # fmt: skip
from spectramr.data.plane.datasets._scanner_twin_tissue import tissue_prepared
from spectramr.data.plane.datasets._scanner_twin_visibility import protocol_visibility
from spectramr.data.plane.datasets._twin_body_lesion import LesionBodies
from spectramr.data.plane.datasets._twin_generators import Generators

__all__ = ["TwinScanner", "twin_library"]


class TwinScanner:
    """Scans described by ``data.scanner_twin``; holds the fully sampled sequence per protocol."""

    def __init__(self, config: Any, *, serves_kspace: bool = False) -> None:
        self._writes(config)
        self.serves_kspace = serves_kspace  #: input and target are coil k-space, not magnitudes
        self.input_scale: Any = None  #: the declared ``KSpaceNormalizationSpec``; None: the default
        self.classes = classes_of(config.patients, scanned.VOLUNTEER_CLASSES)
        self.generators = Generators(config)
        self.lesions = LesionBodies(config)
        self.scans: Any = scanned.ScannedPatients(config) if config.scan else None
        self.measured: Any = MeasuredPatients(config, self.generators) if config.measured else None
        self.labelled: Any = LabelledPatients(config) if config.labelled else None
        self.heads: Any = HeadPatients(config) if config.head else None
        if self.measured:
            self.generators.refuse_measured(config.measured, self.classes)
        self._coils = CoilMaps()
        self.gas = GasFields(self.labelled)
        self.fixed_coils = False  #: draw the coils once per scene, whatever the protocols
        require_fields(config)
        require_drawable(self)

    def _writes(self, config: Any) -> None:
        """What writing sequences needs. ``device`` is that of the scans; the datasets set the run's."""
        self.config, self.device = config, torch.device("cpu")
        self._full: dict[tuple[str, str], tuple[str, Any]] = {}
        self._codes: dict[tuple[str, str, int, bool], tuple[str, Any]] = {}
        self.ahead: dict[tuple, Any] = {}  #: sequences written before their scan

    @classmethod
    def writer_of(cls, config: Any) -> TwinScanner:
        """One of ``config.item``'s kind that only writes sequences, and reads no patient from disk."""
        writer = object.__new__(item_kind(config.item).scanner_of(config) or cls)  # ty: ignore[invalid-argument-type]
        writer._writes(config)
        return writer

    @classmethod
    def for_item(cls, config: Any, *, serves_kspace: bool) -> TwinScanner:
        return (item_kind(config.item).scanner_of(config) or cls)(config, serves_kspace=serves_kspace)

    def add_protocol(self, name: str, protocol: Any) -> None:
        """A protocol the config did not name, until :meth:`drop_protocol`."""
        self.config.protocols[name] = protocol

    def drop_protocol(self, name: str) -> None:
        """The protocol and every sequence kept of it."""
        del self.config.protocols[name]
        for kept in cast("tuple[Any, ...]", (self._full, self._codes, self.ahead)):
            for key in [k for k in kept if k[1] == name]:
                del kept[key]

    def reads_timeline(self, protocol: str) -> bool:
        """Whether the protocol's timing is that of its sequence's first readout."""
        return self.config.protocols[protocol].closed_form

    def samples_lines(self, protocol: str) -> bool:
        """Whether the sequence of an item plays its lines alone; else all are played and some kept."""
        return self.config.protocols[protocol].closed_form

    def stamp(self, protocol: str) -> dict[str, Any]:
        """What provenance says of ``protocol`` besides its timing."""
        return {}

    def field_t(self, preset: str | None) -> float:
        """The field of ``preset``; that of the config when it has none of its own."""
        return (preset and self.config.scanners[preset].field_t) or self.config.field_t

    def render(
        self, patient_class: str, seed: int, volunteer: str | None = None,
        preset: str | None = None, *, disease: bool = False,
    ) -> Any:  # fmt: skip
        """The patient at the field of ``preset``; ``volunteer`` names the person behind a measured
        or scanned one. ``disease`` asks for the grid a course is applied on."""
        render, who = self.lesions.rendered, (patient_class, seed)
        if patient_class in scanned.VOLUNTEER_CLASSES:
            render, who = scanned.volunteer_maps, (*who, cast(str, volunteer))
        maps, own = render(self, *who, self.field_t(preset), disease=disease), self.config.slice_mm
        maps = replace(maps, slice_mm=own.get(patient_class.split("/")[0], maps.slice_mm)) if own else maps
        return with_additions(self.config, patient_class, seed, maps)

    def patient_library(self) -> Any:
        """``spectramr_io.patient_twin``; the view of an item that draws its patient has its own."""
        return twin_library()[2]

    def acquired(self, protocol: str) -> int:
        """The matrix ``protocol`` acquires."""
        return self.config.protocols[protocol].matrix or self.config.matrix

    def sequence(
        self,
        anatomy: str,
        protocol: str,
        slice_mm: float,
        lines: list[int],
        matrix: int | None = None,
    ) -> tuple[str, Any]:
        """``(.seq text, parsed sequence)`` of ``protocol`` sampling ``lines`` of ``matrix``, the
        protocol's own by default."""
        n = matrix or self.acquired(protocol)
        key = (anatomy, protocol, slice_mm, tuple(lines), n)
        if (started := self.ahead.pop(key, None)) is not None:
            return started.result()
        return write_spin_echo(self.config, anatomy, protocol, slice_mm, lines, n)

    def encoded(
        self, anatomy: str, protocol: str, slice_mm: float, matrix: int, whole: bool = False
    ) -> tuple[str, Any]:
        """``(.seq text, its encoding)`` of ``protocol``, for the sequence engine; ``whole``: with the samples
        that its own options leave out."""
        row = self.config.protocols[protocol]
        size = matrix if row.file is None else self.acquired(protocol)
        whole = whole and bool(thinned(row))
        if (key := (anatomy, protocol, size, whole)) not in self._codes:
            self._codes[key] = written(
                self.config, anatomy, protocol, slice_mm, size, self.device, whole
            )
        return self._codes[key]

    def full_sequence(self, anatomy: str, protocol: str, slice_mm: float) -> tuple[str, Any]:
        """Every line at the matrix of the targets, or the file of a protocol that names one."""
        key = (anatomy, protocol)
        if not self.config.protocols[protocol].closed_form:
            text, code = self.encoded(anatomy, protocol, slice_mm, self.config.matrix)
            return text, code.sequence
        if key not in self._full:
            lines = list(range(pair(n := self.config.matrix)[0]))
            self._full[key] = self.sequence(anatomy, protocol, slice_mm, lines, n)
        return self._full[key]

    def __getstate__(self) -> dict[str, Any]:
        fresh = {"_full": {}, "_codes": {}, "_coils": CoilMaps(), "ahead": {}}
        fresh |= {"lesions": LesionBodies(self.config), "gas": GasFields(self.labelled)}
        return {**self.__dict__, **fresh}  # parsed sequences are native objects

    def conditions(
        self, preset: str, item_seed: int, n: int, acquired: int | None = None
    ) -> tuple[torch.Generator, int, list[int]]:
        """The generator of the item's field errors, its noise seed and its lines, out of the
        central ``acquired`` of ``n``."""
        gen = generator_from_seed(item_seed)
        noise_seed, mask_key = torch.randint(0, 2**62, (2,), generator=gen).tolist()
        support = reception.acquired_support(pair(n)[0], acquired)
        return gen, noise_seed, sampled_lines(self.config.scanners[preset], support, mask_key)

    def plays(
        self, anatomy: str, protocol: str, preset: str, item_seed: int
    ) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
        """The generator of the field errors, and ``(protocol, noise seed, lines)`` per scan:
        one for a protocol of the anatomy, all of them for a cell named after its item kind."""
        if protocol in self.config.protocol_of[anatomy]:
            kept = self.config.protocols[protocol].acquired_lines
            gen, noise, lines = self.conditions(preset, item_seed, self.acquired(protocol), kept)
            return gen, [play_of(self, anatomy, protocol, preset, noise, lines)]
        gen, _, _ = self.conditions(preset, item_seed, self.config.matrix)
        names = self.config.protocol_of[anatomy]
        seeds = torch.randint(0, 2**62, (len(names),), generator=gen).tolist()
        out, scans = [], [*zip(names, seeds, strict=True)]
        for name, seed in kept_plays(self.config, anatomy, item_seed, scans):
            kept = self.config.protocols[name].acquired_lines
            drawn = self.conditions(preset, seed, self.acquired(name), kept)[1:]
            out.append(play_of(self, anatomy, name, preset, *drawn))
        return gen, out

    def condition(
        self, gen: torch.Generator, maps: Any, preset: str, anatomy: str, coil_seed: int,
        meanwhile: Callable[[], None] | None = None, layers: list[Any] | None = None,
    ) -> states.Condition:  # fmt: skip
        """The scanner with the field errors ``gen`` draws, adjusted on ``maps`` or on a slab's ``layers``."""
        # Coils drawn per scan would move with the matrix, away from the maps the model is given.
        fixed = (
            self.fixed_coils
            or reception.holds_maps(self.config, preset, anatomy)
            or engine_plays(self.config, preset, anatomy)
            or any(
                self.acquired(p) != self.config.matrix or not self.config.protocols[p].closed_form
                for p in self.config.protocol_of[anatomy]
            )
        )
        condition = states.draw_condition(
            self.config, preset, anatomy, maps, gen, coil_seed, fixed_coils=fixed, kept=self._coils,
            meanwhile=meanwhile,
        )  # fmt: skip
        condition = self.gas.added(self.config, condition, maps, layers)
        return adjusted(self.config, self.config.scanners[preset], condition, maps, gen, layers)

    @within_play_memory
    def acquire(
        self, anatomy: str, protocol: str, maps: Any, condition: states.Condition, lines: list[int],
        noise: int,
    ) -> Acquisition:  # fmt: skip
        """``protocol`` at its own matrix with noise, errors and converter, of which ``lines`` are
        kept, and every line at the matrix of the targets without them."""
        tissue = partial(tissue_prepared, self, anatomy, protocol)
        row = self.config.protocols[protocol]
        maps, condition = prepared(self.config, row, maps, condition, tissue)
        maps = with_fat_lines(self.config, maps)
        condition = reception.echo_shifted(self.config, row, condition)
        maps, condition, back = with_lines_along(self.config.phase_encode_axis, maps, condition)
        scan = back(averaged(
            partial(self._scan, anatomy, protocol, maps), row.averages, condition, lines, noise,
            moves=any(moves(self.config, anatomy)),
        ))  # fmt: skip
        scan = reception.received(self.config, row, condition.coils, scan, noise)
        return scan.with_unit_coils() if condition.shaded else scan

    def _scan(
        self, anatomy: str, protocol: str, maps: Any, condition: states.Condition, lines: list[int],
        noise: int,
    ) -> Acquisition:  # fmt: skip
        n, m, row = self.config.matrix, self.acquired(protocol), self.config.protocols[protocol]
        tissue = partial(tissue_prepared, self, anatomy, protocol)  # for the phases of a motion
        moving = moving_play(
            self.config, anatomy, row, maps, noise, tissue,
            redraw=self.lesions.redraw, repeat=condition.repeat, b0=b0_direction(condition.scanner),
        )  # fmt: skip
        if moving or self.config.spin_physics or not (row.closed_form and condition.closed_form):
            code = self.encoded(anatomy, protocol, maps.slice_mm, m)[1]
            fine = self.encoded(anatomy, protocol, maps.slice_mm, n, whole=True)[1]
            return played_acquisition(
                code, fine, maps, condition, matrix=(m, n), lines=lines, noise_seed=noise,
                options=engine_options(self.config, row), moving=moving, recon=row.recon,
            )  # fmt: skip
        run = partial(twin_library()[1].scan, method=self.config.scan_sum)
        full_seq = self.full_sequence(anatomy, protocol, maps.slice_mm)[1]
        clean = partial(run, full_seq, *wanted(maps, condition), noise_seed=None)
        full = once(condition.repeat, "full", clean)
        _, under_seq = self.sequence(anatomy, protocol, maps.slice_mm, lines)
        scanner = states.input_condition(condition, under_seq, noise)
        under = run(under_seq, maps, scanner, noise_seed=noise)
        mask = line_mask(under.line_index, pair(n), pair(m), under.kspace.device)
        std = torch.as_tensor(under.noise_std * noise_level(condition.coils)).to(mask.device, torch.float32)
        return Acquisition(
            on_grid(under.kspace, under.line_index, n), on_grid(full.kspace, full.line_index, n),
            mask, full.coil_maps, float(under.b_value), std, m, Timing(row.tr_ms, row.te_ms, 0.0, 90.0, 1),
            None, (Applied.of(scanner, scanner, under_seq),),
        )  # fmt: skip

    def visibility(self, patient_class: str, maps: Any) -> dict[str, float]:
        """:func:`~._scanner_twin_visibility.protocol_visibility` of this scanner."""
        return protocol_visibility(self, patient_class, maps)

    @within_play_memory
    def build(self, protocol: str, **seeds: Any) -> dict[str, Any]:
        """The item of ``config.item``'s kind; ``protocol`` is that of its cell."""
        return build_item(self, protocol, seeds)
