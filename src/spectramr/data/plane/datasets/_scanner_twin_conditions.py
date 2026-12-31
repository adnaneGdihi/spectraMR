"""The scanner of an item: a preset's field, coils and errors as ``spectramr_io`` takes them, with
the parts that vary drawn from the item's generator. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_coils import coil_count
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_averages import Repeat
from spectramr.data.plane.datasets._scanner_twin_coil_maps import CoilMaps, positions
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_line_terms import line_terms, sized_terms
from spectramr.data.plane.datasets._scanner_twin_magnet import magnet_b0
from spectramr.data.plane.datasets._scanner_twin_receive import (
    heard,
    receiver_of,
    session_drift,
    with_echo_shift,
)
from spectramr.data.plane.datasets._scanner_twin_receiver import (
    alone,
    coil_matrices,
    converter,
    for_scan,
)
from spectramr.infrastructure.physics.degradations.blocks.volume_fields import smooth_random_field

__all__ = [
    "Condition", "draw_condition", "input_condition", "input_errors", "input_scan", "suppress_fat",
]  # fmt: skip


class Condition(NamedTuple):
    """``scanner`` is the library's condition of the scans. The input scan adds ``digitiser`` and
    ``errors``. ``closed_form``: whether ``scan`` can image it. ``offset_mm`` is the position of the
    slice along z. ``shaded``: the coils' root sum of squares is not 1. ``target``: another
    condition for the target scan; None: ``scanner``. ``artefacts``: added to the input k-space.
    ``repeat``: which of several averages the scan is; None: it is the only one. ``exchange`` names
    the errors that the input scan adds to ``scanner`` in its coordinates; None: they are the same.
    ``coils``: the preset's ``coils`` block. ``flow``: the moving blood of a slab, in every scan.
    ``fat``: the preset's own ``fat_suppression``. ``carried``: the off-resonance the patient makes.
    ``magnetic``: the part of the off-resonance that blood, calcium and iron make.
    ``implant``: what an implant does to the fields. ``receive``: the ``Received`` of the input scan.
    ``session``: the drift of the scanner over the scans of a session."""

    scanner: Any
    digitiser: Any
    errors: Any
    closed_form: bool
    offset_mm: float
    shaded: bool
    target: Any = None
    artefacts: Any = None
    repeat: Repeat | None = None
    exchange: Callable[[Any], Any] | None = None
    coils: Any = None
    flow: Any = None
    fat: Any = None
    carried: Any = None
    magnetic: Any = None
    implant: Any = None
    receive: Any = None
    session: Any = None

    @property
    def field_t(self) -> float:
        return self.scanner.field_t


def _errors_library(knob: str) -> Any:
    names = ("ScannerErrors", "Motion", "excitations", "SLICE_PROFILES")
    return part(knob, "scanner_errors", names)


def _shared_errors(row: Any) -> Any:
    """What the target scan has too, as the library's ``ScannerErrors``."""
    return _errors_library("scanners.*.errors").ScannerErrors(slice_profile=row.slice_profile)


def _nonlinearity(row: Any) -> Any:
    """The library's ``GradientNonlinearity`` of the schema block, or None."""
    if row is None:
        return None
    library = part(
        "scanners.*.errors.gradient_nonlinearity", "scanner_gradients", ("GradientNonlinearity",)
    )
    return library.GradientNonlinearity(
        dict(row.x), dict(row.y), dict(row.z), radius_mm=row.radius_mm
    )


def suppress_fat(scanner: Any, share: Any) -> Any:
    """``scanner``, a library condition or None, removing ``share`` of the fat signal, or playing the
    pulse that ``share`` describes."""
    if share == 0.0 or scanner is None:
        return scanner
    errors = scanner.errors or _errors_library("protocols.*.fat_suppression").ScannerErrors()
    if not isinstance(share, float):
        library = part("protocols.*.fat_suppression", "fat_pulse", ("FatPulse",))
        share = library.FatPulse(**share.model_dump())
    return replace(scanner, errors=replace(errors, fat_suppression=share))


def _drawn(row: Any, anatomy: str, gen: torch.Generator) -> Any:
    """``row`` with the sizes of one item; a clean item keeps only the shared slice profile."""
    if row is None or row.draw is None:
        return row
    share, *u = torch.rand(4, generator=gen).tolist()
    each = row.draw.clean_each
    shares = [share, *torch.rand(2, generator=gen).tolist()] if each else [share] * 3
    scales = row.draw.scales[anatomy]
    ranges = (scales.delay, scales.eddy, scales.motion)
    return _sized(row, *(
        0.0 if share < row.draw.clean_share else low + (high - low) * x
        for (low, high), x, share in zip(ranges, u, shares, strict=True)
    ))  # fmt: skip


def largest_errors(row: Any, anatomy: str) -> Any:
    """``row`` with the largest sizes its ranges draw."""
    if row is None or row.draw is None:
        return row
    scales = row.draw.scales[anatomy]
    return _sized(row, scales.delay[1], scales.eddy[1], scales.motion[1])


def _sized(row: Any, delay: float, eddy: float, motion: float) -> Any:
    """``row`` with its sizes times these factors, and nothing left to draw."""
    moved = row.motion
    if moved is not None:
        sizes = {k: getattr(moved, k) * motion for k in ("translation_mm", "rotation_deg")}
        moved = moved.model_copy(update=sizes) if motion else None
    update = {
        "gradient_delay_us": tuple(delay * d for d in row.gradient_delay_us),
        "eddy": [(a * eddy, t) for a, t in row.eddy] if eddy else [],
        "motion": moved,
        "line_terms": sized_terms(row.line_terms, eddy),
        "draw": None,
    }
    return row.model_copy(update=update)


def input_errors(condition: Condition, seq: Any, seed: int, code: Any = None) -> Any:
    """The library's condition of the input scan of ``seq``; ``seed`` draws its
    motion. ``code``: its encoding, one readout per excitation, for a reference pose at the k-space centre."""
    scanner = _with_errors(condition, seq, seed, code)
    if condition.session is not None:
        scanner = condition.session.of(scanner)
    scanner = with_echo_shift(scanner, condition.receive)
    if condition.exchange is not None and scanner is not condition.scanner:
        scanner = condition.exchange(scanner)
    return scanner


def input_condition(condition: Condition, seq: Any, noise_seed: int) -> Any:
    """:func:`input_errors` with the receiver of the scan: its band, interference and converter."""
    scanner = _heard(input_errors(condition, seq, noise_seed), condition, noise_seed)
    return replace(scanner, digitiser=for_scan(condition.digitiser, noise_seed))


def input_scan(
    condition: Condition, seq: Any, noise_seed: int, code: Any = None
) -> tuple[Condition, Any, Any]:
    """The input scan of ``seq`` in two steps: ``condition`` with coils that know nothing of each other,
    the scanner that plays, and the receiver that takes its samples."""
    receiver = _heard(condition.scanner, condition, noise_seed)
    condition = alone(condition)
    return condition, input_errors(condition, seq, noise_seed, code), receiver


def _heard(scanner: Any, condition: Condition, noise_seed: int) -> Any:
    whole = condition.repeat.seed if condition.repeat else noise_seed
    return heard(scanner, condition.receive, noise_seed, whole)


def _with_errors(condition: Condition, seq: Any, seed: int, code: Any) -> Any:
    """``condition.scanner`` with the errors of the input scan."""
    row = condition.errors
    if row is None or not row.input_only:
        return condition.scanner
    library, motion = _errors_library("scanners.*.errors"), None
    if row.motion is not None:
        now = condition.repeat or Repeat(0, 1, seed, {})
        one = library.excitations(seq)
        centre = None
        if row.motion.reference_pose == "kspace_centre":
            central = code.readout[(code.k**2).sum(1).argmin()]
            centre = one - code.readouts + int(central)  # dummies come first
        course = _poses(row.motion, one * now.count, now.seed, centre)
        motion = library.Motion(*now.part_of(course))
    errors = replace(
        condition.scanner.errors, gradient_delay_us=tuple(row.gradient_delay_us),
        eddy=tuple(tuple(e) for e in row.eddy), motion=motion,
        gradient_nonlinearity=_nonlinearity(row.gradient_nonlinearity),
    )  # fmt: skip
    if any(row.gradient_scale_error):
        errors = replace(errors, gradient_scale_error=tuple(row.gradient_scale_error))
    if terms := line_terms(row.line_terms, condition.field_t):
        errors = replace(
            errors, eddy_cross=terms["eddy_cross"], eddy_b0=terms["eddy_b0"],
            field_drift=terms["field_drift"],
        )  # fmt: skip
    return replace(condition.scanner, errors=errors)


def _poses(row: Any, n: int, seed: int, centre: int | None = None) -> tuple[Any, Any]:
    """``(n, 3)`` displacements in mm and rotations in degrees, in the plane of the slice unless
    ``through_plane``."""
    gen = generator_from_seed(seed)
    size = [row.translation_mm, row.translation_mm, row.rotation_deg]
    if row.through_plane:
        size += [row.translation_mm, row.rotation_deg, row.rotation_deg]
    size = torch.tensor(size)
    if row.kind == "jitter":
        pose = torch.randn(n, len(size), generator=gen) * size
    else:
        # Centred on the scan's mean pose, which the target shows.
        end = torch.randn(len(size), generator=gen) * size
        course = torch.linspace(-0.5, 0.5, n)
        if row.kind == "step":
            course = (torch.arange(n) >= torch.rand(1, generator=gen) * n).float()
            course = course - course.mean()
        pose = course[:, None] * end
    if centre is not None:
        pose = pose - pose[centre]
    x, y, about_z, *through = pose.unbind(1)
    z, about_x, about_y = through or [torch.zeros(n)] * 3
    move, turn = torch.stack([x, y, z], 1), torch.stack([about_x, about_y, about_z], 1)
    return move.double().numpy(), turn.double().numpy()


def draw_condition(
    config: Any, name: str, anatomy: str, maps: Any, gen: torch.Generator, coil_seed: int,
    *, fixed_coils: bool, kept: CoilMaps, meanwhile: Callable[[], None] | None = None,
) -> Condition:  # fmt: skip
    """The scanner ``name`` with the field errors ``gen`` draws. ``fixed_coils``: the item's scans
    differ in matrix or engine, so they share maps drawn once on the object grid. ``meanwhile``
    starts work for other cores once only the coils are left, which wait for the device."""
    preset = config.scanners[name]
    b0 = smooth_random_field(1, (1, *maps.pd.shape), generator=gen)[0, 0, 0] * preset.b0_hz_max
    low, high = preset.b1_range
    b1: Any = float(low + (high - low) * torch.rand(1, generator=gen))
    b0 = b0.to(maps.pd.device)
    if preset.b0_harmonics:
        library = part("scanners.*.b0_harmonics", "scanner_fields", ("b0_harmonics",))
        where = positions(config, maps, preset.offset_mm)
        b0 = b0 + library.b0_harmonics(where, preset.b0_harmonics, radius_mm=preset.b0_radius_mm)
    if preset.magnet is not None:
        b0 = b0 + magnet_b0(config, name, maps, coil_seed, kept)
    if preset.b1_shading:
        shape = smooth_random_field(1, (1, *maps.pd.shape), generator=gen)[0, 0, 0]
        b1 = b1 * (1 + preset.b1_shading * shape.to(maps.pd.device))
    errors = preset.errors
    scanner = twin_library()[1].ScannerCondition(
        preset.field_t or config.field_t, coil_count(config, name), coil_seed=coil_seed, b0_hz=b0,
        b1_scale=b1, snr0=preset.snr0[anatomy], snr0_field_t=preset.snr0_field_t,
        noise_crossover_t=preset.noise_crossover_t, b0_axis=preset.b0_axis,
        concomitant=preset.concomitant,
        errors=None if errors is None else _shared_errors(errors), snr_exponent=preset.snr_exponent,
    )  # fmt: skip
    if meanwhile is not None:
        meanwhile()
    if fixed_coils or preset.coils.kind != "seeded":
        coils, transmit = kept.of(scanner, config, name, maps, coil_seed)
        scanner = replace(scanner, coil_seed=None, coil_maps=coils)
        if transmit is not None:
            scanner = replace(scanner, b1_scale=b1 * transmit)
    # After the maps, which are those of coils that see nothing of each other.
    if matrices := coil_matrices(preset.coils):
        scanner = replace(
            scanner, noise_covariance=matrices.get("noise_covariance"),
            coil_coupling=matrices.get("coil_coupling"),
        )  # fmt: skip
    target = None
    if preset.target_scanner == "ideal":
        target = replace(scanner, b0_hz=0.0, b1_scale=1.0, concomitant=False)
    return Condition(
        scanner, converter(preset.digitiser), _drawn(errors, anatomy, gen), not preset.played,
        preset.offset_mm, preset.coils.kind != "seeded" or preset.coils.coil_coupling is not None, target, preset.artefacts,
        coils=preset.coils, fat=preset.fat_suppression, receive=receiver_of(preset),
        session=session_drift(preset.session_drift, gen),
    )  # fmt: skip
