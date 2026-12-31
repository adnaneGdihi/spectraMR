"""The ``series`` item: a functional (BOLD) run of one patient, and the same run without what
``corrects`` names. ``spectramr_io.functional_series`` makes both. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_functional import volume_s
from spectramr.config.schemas.data.scanner_twin_grid import fov_of
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import magnetic_field
from spectramr.config.schemas.data.scanner_twin_patient_field import series_field, tissue_moves
from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_body import prepared
from spectramr.data.plane.datasets._scanner_twin_carried import total_b0, without_b0
from spectramr.data.plane.datasets._scanner_twin_conditions import input_errors
from spectramr.data.plane.datasets._scanner_twin_eeg import eeg_keys
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from spectramr.data.plane.datasets._scanner_twin_run import (
    activation_of,
    amplitudes_of,
    drained_by,
    nuisance_of,
    paradigm_of,
    runs_of,
)
from spectramr.data.plane.datasets._scanner_twin_targets import pooled

__all__ = ["REMOVABLE", "SeriesScanner", "echo_spacing", "series_item", "without_errors"]

_KNOB = "item: series"


class SeriesScanner(TwinScanner):
    """A protocol is the sequence of one slice, repeated over the slices and volumes."""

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
        return replace(maps, slice_mm=self.config.functional.slice_mm)


def echo_spacing(sequence: Any) -> tuple[float, float]:
    """``(seconds between neighbouring rows of k-space, polarity)`` of the played ``sequence``: 0 s
    where every line has its own excitation. Polarity is that of the sampling displacement
    ``apply_epi_distortion`` takes, so -1 for a train that reads ky upwards."""
    events = sequence.timeline()
    first, last = events[0], events[-1]
    times = [float(e.sample_times_s.mean() - e.t_excitation_s) for e in (first, last)]
    span = (times[1] - times[0]) / (len(events) - 1)
    upwards = float(last.k[:, 1].mean()) > float(first.k[:, 1].mean())
    return (span if abs(span) > 1e-9 else 0.0), (-1.0 if upwards else 1.0)


#: An error of the scanner, as ``corrects`` names it, to the values of a condition without it.
_FIELDS: dict[str, dict[str, Any]] = {
    "b0": {"b0_hz": 0.0},
    "b1": {"b1_scale": 1.0},
    "concomitant": {"concomitant": False},
    "t2star": {"b0_spread_hz": None},
}
_SHAPES: dict[str, dict[str, Any]] = {
    "gradient_delay": {"gradient_delay_us": (0.0, 0.0, 0.0)},
    "eddy": {"eddy": ()},
    "gradient_nonlinearity": {"gradient_nonlinearity": None},
}
#: What :func:`without_errors` can take away.
REMOVABLE = frozenset(_FIELDS) | frozenset(_SHAPES)


#: The courses of a ``Balloon`` to their keys in the item.
_BLOOD = {
    "flow": "blood_flow",
    "volume": "blood_volume",
    "deoxyhaemoglobin": "deoxyhaemoglobin",
}


def _values(table: dict[str, dict[str, Any]], named: list[str]) -> dict[str, Any]:
    return {k: v for name in named for k, v in table.get(name, {}).items()}


def without_errors(maps: Any, scanner: Any, named: list[str]) -> tuple[Any, Any]:
    """The tissue maps and the library's condition without the errors ``named``; the off-resonance
    lies in both."""
    if "b0" in named:
        maps = without_b0(maps)
    if scanner.errors is not None:
        scanner = replace(scanner, errors=replace(scanner.errors, **_values(_SHAPES, named)))
    return maps, replace(scanner, **_values(_FIELDS, named))


def _calmed(nuisance: Any, named: list[str]) -> Any:
    """The nuisances of the target."""
    sizes: dict[str, dict[str, Any]] = {
        "drift": {"drift_percent": 0.0, "drift_hz": 0.0},
        "motion": {"motion": None},
        "physiology": {
            "respiration_r2_per_s": 0.0, "respiration_b0_hz": 0.0,
            "cardiac_r2_per_s": 0.0, "cardiac_b0_hz": 0.0, "noise": None,
        },
    }  # fmt: skip

    return replace(nuisance, **_values(sizes, named))


def _slices(
    scanner: SeriesScanner, patient_class: str, patient_seed: int, volunteer: str | None,
    preset: str, gen: torch.Generator, coil_seed: int,
) -> tuple[list[Any], Any]:  # fmt: skip
    """The tissue maps of the run's slices, and the condition with the field of each."""
    config, row = scanner.config, scanner.config.functional
    central = scanner.render(patient_class, patient_seed, volunteer, preset)
    anatomy = scanner.classes[patient_class][0]
    condition = scanner.condition(gen, central, preset, anatomy, coil_seed)
    if row.slices == 1:
        return drained_by(row, [central]), condition
    layers = render_slab(
        scanner, patient_class, patient_seed,
        slices=row.slices, slice_mm=row.slice_mm, field_t=central.field_t,
    )  # fmt: skip
    if config.susceptibility or magnetic_field(config):
        beside = [scanner.gas.beside(config, condition, central, m) for m in layers]
        carried = torch.stack([c.carried for c in beside]) if tissue_moves(config) else None
        there = [c.scanner for c in beside]
        fields = {"b0_hz": torch.stack([c.b0_hz for c in there])}
        if config.susceptibility_dephasing:
            fields["b0_spread_hz"] = torch.stack([c.b0_spread_hz for c in there], 1)
        condition = condition._replace(
            scanner=replace(condition.scanner, **fields), carried=carried
        )
    return drained_by(row, layers), condition


@register_item_kind("series", scanner=SeriesScanner)
def series_item(
    scanner: SeriesScanner, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` and ``target`` ``[T, H, W]``, phase encode along H, or ``[T, x, y, slices]``, phase
    encode along y: dim -2 in both, as ``FMRIBoldSeriesDataset`` serves a run. The true maps have the
    same trailing dims; ``docs/scanner_twin.rst`` lists every key."""
    config, anatomy = scanner.config, scanner.classes[patient_class][0]
    row, play = config.functional, config.protocols[protocol]
    gen, [(_, noise_seed, _)] = scanner.plays(anatomy, protocol, preset, item_seed)
    maps, condition = prepared(
        config, play,
        *_slices(scanner, patient_class, patient_seed, volunteer, preset, gen, coil_seed),
    )  # fmt: skip
    # Beside the draws of the scanner, whose number depends on the preset's options.
    own = generator_from_seed(noise_seed)
    run_s = row.volumes * volume_s(config, play)
    paradigm = paradigm_of(row.paradigm, run_s, own)
    site_seed, target_noise = torch.randint(0, 2**62, (2,), generator=own).tolist()
    spec = activation_of(row, paradigm, site_seed, own)
    nuisance = nuisance_of(row.nuisance, own, float(maps[0].field_t), run_s)
    library = part(_KNOB, "functional_series", ("FunctionalProtocol",))
    planar = play.family in PLANAR
    plan = library.FunctionalProtocol(
        row.volumes, matrix=(config.matrix, config.matrix), fov_mm=fov_of(config, anatomy),
        family=play.family, te_ms=play.te_ms, tr_s=play.tr_ms * 1e-3 if planar else None,
        line_tr_ms=None if planar else play.tr_ms, flip_deg=play.flip_deg,
        slice_order=row.slice_order, dwell_us=play.dwell_us,
    )  # fmt: skip
    sequence = scanner.full_sequence(anatomy, protocol, row.slice_mm)[1]
    seen = input_errors(condition, sequence, noise_seed)
    bare, ideal = without_errors(maps, seen, config.corrects)
    still = _calmed(nuisance, config.corrects)
    kw = {"method": config.play_sum or "shared", "field": series_field(config)}
    if config.r2_prime is not None:
        kw["r2_prime"] = False if config.r2_prime == "off" else config.r2_prime
    runs = runs_of(row, maps, seen, plan, spec, noise_seed=noise_seed, nuisance=nuisance, **kw)
    run = runs[0]
    quiet = None if "noise" in config.corrects else target_noise
    wanted = runs_of(row, bare, ideal, plan, spec, noise_seed=quiet, nuisance=still, **kw)

    def served(x: torch.Tensor) -> torch.Tensor:  # [..., slices, y, x]
        return x[..., 0, :, :] if row.slices == 1 else x.movedim(-3, -1).transpose(-3, -2)

    def timed(x: Any) -> torch.Tensor:  # [T, slices, ...]
        x = torch.as_tensor(x, dtype=torch.float32, device=scanner.device)
        return x[:, 0] if row.slices == 1 else x

    def on_image(values: list[torch.Tensor]) -> torch.Tensor:
        return served(torch.stack([pooled(m, v) for m, v in zip(maps, values, strict=True)], 1))

    observed = served(torch.cat([r.magnitude() for r in runs]))
    scale = HEADROOM * observed.amax()
    field = torch.as_tensor(total_b0(condition), dtype=torch.float32, device=scanner.device)
    field = field.expand(len(maps), *maps[0].pd.shape)
    spacing, polarity = echo_spacing(sequence)
    more = {"percent_change": served(torch.stack([r.percent_change for r in runs]))}
    if run.vein_fraction is not None:
        more["vein_fraction"] = served(run.vein_fraction[None])
    more |= {_BLOOD[name]: timed(course) for name, course in (run.blood or {}).items()}
    if run.correlation is not None:
        more["correlation"] = torch.as_tensor(
            run.correlation, dtype=torch.float32, device=scanner.device
        )
    more |= eeg_keys(row, plan, spec, item_seed, scanner.device)
    return more | {
        "input": observed / scale,
        "target": served(torch.cat([r.magnitude() for r in wanted])) / scale,
        "activation": served(run.activation[None].float()),
        "amplitude_per_s": served(amplitudes_of(run, spec)),
        "courses": timed(run.courses),
        "design": timed(run.design),
        "slice_times_s": timed(run.slice_times_s),
        "motion": torch.as_tensor(run.motion, dtype=torch.float32, device=scanner.device),
        "b0_shift_hz": timed(run.b0_shift_hz),
        "b0_hz": on_image(list(field)),
        "te_s": 1e-3 * scale.new_tensor(row.echo_times_ms or play.te_ms),
        "echo_spacing_s": scale.new_tensor(spacing),
        "phase_encode_polarity": scale.new_tensor(polarity),
        "lesion_mask": on_image([m.lesion for m in maps]),
        "b_values": scale.new_zeros(()),
        "scale": scale,
    }
