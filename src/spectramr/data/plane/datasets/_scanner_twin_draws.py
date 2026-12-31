"""What one item draws from the ranges of ``data.scanner_twin``: its scanner, coil geometry, sequence
timing and patient. An item sees the drawn values as a config of its own, on a view of the scanner,
so every reader of the config reads them. Each draw is a function of the item's seed (coils: of
the coil seed). All data is SIMULATED.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import MutableMapping
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_draw import drawn_values, timing_role
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_drawn_patient import (
    DrawnPatients,
    drawn_patient,
)
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import choice as _choice
from spectramr.data.plane.datasets._scanner_twin_ranges import span as _span
from spectramr.data.plane.datasets._scanner_twin_ranges import whole as _whole
from spectramr.data.plane.datasets._scanner_twin_saturation_draw import drawn_saturation
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["drawn_view", "echo_drawn", "item_record", "view_of"]

#: Decimals the drawn timing is rounded to: the sequence writer refuses values off its raster.
_DECIMALS = {"tr_ms": 1, "te_ms": 1, "ti_ms": 1, "echo_spacing_ms": 1, "flip_deg": 1, "b_value": 0}


def _units(seed: int, role: str, count: int) -> list[float]:
    return torch.rand(count, generator=generator_from_seed(derived_seed(seed, role))).tolist()


#: The fields that share the numbers of one seed, in their order: frozen, since a change moves every draw.
_ONE_SEED = (
    "field_t", "snr0_factor", "acceleration", "center_fraction", "b0_hz_max", "b0_harmonics_factor",
    "b1_shading", "offset_mm", "line_pattern", "digitiser_bits",
)  # fmt: skip
#: The ranges of what ``receive`` and ``errors`` declare.
_RECEIVER_DRAWS = (
    "coil_q", "interference_factor", "interference_shift_hz", "echo_shift_factor", "gradient_scale_factor",
)  # fmt: skip


def _scanner_units(draw: Any, seed: int, role: str) -> dict[str, float]:
    """A number for every field of ``draw``, drawn or not, so that a range moves no other draw: those of
    :data:`_ONE_SEED` from one seed, any other from a seed of its name."""
    units = dict(zip(_ONE_SEED, _units(seed, role, len(_ONE_SEED)), strict=True))
    rest = [n for n in type(draw).model_fields if n not in units and getattr(draw, n) is not None]
    return units | {n: _units(seed, f"{role}:{n}", 1)[0] for n in rest}


def _scanner_row(preset: Any, seed: int, name: str) -> tuple[Any, dict[str, Any]]:
    """``preset`` with what ``preset.draw`` draws, and the drawn values."""
    if (draw := preset.draw) is None:
        return preset, {}
    units = _scanner_units(draw, seed, f"scanner:{name}")
    out: dict[str, Any] = {}
    if (row := draw.field_t) is not None:
        u = units["field_t"]
        linear = row.scale == "linear"
        out["field_t"] = (
            _span((row.low, row.high), u)
            if linear
            else math.exp(_span((math.log(row.low), math.log(row.high)), u))
        )
    for name_ in ("center_fraction", "b0_hz_max", "b1_shading", "offset_mm"):
        if (span := getattr(draw, name_)) is not None:
            out[name_] = _span(span, units[name_])
    if draw.line_pattern is not None:
        out["line_pattern"] = _choice(draw.line_pattern, units["line_pattern"])
    if draw.acceleration is not None:
        whole = out.get("line_pattern", preset.line_pattern) == "equispaced"
        pick = _whole if whole else _span
        out["acceleration"] = float(pick(draw.acceleration, units["acceleration"]))
    record = dict(out)
    if draw.snr0_factor is not None:
        factor = record["snr0_factor"] = _span(draw.snr0_factor, units["snr0_factor"])
        out["snr0"] = {anatomy: value * factor for anatomy, value in preset.snr0.items()}
    if draw.b0_harmonics_factor is not None:
        factor = record["b0_harmonics_factor"] = _span(
            draw.b0_harmonics_factor, units["b0_harmonics_factor"]
        )
        out["b0_harmonics"] = {k: v * factor for k, v in preset.b0_harmonics.items()}
    if draw.digitiser_bits is not None:
        bits = record["digitiser_bits"] = _choice(draw.digitiser_bits, units["digitiser_bits"])
        out["digitiser"] = preset.digitiser.model_copy(update={"bits": bits})
    drawn = {
        n: _span(span, units[n])
        for n in _RECEIVER_DRAWS
        if (span := getattr(draw, n)) is not None
    }
    out |= _receiver_row(preset, drawn)
    return preset.model_copy(update=out), record | drawn


def _receiver_row(preset: Any, drawn: dict[str, float]) -> dict[str, Any]:
    """``receive`` and ``errors`` of ``preset`` with the values ``drawn``."""
    out: dict[str, Any] = {}
    receive = {}
    if (q := drawn.get("coil_q")) is not None:
        receive["band"] = preset.receive.band.model_copy(update={"coil_q": q})
    if {"interference_factor", "interference_shift_hz"} & set(drawn):
        receive["interference"] = _interference(
            preset.receive.interference, drawn.get("interference_factor", 1.0),
            drawn.get("interference_shift_hz", 0.0),
        )  # fmt: skip
    if (factor := drawn.get("echo_shift_factor")) is not None:
        echo = preset.receive.echo
        shift = tuple(factor * v for v in echo.shift)
        receive["echo"] = echo.model_copy(update={"shift": shift})
    if receive:
        out["receive"] = preset.receive.model_copy(update=receive)
    if (factor := drawn.get("gradient_scale_factor")) is not None:
        scale = tuple(factor * v for v in preset.errors.gradient_scale_error)
        out["errors"] = preset.errors.model_copy(update={"gradient_scale_error": scale})
    return out


def _interference(row: Any, factor: float, shift_hz: float) -> Any:
    """``row`` with every strength times ``factor`` and every tone moved by ``shift_hz``."""

    def louder(source: Any, tone: str | None = None) -> Any:
        if source is None:
            return None
        moved = {} if tone is None else {tone: getattr(source, tone) + shift_hz}
        return source.model_copy(update={"strength": factor * source.strength, **moved})

    lines = [louder(line, "frequency_hz") for line in row.lines]
    return row.model_copy(
        update={
            "lines": lines,
            "mains": louder(row.mains, "centre_hz"),
            "spikes": louder(row.spikes),
        }
    )


def _coil_row(preset: Any, field_t: float, coil_seed: int | None) -> tuple[Any, dict[str, Any]]:
    """``preset`` with the coils of this item: the kind its field allows, and drawn geometry."""
    coils, record = preset.coils, {}
    if (high := coils.high_field_kind) is not None and coils.kind != "seeded":
        limit = part("scanners.*.coils", "scanner_fields", ("MAX_FIELD_T",)).MAX_FIELD_T
        if field_t > limit:
            coils = coils.model_copy(update={"kind": high})
            record["kind"] = high
    if coils.redraw != "run" and coil_seed is not None:
        record["coil_seed"] = coil_seed
        if (vary := coils.vary) is not None and coils.kind in ("loop_ring", "solenoid"):
            units = _units(coil_seed, "geometry", 7)
            drawn: dict[str, Any] = {}
            if vary.turn_deg is not None:
                drawn["turn_deg"] = _span(vary.turn_deg, units[0])
            if vary.shift_mm is not None:
                reach = (-vary.shift_mm, vary.shift_mm)
                drawn["shift_mm"] = tuple(_span(reach, u) for u in units[1:4])
            for u, name in zip(
                units[4:], ("radius_mm", "loop_radius_mm", "length_mm"), strict=True
            ):
                if (span := getattr(vary, name)) is not None:
                    drawn[name] = _span(span, u)
            coils = coils.model_copy(update=drawn)
            record |= drawn
    if coils is preset.coils:
        return preset, record
    return preset.model_copy(update={"coils": coils}), record


def echo_drawn(row: Any, values: dict[str, Any], pick: Any) -> dict[str, Any]:
    """``values`` with the echo time of an echo train on one of its echoes: ``pick`` takes a whole
    echo from ``(first, last)`` of the drawn range; without that range the nominal echo is kept."""
    if row.family != "fast_spin_echo" or not {"te_ms", "echo_spacing_ms"} & set(values):
        return values
    spacing = values.get("echo_spacing_ms", row.echo_spacing_ms)
    span = row.draw.te_ms
    if span is None:
        echo = round(row.te_ms / row.echo_spacing_ms)
    else:
        echo = pick((span[0] / spacing - 1e-6, span[1] / spacing + 1e-6))
    return values | {"te_ms": round(echo * spacing, _DECIMALS["te_ms"])}


def _protocol_row(protocol: Any, seed: int, role: str) -> tuple[Any, dict[str, Any]]:
    draw = protocol.draw
    fields = list(type(draw).model_fields)
    units = dict(zip(fields, _units(seed, f"protocol:{role}", len(fields)), strict=True))
    out: dict[str, Any] = {}
    for key in fields:
        if (span := getattr(draw, key)) is None:
            continue
        if key == "averages":
            out[key] = _whole(span, units[key])
        else:
            value = round(_span(span, units[key]), _DECIMALS[key])
            out[key] = min(max(value, span[0]), span[1])
    out = echo_drawn(protocol, out, lambda span: _whole(span, units["te_ms"]))
    return protocol.model_copy(update=out), out


class _Split(MutableMapping):
    """The kept sequences of a view: those of a drawn protocol are its own, the rest are shared."""

    def __init__(self, shared: Any, drawn: set[str]) -> None:
        self.shared, self.own, self.drawn = shared, {}, drawn

    def _of(self, key: tuple) -> Any:
        return self.own if key[1] in self.drawn else self.shared

    def __getitem__(self, key: tuple) -> Any:
        return self._of(key)[key]

    def __setitem__(self, key: tuple, value: Any) -> None:
        self._of(key)[key] = value

    def __delitem__(self, key: tuple) -> None:
        del self._of(key)[key]

    def __iter__(self) -> Any:
        return itertools.chain(self.shared, self.own)

    def __len__(self) -> int:
        return len(self.shared) + len(self.own)


def view_of(scanner: Any, scanners: dict, protocols: dict, **own: Any) -> Any:
    """``scanner`` with a config of these rows and ``own`` fields; its sequences of them are kept apart."""
    view = object.__new__(type(scanner))  # not copy.copy: that resets what is kept
    view.__dict__.update(scanner.__dict__)
    config = scanner.config
    view.config = config.model_copy(
        update={"scanners": config.scanners | scanners, "protocols": config.protocols | protocols}
        | own
    )
    drawn = set(protocols)
    view._full, view._codes = _Split(scanner._full, drawn), _Split(scanner._codes, drawn)
    view.weightings = _Split(scanner.__dict__.setdefault("weightings", {}), drawn)
    view.ahead = {}
    return view


def drawn_view(
    scanner: Any, patient_class: str, preset: str, item_seed: int, coil_seed: int | None = None,
    patient_seed: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``(view of scanner, what was drawn)`` for one item; ``scanner`` itself where nothing differs.
    Without ``coil_seed`` the coils are not drawn: lines and sequences do not read them. ``patient_seed``
    is read by ``patients_draw.through_lesion``."""
    config = scanner.config
    row = scanner.classes[patient_class]
    record: dict[str, Any] = {}
    changed, record["scanner"] = _scanner_row(config.scanners[preset], item_seed, preset)
    changed, record["coils"] = _coil_row(changed, changed.field_t or config.field_t, coil_seed)
    scanners = {} if changed is config.scanners[preset] else {preset: changed}
    protocols, record["protocols"] = {}, {}
    for name in config.protocol_of[row[0]]:
        if config.protocols[name].draw is not None:
            protocols[name], record["protocols"][name] = _protocol_row(
                config.protocols[name], item_seed, timing_role(config, name)
            )
    record["patient"] = drawn_patient(config, patient_class, row, item_seed, patient_seed)
    own, values = drawn_saturation(config.saturation, item_seed)
    record |= values
    if not (scanners or protocols or record["patient"] or own):
        return scanner, record
    view = view_of(scanner, scanners, protocols, **own)
    if record["patient"]:
        patients = DrawnPatients(record["patient"])
        view.patient_library = lambda: patients
    return view, record


def item_record(config: Any, record: dict[str, Any]) -> dict[str, str]:
    """The item's metadata entry: the drawn values as JSON, so that the items of a batch carry one
    key whatever their scanners draw. Nothing when the config draws nothing."""
    return {"drawn": json.dumps(record, sort_keys=True)} if drawn_values(config) else {}
