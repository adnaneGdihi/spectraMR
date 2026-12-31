"""What a model is fed: its arm's declared data contract on the scanner twin's simulated scans.

A simulator arm keeps its whole ``data`` block; an M4Raw arm keeps its domain, coil count,
intensity scale and phase-encode axis. Anything else is refused by name. The twin route's own
rules (:func:`require_twin_served`) then refuse whatever it would not apply.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.mixed import real_data_config
from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_heldout import trained_config
from spectramr.config.schemas.physics import SCANNER_PRESET_FIELD_STRENGTH_T
from spectramr.config.schemas.stress_test import StressSpecSchema
from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking
from spectramr.data.plane_spec.coil_plan import coil_plan_of
from spectramr.data.rep_mask_patterns import CARTESIAN_1D, EQUISPACED
from spectramr.pipelines.stress_conditions import merged
from spectramr.pipelines.stress_items import item_refused, unread_of, with_target_of

__all__ = ["StressRefusedError", "derived_block", "seen", "trained_on"]

_REAL_ROUTE = "m4raw"
_REAL_MASK = "complementary_rep_masking"
#: The mask's line patterns by the names ``data.scanner_twin.scanners.*.line_pattern`` uses.
_LINE_PATTERNS = {CARTESIAN_1D: "random", EQUISPACED: "equispaced"}


class StressRefusedError(ValueError):
    """The simulator cannot feed this arm what its config declares."""


def _refuse(arm: Any, why: str) -> StressRefusedError:
    name = getattr(getattr(arm, "metadata", None), "name", None) or arm.model.model_type
    return StressRefusedError(f"stress-test refuses {name!r} ({arm.model.model_type}): {why}")


def _value(x: Any) -> str:
    return str(getattr(x, "value", x))


def _check_real(arm: Any) -> None:
    data = arm.data
    domain = _value(arm.training.input_domain)
    patch = data.sampling.patch_size
    kwargs = arm.model.model_kwargs or {}
    coils = coil_plan_of(data)
    wrong = {
        f"its input domain is {domain!r}; the M4Raw route and the simulator serve an M4Raw arm "
        "coil k-space only": domain != "kspace",
        "data.coils.processing_mode compresses or combines the coils": (
            coils is not None and coils.mode != "none"
        ),
        "data.coils.whitening whitens the coils": data.coils.whitening.enabled,
        "data.multi_contrast conditions on a contrast id the simulator does not give": (
            data.multi_contrast is not None and data.multi_contrast.enabled
        ),
        "model.model_kwargs.reference_channels needs a reference scan": bool(
            kwargs.get("reference_channels")
        ),
        f"data.sampling.patch_size {patch} is not a square slice": (
            not isinstance(patch, (list, tuple)) or patch[0] != patch[1]
        ),
        "data.domain.target_channels is not two channels per coil of at least two coils": (
            (data.domain.target_channels or 0) % 2 or (data.domain.target_channels or 0) < 4
        ),
    }
    transforms = [t.name for t in (data.processing.transforms or []) if t.name != _REAL_MASK]
    wrong[f"data.processing.transforms {transforms} are not applied by the simulator"] = transforms
    if why := next((k for k, bad in wrong.items() if bad), None):
        raise _refuse(arm, why)


def derived_block(
    arm: Any, spec: StressSpecSchema, change: dict[str, Any], measured: Any = None
) -> dict[str, Any]:
    """The ``data`` block of one condition for ``arm`` (validated settings), as a declared dict.

    ``measured`` is the validated config of ``spec.measured_scan``.
    """
    level, change = change, merged(spec.nominal.model_dump(), change)
    route = _value(arm.data.dataset_type)
    if route == "scanner_twin":
        if (why := item_refused(arm)) is not None:
            raise _refuse(arm, why)
        if measured is not None:
            raise _refuse(arm, "measured_scan is for a measured-data arm; this arm has its own")
        if drawn := drawn_values(arm.data.scanner_twin):
            raise _refuse(arm, f"it draws per item, and stress-test sets its conditions: {drawn}")
        base = arm.data.scanner_twin.model_dump(mode="json", exclude_unset=True)
        preset = next(iter(trained_config(arm.data.scanner_twin).scanners.values()))
        scanner = preset.model_dump(mode="json", exclude_unset=True)
        protocols = {
            k: v.model_dump(mode="json", exclude_unset=True)
            for k, v in arm.data.scanner_twin.protocols.items()
        }
        patients = spec.patients or list(arm.data.scanner_twin.patients)
        protocol_of = dict(base.get("protocol_of") or arm.data.scanner_twin.protocol_of)
    elif route == _REAL_ROUTE:
        _check_real(arm)
        ref = _measured(arm, measured)
        if spec.patients is None or not (change["protocols"] or ref["protocols"]):
            raise _refuse(
                arm,
                "a measured-data arm needs patients, and nominal.protocols or measured_scan, "
                "in the file",
            )
        base = ref["base"] | {
            "matrix": arm.data.sampling.patch_size[0],
            "n_coils": arm.data.domain.target_channels // 2,
        }
        base["phase_encode_axis"] = arm.data.acquisition.phase_encode_axis
        scanner = merged(ref["scanner"], _arm_scan(arm))
        if scanner["coils"].get("maps") == "espirit" and arm.data.coil_maps_acs_size:
            scanner["coils"]["maps_acs_lines"] = arm.data.coil_maps_acs_size
        protocols, patients = ref["protocols"], spec.patients
        names = list(change["protocols"] or protocols)
        contrasts = [c.lower() for c in arm.data.pairing.contrasts or []]
        if contrasts and (
            other := [n for n in names if not n.lower().startswith(tuple(contrasts))]
        ):
            raise _refuse(arm, f"protocols {other} name none of data.pairing.contrasts {contrasts}")
        protocol_of = {p.split("/")[0]: names for p in patients}
    else:
        raise _refuse(
            arm, f"the simulator feeds scanner_twin and {_REAL_ROUTE} arms, not {route!r}"
        )

    if route != _REAL_ROUTE and (unknown := sorted(set(change["protocols"]) - set(protocols))):
        raise ValueError(f"stress-test: protocols {unknown} are not protocols of the arm")
    scanner = merged(scanner, change["scanner"])
    protocols = merged(protocols, change["protocols"])
    anatomies = {p.split("/")[0] for p in patients}
    protocol_of = {a: names for a, names in protocol_of.items() if a in anatomies}
    used = {n for names in protocol_of.values() for n in names}
    for what, part in (("nominal", spec.nominal.model_dump()), ("a level", level)):
        if unread := unread_of(part, anatomies, used):
            raise _refuse(
                arm, f"{what} sets {unread}, and the arm scans {sorted(anatomies)} by {sorted(used)}"
            )
    twin = base | {
        "field_t": scanner.get("field_t") or base.get("field_t", 3.0),
        "patients": patients,
        "protocol_of": protocol_of,
        "protocols": {k: v for k, v in protocols.items() if k in used},
        "scanners": {"stress": scanner},
        "heldout_scanners": [],
        "train_patients": 1,
        "probe_patients": 1,
        "heldout_patients": spec.heldout_patients,
        "epoch_items": 1,
    }
    twin = with_target_of(arm.data.scanner_twin if route != _REAL_ROUTE else None, twin)
    if spec.fov_mm:
        twin["fov_mm"] = spec.fov_mm
    return _data_block(arm, route, twin)


def _measured(arm: Any, measured: Any) -> dict[str, Any]:
    """The twin fields, scanner preset and protocols that the ``measured_scan`` arm states."""
    if measured is None:
        return {"base": {}, "scanner": {}, "protocols": {}}
    if (twin := measured.data.scanner_twin) is None:
        raise _refuse(arm, "measured_scan names an arm without data.scanner_twin")
    if drawn := drawn_values(twin):
        raise _refuse(arm, f"measured_scan states one scanner, and its arm draws {drawn}")
    stated = twin.model_dump(mode="json", exclude_unset=True)
    preset = next(iter(trained_config(twin).scanners.values()))
    return {
        "base": {k: stated[k] for k in ("field_t", "fov_mm", "scan_sum") if k in stated},
        "scanner": preset.model_dump(mode="json", exclude_unset=True),
        "protocols": {
            k: v.model_dump(mode="json", exclude_unset=True) for k, v in twin.protocols.items()
        },
    }


def _sampled(arm: Any, data: Any) -> tuple[float, float, str] | None:
    """``(acceleration, center_fraction, line_pattern)`` of ``data``'s mask; None without a mask.

    The transform's own defaults apply, under the simulator's names of its two line patterns.
    """
    mask = next((t for t in data.processing.transforms or [] if t.name == _REAL_MASK), None)
    if mask is None:
        return None
    made = ComplementaryRepMasking(**dict(mask.kwargs or {}))
    lines = _LINE_PATTERNS.get(made.pattern) if isinstance(made.pattern, str) else None
    if lines is None:
        raise _refuse(
            arm, f"its mask pattern {made.pattern!r} is not one of the simulator's line patterns"
        )
    return made.acceleration, made.center_fraction, lines


def _arm_scan(arm: Any) -> dict[str, Any]:
    """The preset fields an M4Raw arm declares: its line sampling and maps estimated from a scan."""
    found: dict[str, Any] = {"coils": {"map_phase": "first_coil"}}
    if (sampled := _sampled(arm, arm.data)) is not None:
        found |= dict(
            zip(("acceleration", "center_fraction", "line_pattern"), sampled, strict=True)
        )
    return found


def _data_block(arm: Any, route: str, twin: dict[str, Any]) -> dict[str, Any]:
    data = arm.data
    block: dict[str, Any] = {
        "dataset_type": "scanner_twin",
        "loader": {"batch_size": 1, "num_workers": 0},
        "domain": data.domain.model_dump(mode="json", exclude_unset=True),
        "processing": data.processing.model_dump(mode="json", exclude_unset=True),
        "scanner_twin": twin,
    }
    block["processing"].pop("transforms", None)
    if twin.get("item") == "phase_contrast":  # the encoding the simulator and the model share
        block["phase_contrast"] = data.phase_contrast.model_dump(mode="json", exclude_unset=True)
    if data.acquisition is not None and data.acquisition.phase_encode_axis is not None:
        axis = data.acquisition.phase_encode_axis
        lines = {
            n: p.get("acquired_lines") or p.get("matrix") or twin.get("matrix", 128)
            for n, p in twin["protocols"].items()
        }
        block["acquisition"] = {"phase_encode_axis": axis, "acquired_pe_lines": lines}
    if route == _REAL_ROUTE:
        block["processing"]["enable_image_normalization"] = False
        block["domain"]["output"] = "kspace"  # the M4Raw route serves coil k-space, declared or not
    return block


def trained_on(arm: Any) -> dict[str, Any]:
    """The fields, scanners, protocols and sampling the arm's config says it trained on."""
    if _value(arm.data.dataset_type) == "scanner_twin":
        twin = trained_config(arm.data.scanner_twin)
        rows = list(twin.scanners.values())
        real = arm.data.mixed
        return {
            "fields": {r.field_t or twin.field_t for r in rows}
            | ({SCANNER_PRESET_FIELD_STRENGTH_T["m4raw_0.3T"]} if real is not None else set()),
            "scanners": [r.model_dump(mode="json") for r in rows],
            "protocols": {k: v.model_dump(mode="json") for k, v in twin.protocols.items()},
            "sampling": {(r.acceleration, r.center_fraction, r.line_pattern) for r in rows}
            | (set() if real is None else {_sampled(arm, real_data_config(arm.data))} - {None}),
        }
    return {
        "fields": {SCANNER_PRESET_FIELD_STRENGTH_T["m4raw_0.3T"]},
        "scanners": [],
        "protocols": {},
        "sampling": {_sampled(arm, arm.data)} - {None},
    }


def seen(trained: dict[str, Any], twin: Any) -> dict[str, bool]:
    """Whether the arm trained on each property of a condition's validated ``scanner_twin`` block."""
    row = twin.scanners["stress"]
    dumped = row.model_dump(mode="json")
    errors = (
        "errors", "artefacts", "concomitant", "digitiser", "b0_harmonics", "b1_shading",
        "b0_hz_max", "b1_range", "receive", "session_drift",
    )  # fmt: skip

    def noise(scanner: dict[str, Any]) -> tuple[Any, ...]:
        return (scanner["snr0"], scanner["snr0_field_t"])

    return {
        "seen_field": (row.field_t or twin.field_t) in trained["fields"],
        "seen_scanner": dumped in trained["scanners"],
        "seen_noise": any(
            all(noise(t)[0].get(a) == v for a, v in noise(dumped)[0].items())
            and noise(t)[1] == noise(dumped)[1]
            for t in trained["scanners"]
        ),
        "seen_error": any(all(t[k] == dumped[k] for k in errors) for t in trained["scanners"]),
        "seen_sequence": all(
            trained["protocols"].get(k) == v.model_dump(mode="json")
            for k, v in twin.protocols.items()
        ),
        "seen_sampling": (
            (row.acceleration, row.center_fraction, row.line_pattern) in trained["sampling"]
        ),
    }
