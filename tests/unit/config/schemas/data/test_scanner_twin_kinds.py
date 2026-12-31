"""The table of scanner twin item kinds and options: every (kind, option) pair is taken or refused."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_fat import ScannerTwinFatPulseSchema
from spectramr.config.schemas.data.scanner_twin_kinds import (
    ITEM_KINDS,
    ITEM_OPTIONS,
    check_item_options,
    item_refusal,
)


def _coils(**knobs):
    plain = {"map_phase": "exact", "maps": "exact", "noise_covariance": None, "redraw": "run",
             "coil_coupling": None}  # fmt: skip
    return SimpleNamespace(**(plain | knobs))


def _scanner(**knobs):
    plain = {
        "errors": None,
        "digitiser": None,
        "magnet": None,
        "prescan": None,
        "artefacts": {},
        "concomitant": False,
        "target_scanner": None,
        "target_receive": "same",
        "line_pattern": "random",
        "coils": _coils(),
        "head_offset_mm": None,
        "draw": None,
        "acceleration": 1.0,
        "fat_suppression": None,
        "receive": None,
        "session_drift": None,
    }
    return {"scanners": {"a": SimpleNamespace(**(plain | knobs))}}


def _protocol(**knobs):
    plain = {
        "file": None,
        "matrix": None,
        "averages": 1,
        "averaged": False,
        "fat_suppression": 0.0,
        "ideal_spoiling": False,
        "family": "gradient_echo",
        "asl": None,
        "contrast_minutes": None,
        "selective": True,
        "view_order": "radial",
        "acquired_lines": None,
        "echo_shift": 0.0,
        "target_averages": None,
        "draw": None,
        "pulses": None,
        "sequence": {},
        "image": 0,
        "max_grad_mt_m": None,
        "max_slew_t_m_s": None,
        "pulse_ms": None,
        "rf_spoil_deg": None,
    }
    return {"protocols": {"p": SimpleNamespace(**(plain | knobs))}}


def _errors(eddy=False, drifts=False, terms=True, scale=(0.0, 0.0, 0.0), motion=None):
    """``errors`` of a scanner, with ``line_terms`` of an eddy current or a drift."""
    row = SimpleNamespace(eddy=eddy, drifts=drifts) if terms else None
    return _scanner(
        errors=SimpleNamespace(line_terms=row, motion=motion, gradient_scale_error=scale)
    )


def _generator(name):
    return {"generators": {"brain/tumour": [SimpleNamespace(name=name)]}}


#: What turns each option on; None: read outside ``data.scanner_twin``.
SWITCH = {
    "physiology": {"physiology": object()},
    "susceptibility": {"susceptibility": True},
    "susceptibility_dephasing": {"susceptibility_dephasing": True},
    "blood_flow": {"blood_flow": object()},
    "spin_physics": {"spin_physics": SimpleNamespace(follow_motion=False)},
    "ivim": {"ivim": object()},
    "diffusion_tensor": {"diffusion_tensor": True},
    "asl": _protocol(asl="label"),
    "contrast_minutes": _protocol(contrast_minutes=2.0),
    "target_protocol": {"target_protocol": "after"},
    "target_scan": {"target_scan": object()},
    "contrast_sets": {"contrast_sets": object()},
    "errors": _errors(terms=False),
    "gradient_scale_error": _errors(terms=False, scale=(0.01, 0.0, 0.0)),
    "receive": _scanner(receive=object()),
    "session_drift": _scanner(session_drift=object()),
    "pulses": _protocol(pulses=object()),
    "sequence_limits": {"sequence_limits": object()},
    "fat_spectrum": {"fat_spectrum": True},
    "geometry_check": {"geometry_check": object()},
    "scan_record": {"scan_record": True},
    "sequence": _protocol(sequence={"partial_fourier": 0.75}),
    "image": _protocol(image=1),
    "further_family": _protocol(family="mprage"),
    "magnet": _scanner(magnet=object()),
    "prescan": _scanner(prescan=object()),
    "line_terms": _errors(eddy=True),
    "field_drift": _errors(drifts=True),
    "through_plane": _errors(terms=False, motion=SimpleNamespace(through_plane=True)),
    "digitiser": _scanner(digitiser=object()),
    "artefacts": _scanner(artefacts={"spike": 1.0}),
    "concomitant": _scanner(concomitant=True),
    "acceleration": _scanner(acceleration=4.0),
    "target_scanner": _scanner(target_scanner="ideal"),
    "file": _protocol(file="a.seq"),
    "noncartesian": _protocol(family="radial"),
    "target_receive": _scanner(target_receive="uniform"),
    "hidden_lesions": {"hidden_lesions": "report"},
    "matrix": _protocol(matrix=64),
    "fat_suppression": _protocol(fat_suppression=1.0),
    "fat_pulse": _protocol(fat_suppression=ScannerTwinFatPulseSchema()),
    "patient_field": {"patient_field": "tissue"},
    "scanner_fat_suppression": _scanner(fat_suppression=0.0),
    "averages": _protocol(averages=2, averaged=True),
    "ideal_spoiling": _protocol(ideal_spoiling=True),
    "family": _protocol(family="spin_echo"),
    "sequence_shape": _protocol(max_slew_t_m_s=60.0),
    "nonselective": _protocol(selective=False),
    "view_order": _protocol(view_order="linear"),
    "phase_encode_axis": {"phase_encode_axis": -1},
    "line_pattern": _scanner(line_pattern="equispaced"),
    "head_offset_mm": _scanner(head_offset_mm={"y": (0.0, 1.0)}),
    "map_phase": _scanner(coils=_coils(map_phase="first_coil")),
    "maps": _scanner(coils=_coils(maps="espirit")),
    "coil_coupling": _scanner(coils=_coils(coil_coupling=[])),
    "noise_covariance": _scanner(coils=_coils(noise_covariance=[])),
    "scanner_draw": _scanner(draw=object()),
    "protocol_draw": _protocol(draw=SimpleNamespace(averages=None)),
    "coil_redraw": _scanner(coils=_coils(redraw="item")),
    "patients_draw": {"patients_draw": object()},
    "rodent": {"rodent": object()},
    "tissue_cv": {"tissue_cv": 0.1},
    "head_height_cv": {"head_height_cv": 0.05},
    "patient_options": {"patient_options": object()},
    "connected_body": {"connected_body": object()},
    "magnetic_tissue": {"magnetic_tissue": SimpleNamespace(bleeds={})},
    "bleeds": {"magnetic_tissue": SimpleNamespace(bleeds={"brain": object()})},
    "published_values": {"published_values": ["tissue"]},
    "fibres": {"fibres": object()},
    "implants": {"implants": {"brain/healthy": object()}},
    "labelled": {"labelled": object()},
    "head": {"head": object()},
    "r2_prime": {"r2_prime": {}},
    "r2_prime_named": {"r2_prime": "assumed"},
    "inserted_lesions": {"inserted_lesions": {"brain/healthy": object()}},
    "several_diseases": {"patients": ["brain/tumour+multiple_sclerosis"]},
    "acquired_lines": _protocol(acquired_lines=49),
    "echo_shift": _protocol(echo_shift=1.0),
    "target_averages": _protocol(target_averages=2),
    "play_sum_shared": {"play_sum": "shared"},
    "kspace_output": None,
    "scan": {"scan": object()},
    "measured": {"measured": object()},
    "measured_stage": {"patients": ["brain/measured/tumour"]},
    "grown_generator": _generator("fisher_kpp"),
    "learned_generator": _generator("learned"),
    "heart_function": {"heart_function": {"heart": object()}},
}


def _config(item, on):
    off = {
        "item": item,
        "play_sum": None,
        "patients": ["brain/healthy"],
        "physiology": None,
        "susceptibility": False,
        "susceptibility_dephasing": False,
        "patient_field": None,
        "blood_flow": None,
        "spin_physics": None,
        "ivim": None,
        "diffusion_tensor": False,
        "target_protocol": None,
        "target_scan": None,
        "patients_draw": None,
        "rodent": None,
        "tissue_cv": None,
        "head_height_cv": None,
        "patient_options": None,
        "connected_body": None,
        "magnetic_tissue": None,
        "published_values": None,
        "fibres": None,
        "implants": {},
        "labelled": None,
        "head": None,
        "contrast_sets": None,
        "measured": None,
        "scan": None,
        "sequence_limits": None,
        "fat_spectrum": False,
        "geometry_check": None,
        "scan_record": False,
        "phase_encode_axis": -2,
        "hidden_lesions": "refuse",
        "generators": {},
        "heart_function": {},
        "inserted_lesions": {},
        "r2_prime": None,
        **_scanner(),
        **_protocol(),
        **{row.block: object() if kind == item else None for kind, row in ITEM_KINDS.items() if row.block},
    }  # fmt: skip
    return SimpleNamespace(**(off | on))


def test_every_option_has_a_switch_and_the_plain_config_of_every_kind_passes():
    assert set(SWITCH) == set(ITEM_OPTIONS)
    for item in ITEM_KINDS:
        check_item_options(_config(item, {}))


@pytest.mark.parametrize("item", list(ITEM_KINDS))
@pytest.mark.parametrize("option", list(ITEM_OPTIONS))
def test_each_kind_takes_or_refuses_each_option(item, option):
    taken = item in ITEM_OPTIONS[option].kinds
    if SWITCH[option] is None:
        message = item_refusal(option, ["data.domain.output"], item)
        assert (message is None) == taken
        assert taken or str(message).endswith(f"not by {item}")
        return
    config = _config(item, SWITCH[option])
    if taken:
        check_item_options(config)
        return
    # A second option the switch turns on may be named first (a learned generator is grown).
    with pytest.raises(ValueError, match=rf"is read by item: .*, not by {item}( \(.*\))?$"):
        check_item_options(config)
    assert item_refusal(option, cast(Any, ITEM_OPTIONS[option].used)(config), item)


@pytest.mark.parametrize("item", list(ITEM_KINDS))
def test_a_block_is_declared_with_its_kind_alone(item):
    for kind, row in ITEM_KINDS.items():
        if row.block:
            wrong = _config(item, {row.block: None if kind == item else object()})
            with pytest.raises(ValueError, match=f"{row.block} is read by item: {kind}: declare"):
                check_item_options(wrong)


def test_the_schema_reads_the_table():
    assert ScannerTwinConfigSchema.model_json_schema()["properties"]["item"]["enum"] == list(
        ITEM_KINDS
    )
    with pytest.raises(ValueError, match="matrix is read by item: scan, session, course, stack"):
        ScannerTwinConfigSchema(
            item="volume",
            volume={},
            patients=["brain/healthy"],
            protocols={"p": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 9,
                             "matrix": 64}},
            protocol_of={"brain": ["p"]},
        )  # fmt: skip


def test_what_the_kinds_say_of_themselves():
    def those(field):
        return {kind for kind, row in ITEM_KINDS.items() if getattr(row, field)}

    assert those("slab") == {"stack", "volume", "series"}
    assert set(ITEM_KINDS) - those("visibility") == {
        "volume",
        "phase_contrast",
        "series",
        "saturation",
        "cine",
        "tracer",
        "quantity",
    }
    assert those("drops_corrects") == {"series"}


def test_ideal_spoiling_is_read_by_a_phase_contrast_scan_and_not_by_a_series():
    used = ["scanner_twin.protocols.p.ideal_spoiling"]
    assert item_refusal("ideal_spoiling", used, "phase_contrast") is None
    assert "not by series" in str(item_refusal("ideal_spoiling", used, "series"))
