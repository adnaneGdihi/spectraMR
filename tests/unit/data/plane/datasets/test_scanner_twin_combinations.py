"""Ranges, tissue spread and several diseases beside rectangular grids, coil counts, contrast sets,
item_mix and correction tasks: served together, or refused by name. SIMULATED."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_task import degradations
from spectramr.data.plane.datasets import _scanner_twin_coil_maps as coil_maps
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SCANNER = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "center_fraction": 0.2}
DRAW = {"snr0_factor": (0.5, 2.0), "acceleration": (1.0, 3.0), "b0_hz_max": (10.0, 40.0)}
TIMING = {"tr_ms": (400.0, 700.0), "te_ms": (12.0, 30.0)}
RING = {"kind": "loop_ring", "redraw": "item", "vary": {"turn_deg": (0, 90), "shift_mm": 5.0}}


def _config(scanner=None, protocol=None, names=("p",), patients=("brain/healthy",), **knobs):
    block = {
        "matrix": 32,
        "scanners": {"a": SCANNER | (scanner or {})},
        "patients": list(patients),
        "protocols": {n: {"tr_ms": 500, "te_ms": 20} | (protocol or {}) for n in names},
        "protocol_of": {"brain": list(names)},
    }
    return ScannerTwinConfigSchema.model_validate(block | knobs)


def _item(config, preset="a", item_seed=5, protocol="p"):
    return TwinScanner(config, serves_kspace=False).build(
        protocol, preset=preset, patient_class=config.patients[0], patient_seed=3,
        item_seed=item_seed, coil_seed=item_seed,
    )  # fmt: skip


def test_a_rectangular_grid_takes_every_range_and_a_wider_spread():
    config = _config(
        {"draw": DRAW, "coils": RING, "field_t": 1.5}, {"draw": TIMING},
        patients=("brain/stroke/acute+tumour",), matrix=(48, 32), fov_mm={"brain": (240, 200)},
        patients_draw={"slice_z_mm": (-5, 5), "severity": (0.5, 1)}, tissue_cv=0.1,
    )  # fmt: skip
    a, b = _item(config), _item(config, item_seed=6)
    assert a["target"].shape[-2:] == a["lesion_mask"].shape[-2:] == (48, 32)
    assert not torch.equal(a["sensitivity_complex"], b["sensitivity_complex"])
    drawn = json.loads(a["metadata"]["drawn"])
    assert drawn["patient"].keys() == {"slice_z_mm", "severity"} and drawn["protocols"]["p"]


@pytest.mark.parametrize("coils", [RING, {"redraw": "item"}])
def test_a_scanner_of_fewer_coils_redraws_its_own_and_pads_the_rest(coils):
    scanner = SCANNER | {"n_coils": 2, "field_t": 1.5, "coils": coils, "draw": DRAW}
    config = _config(n_coils=4, scanners={"a": scanner, "b": SCANNER})
    a, b = _item(config), _item(config, item_seed=6)
    maps = a["sensitivity_complex"]
    assert maps.shape == _item(config, "b")["sensitivity_complex"].shape
    assert maps[..., :2, :, :].abs().sum() > 0 and not maps[..., 2:, :, :].any()
    assert not torch.equal(maps, b["sensitivity_complex"])
    assert a["metadata"]["n_coils"] == 2 and "drawn" in a["metadata"]


def test_an_absent_contrast_states_the_timing_its_item_drew():
    names = ("p", "q", "r")
    config = _config(
        protocol={"draw": TIMING}, names=names, item="session", contrast_sets={"count": (1, 1)}
    )
    item = _item(config, protocol="session")
    drawn = json.loads(item["metadata"]["drawn"])["protocols"]
    assert item["contrast_present"].sum() == 1
    for name, row in zip(names, item["acquisition_params"], strict=True):
        assert float(row["TE_ms"]) == pytest.approx(drawn[name]["te_ms"])
        assert float(row["TR_ms"]) == pytest.approx(drawn[name]["tr_ms"])


def test_mixed_stacks_and_sessions_draw_scanner_and_timing_but_not_the_patient():
    knobs = {"names": ("p", "q"), "item": "stack", "neighbor_slices": 1}
    config = _config(
        {"draw": DRAW}, {"draw": TIMING}, item_mix={"session": 0.5}, tissue_cv=0.1, **knobs
    )
    for kind in (config, config.model_copy(update={"item": "session", "neighbor_slices": None})):
        scanner = TwinScanner.for_item(kind, serves_kspace=False)
        item = scanner.build(
            kind.item, preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=5,
            coil_seed=1,
        )  # fmt: skip
        assert json.loads(item["metadata"]["drawn"])["protocols"].keys() == {"p", "q"}
    with pytest.raises(ValueError, match="patients_draw is read by item: scan, session"):
        _config(patients_draw={"slice_z_mm": (-5, 5)}, **knobs)


CLEAN = {"acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1, 1), "target_scanner": "ideal"}
QUIET = {"target_averages": 1}


def test_a_drawn_error_is_a_task_like_a_fixed_one():
    drawn = {"draw": {"b0_hz_max": (0, 40), "acceleration": (1, 3)}}
    config = _config(CLEAN | drawn, QUIET, corrects=["b0", "undersampling"])
    found = degradations(config, config.scanners["a"])
    assert found["input_only"] == ["b0", "undersampling"]
    assert _item(config)["error_b0_hz"].abs().max() > 0


@pytest.mark.parametrize(
    ("scanner", "protocol", "message"),
    [
        ({"draw": {"b0_hz_max": (0, 40)}}, QUIET, "'b0'"),
        ({"draw": {"b1_shading": (0, 0.2)}}, QUIET, "'b1'"),
        ({}, QUIET | {"draw": {"averages": (1, 4)}}, "'noise'"),
        (
            {"field_t": 1.0, "draw": {"field_t": {"low": 0.5, "high": 3.0}},
             "coils": {"kind": "loop_ring", "high_field_kind": "dielectric"}},
            QUIET, "'b1'",
        ),
    ],
)  # fmt: skip
def test_a_drawn_error_the_task_does_not_name_is_refused(scanner, protocol, message):
    with pytest.raises(ValueError, match=message):
        _config(CLEAN | {"acceleration": 2.0} | scanner, protocol, corrects=["undersampling"])


def test_healthy_patients_alone_take_every_range_but_those_of_a_disease():
    ranges = {"draw": DRAW, "coils": {"redraw": "patient"}}
    config = _config(ranges, {"draw": TIMING}, patients_draw={"slice_z_mm": (-5, 5)}, tissue_cv=0.1)
    assert not _item(config)["lesion_mask"].any() and len(drawn_values(config)) == 4
    with pytest.raises(ValueError, match="every patient is healthy"):
        _config(patients_draw={"severity": (0.5, 1)})


def test_kept_coils_are_reused_only_for_the_same_place_field_and_drawn_coils(monkeypatch):
    monkeypatch.setitem(coil_maps.COIL_KINDS, "loop_ring", lambda *_: (object(), None))
    config = _config({"coils": RING, "field_t": 1.5})
    preset, kept = config.scanners["a"], coil_maps.CoilMaps()

    def of(fov=(200.0, 240.0), field_t=1.5, seed=1, coils=None, **moved):
        drawn = {"coils": preset.coils.model_copy(update=coils or {}), **moved}
        now = config.model_copy(update={"scanners": {"a": preset.model_copy(update=drawn)}})
        maps = SimpleNamespace(fov_mm=fov, pd=torch.zeros(1, 1, 32, 32))
        return kept.of(SimpleNamespace(field_t=field_t), now, "a", maps, seed)[0]

    first = of()
    others = [
        of(fov=(200.0, 250.0)), of(fov=(210.0, 240.0)), of(field_t=3.0), of(seed=2),
        of(offset_mm=4.0), of(coils={"radius_mm": preset.coils.radius_mm + 5.0}),
    ]  # fmt: skip
    assert of() is first and len({id(m) for m in [first, *others]}) == 7
