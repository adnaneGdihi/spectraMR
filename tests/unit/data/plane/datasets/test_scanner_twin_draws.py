"""What an item draws from the ranges of a scanner, its coils, its protocols and its patient. SIMULATED."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_ids import coil_seed_of
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import evaluation_scans
from spectramr.data.plane.datasets.scanner_twin import ScannerTwinFixedDataset

SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}
SCANNER = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "center_fraction": 0.2}
DRAW = {
    "field_t": {"low": 0.064, "high": 3.0, "scale": "log"},
    "snr0_factor": (0.5, 2.0),
    "acceleration": (1.0, 3.0),
    "b0_hz_max": (10.0, 40.0),
}
TIMING = {"tr_ms": (400.0, 700.0), "te_ms": (12.0, 30.0)}


def _config(scanner=None, protocol=None, item="scan", patients=("brain/tumour",), **knobs):
    names = ["p", "q"] if item == "session" else ["p"]
    return ScannerTwinConfigSchema(
        matrix=32,
        patients=list(patients),
        protocols={n: {"tr_ms": 500, "te_ms": 20} | (protocol or {}) for n in names},
        protocol_of={"brain": names},
        item=item,
        scanners={"a": SCANNER | (scanner or {})},
        **knobs,
    )


def _item(config, **seeds):
    return TwinScanner(config, serves_kspace=False).build("p", preset="a", **(SEEDS | seeds))


def test_an_option_left_off_changes_nothing():
    plain = _config()
    assert not drawn_values(plain)
    scanner = TwinScanner(plain)
    assert drawn_view(scanner, "brain/tumour", "a", 5, 1)[0] is scanner
    dumped = plain.model_dump(exclude_defaults=True)
    assert "patients_draw" not in dumped and "draw" not in dumped["scanners"]["a"]
    assert "drawn" not in _item(plain)["metadata"]


def test_items_draw_their_scanner_and_timing_from_their_seed():
    config = _config(scanner={"draw": DRAW}, protocol={"draw": TIMING}, item="session")
    first, again, other = (_item(config, item_seed=s) for s in (5, 5, 6))
    assert torch.equal(first["input"], again["input"])
    drawn = json.loads(first["metadata"]["drawn"])
    assert drawn == json.loads(again["metadata"]["drawn"])
    assert drawn != json.loads(other["metadata"]["drawn"])
    assert (
        0.064 <= drawn["scanner"]["field_t"] <= 3.0 and 1 <= drawn["scanner"]["acceleration"] <= 3
    )
    row = drawn["protocols"]["p"]
    assert 400 <= row["tr_ms"] <= 700 and 12 <= row["te_ms"] <= 30
    assert float(first["acquisition_params"][0]["TE_ms"]) == pytest.approx(row["te_ms"])
    assert float(first["acquisition_params"][0]["TR_ms"]) == pytest.approx(row["tr_ms"])


@pytest.mark.parametrize("item", ["scan", "session"])
def test_loader_threads_that_share_a_scanner_build_the_same_items(item, monkeypatch):
    config = _config(scanner={"draw": DRAW}, protocol={"draw": TIMING}, item=item)
    want = [_item(config, item_seed=s, coil_seed=s)["input"] for s in range(12)]
    shared = TwinScanner(config, serves_kspace=False)
    monkeypatch.setattr(type(shared._coils), "SIZE", 2)

    def build(seed):
        return shared.build("p", preset="a", **(SEEDS | {"item_seed": seed, "coil_seed": seed}))

    with ThreadPoolExecutor(4) as pool:
        got = [i["input"] for i in pool.map(build, range(12))]
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


def test_a_kept_sequence_is_not_reused_for_another_timing():
    scanner = TwinScanner(_config(protocol={"draw": TIMING}), serves_kspace=False)
    views = [drawn_view(scanner, "brain/tumour", "a", seed)[0] for seed in (5, 6)]
    texts = [v.sequence("brain", "p", 5.0, list(range(0, 32, 2)))[0] for v in views]
    assert texts[0] != texts[1]
    assert not [k for k in scanner._full if k[1] == "p"]


def test_an_asl_pair_keeps_one_timing():
    timing = {"tr_ms": (3000.0, 5000.0), "te_ms": (12.0, 30.0)}
    row = {"family": "spin_echo", "tr_ms": 4000, "te_ms": 20, "draw": timing}
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/tumour"],
        protocols={n: row | {"asl": n} for n in ("label", "control")},
        protocol_of={"brain": ["label", "control"]},
        item="session",
    )
    _, drawn = drawn_view(TwinScanner(config), "brain/tumour", next(iter(config.scanners)), 5)
    assert drawn["protocols"]["label"] == drawn["protocols"]["control"]


@pytest.mark.parametrize("redraw", ["patient", "item"])
def test_redrawn_coils_follow_the_patient_or_the_item_and_no_two_sets_share_them(redraw):
    config = _config(scanner={"coils": {"redraw": redraw}})
    plan = SeedPlan(master=0)
    seed = lambda **s: coil_seed_of(plan, config, "a", **s)  # noqa: E731
    a = seed(patient_seed=1, item_seed=2)
    assert a == seed(patient_seed=1, item_seed=2) != seed(patient_seed=7, item_seed=8)
    assert (a == seed(patient_seed=1, item_seed=8)) == (redraw == "patient")
    maps = [
        _item(config, coil_seed=c)["sensitivity_complex"]
        for c in (a, seed(patient_seed=7, item_seed=8))
    ]
    assert not torch.equal(*maps)


def test_a_redraw_of_wire_loops_moves_them():
    coils = {
        "kind": "loop_ring",
        "redraw": "item",
        "vary": {"turn_deg": (0.0, 45.0), "shift_mm": 8.0},
    }
    config = _config(scanner={"coils": coils, "field_t": 1.5})
    maps = [_item(config, coil_seed=c)["sensitivity_complex"] for c in (1, 2)]
    assert not torch.equal(*maps)
    with pytest.raises(ValueError, match="redraw"):
        _config(scanner={"coils": {"kind": "loop_ring", "redraw": "item"}, "field_t": 1.5})


def test_a_field_range_across_the_wire_limit_needs_the_kind_above_it():
    draw = {"field_t": {"low": 0.5, "high": 3.0}}
    with pytest.raises(ValueError, match="high_field_kind"):
        TwinScanner(_config(scanner={"draw": draw, "coils": {"kind": "loop_ring"}}))
    config = _config(
        scanner={"draw": draw, "coils": {"kind": "loop_ring", "high_field_kind": "dielectric"}}
    )
    scanner = TwinScanner(config)
    kinds = {
        (rec["scanner"]["field_t"] > 1.5, view.config.scanners["a"].coils.kind)
        for view, rec in (drawn_view(scanner, "brain/tumour", "a", s, 1) for s in range(12))
    }
    assert kinds == {(False, "loop_ring"), (True, "dielectric")}


def test_a_range_that_cannot_be_played_is_refused_by_name():
    with pytest.raises(ValueError, match=r"protocols\.p\.draw cannot be played"):
        TwinScanner(_config(protocol={"draw": {"te_ms": (1.0, 30.0)}}))


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"scanner": {"draw": {"snr_factor": (1, 2)}}}, "snr_factor"),
        ({"protocol": {"draw": {"ti_ms": (100, 200)}}}, "ti_ms"),
    ],
)
def test_a_draw_that_is_not_read_is_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        _config(**bad)


def test_the_patient_is_drawn_and_a_slice_without_the_lesion_has_an_empty_mask():
    config = _config(patients_draw={"slice_z_mm": (-20.0, 55.0), "severity": (0.3, 1.0)})
    items = [_item(config, item_seed=s) for s in range(8)]
    drawn = [json.loads(i["metadata"]["drawn"])["patient"] for i in items]
    assert len({d["slice_z_mm"] for d in drawn}) == 8
    masks = [i["lesion_mask"] for i in items]
    assert any(not m.any() for m in masks) and any(m.any() for m in masks)
    for item in items:
        if not item["lesion_mask"].any():
            assert not item["lesion_cnr"].any()


def test_the_healthy_comparison_patient_is_the_drawn_slice():
    scanner = TwinScanner(_config(patients_draw={"slice_z_mm": (20.0, 30.0)}), serves_kspace=False)
    view, drawn = drawn_view(scanner, "brain/tumour", "a", 5)
    maps = view.render("brain/tumour", 3, None, "a")
    twin = healthy_twin(maps, view.patient_library())
    assert drawn["patient"]["slice_z_mm"] > 0 and not twin.lesion.any()
    assert torch.equal(twin.pd[0], maps.pd[0]) and not torch.equal(twin.pd, healthy_twin(maps).pd)


def test_healthy_patients_take_every_range_that_needs_no_disease():
    knobs = {
        "patients": ["brain/healthy"],
        "patients_draw": {"slice_z_mm": (-20.0, 20.0)},
    }
    draws = {"scanner": {"draw": DRAW, "coils": {"redraw": "item"}}, "protocol": {"draw": TIMING}}
    config = _config(**draws, **knobs)
    item = _item(config, patient_class="brain/healthy")
    assert not item["lesion_mask"].any() and not item["lesion_cnr"].any()
    assert set(json.loads(item["metadata"]["drawn"])["patient"]) == {"slice_z_mm"}
    for key, value in (("severity", (0.3, 1.0)), ("hours", (1.0, 3.0)), ("territory", ["MCA"])):
        with pytest.raises(ValueError, match=f"patients_draw.{key}"):
            _config(**(knobs | {"patients_draw": {key: value}}))


def test_an_adc_pair_keeps_one_timing():
    timing = {"tr_ms": (3000.0, 5000.0), "te_ms": (80.0, 100.0)}
    row = {"tr_ms": 4000, "te_ms": 90, "draw": timing}
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/tumour"],
        protocols={"t2w": row, "dwi": row | {"b_value": 1000}},
        protocol_of={"brain": ["t2w", "dwi"]},
        item="session",
    )
    _, drawn = drawn_view(TwinScanner(config), "brain/tumour", next(iter(config.scanners)), 5)
    assert drawn["protocols"]["t2w"] == drawn["protocols"]["dwi"]


DWI = {"family": "spin_echo", "tr_ms": 4000, "te_ms": 90, "draw": {"te_ms": (80.0, 110.0)}}


def test_the_two_scans_of_an_adc_share_every_draw_in_an_evaluation_set():
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/stroke/acute"],
        protocols={"dwi_b0": DWI, "dwi_b1000": DWI | {"b_value": 1000}},
        protocol_of={"brain": ["dwi_b0", "dwi_b1000"]},
        scanners={
            "a": SCANNER
            | {"draw": {"field_t": {"low": 0.5, "high": 3.0}}, "coils": {"redraw": "item"}}
        },
        patients_draw={"slice_z_mm": (-10.0, 10.0), "severity": (0.5, 1.0)},
    )
    scanner = TwinScanner(config, serves_kspace=False)
    held = ScannerTwinFixedDataset(config, scanner, SeedPlan(master=0), "heldout", 2)
    drawn = [json.loads(held[i]["metadata"]["drawn"]) for i in range(4)]
    assert drawn == [json.loads(json.dumps(d)) for _, d in evaluation_scans(held)[1]]
    for row in drawn:
        te = row["protocols"].pop("dwi_b0"), row["protocols"].pop("dwi_b1000")
        assert te[0] == te[1]
    assert drawn[0] == drawn[1] and drawn[2] == drawn[3]
    assert drawn[0] != drawn[2]


TRAIN = {
    "family": "fast_spin_echo", "tr_ms": 4000, "te_ms": 80, "echo_train": 16,
    "echo_spacing_ms": 10, "dwell_us": 10,
}  # fmt: skip


@pytest.mark.parametrize(
    "draw", [{"te_ms": (62.0, 120.0)}, {"echo_spacing_ms": (8.0, 10.0)},
             {"te_ms": (60.0, 120.0), "echo_spacing_ms": (8.0, 10.0)}],
)  # fmt: skip
def test_an_echo_train_draws_whole_echoes(draw):
    scanner = TwinScanner(_config(protocol=TRAIN | {"draw": draw}), serves_kspace=False)
    times = set()
    for seed in range(12):
        view, record = drawn_view(scanner, "brain/tumour", "a", seed)
        view.encoded("brain", "p", 5.0, 32)
        row = record["protocols"]["p"]
        low, high = draw.get("te_ms", (64.0, 80.0))
        assert low <= row["te_ms"] <= high
        times.add(row["te_ms"])
    assert len(times) > 3


def test_drawn_timing_is_tested_at_the_matrix_of_the_target_too():
    row = {
        "family": "gradient_echo",
        "tr_ms": 40,
        "te_ms": 3.6,
        "dwell_us": 80,
        "matrix": 32,
        "flip_deg": 15,
    }
    config = _config(protocol=row | {"draw": {"te_ms": (3.4, 3.7)}}).model_copy(
        update={"matrix": 64}
    )
    with pytest.raises(ValueError, match=r"protocols\.p\.draw cannot be played"):
        TwinScanner(config)


def test_an_end_a_class_does_not_draw_is_rendered_once(monkeypatch):
    from spectramr.data.plane.datasets import _scanner_twin_drawn_patient as module

    config = _config(
        patients=["brain/healthy", "brain/tumour"],
        patients_draw={"slice_z_mm": (-20.0, 20.0), "severity": (0.3, 1.0)},
    )
    rendered = []
    keep = module.DrawnPatients.render_patient
    monkeypatch.setattr(
        module.DrawnPatients,
        "render_patient",
        lambda self, spec, **k: (rendered.append(spec.pathology), keep(self, spec, **k))[1],
    )
    TwinScanner(config, serves_kspace=False)
    assert [rendered.count(p) for p in ("healthy", "tumour")] == [2, 4]
