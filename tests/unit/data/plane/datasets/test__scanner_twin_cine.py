"""The ``cine`` item against the library's truth and a reconstruction of its own. All data is SIMULATED."""

import copy
import json
from dataclasses import replace
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.cine", reason="needs a spectramr_io with cines")

from spectramr_io.heart_function import ventricle_truth
from spectramr_io.patient_twin import render_slices

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.heart_twin import CLASSES
from spectramr.core.metrics.heart_function_scores import heart_scores
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin, spec_of
from spectramr.data.plane.datasets._scanner_twin_cine import cine_facts
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

N = 112
GATED = {"ecg_gated": True, "breath_hold": True}
MASKS = {"mode": "retrospective", "frames": 20, "target": "labels", "serve": "ed_es"}
SCAR = "heart/infarct/chronic"


def scanner_of(cine, *, protocol=None, scanner=None, body=None, **over):
    row: dict[str, Any] = {
        "item": "cine", "matrix": N, "fov_mm": {"heart": 380.0}, "field_t": 1.5, "n_coils": 4,
        "patients": ["heart/healthy", SCAR], "cine": cine,
        "protocols": {"c": {"family": "balanced_ssfp", "tr_ms": 4.0, "flip_deg": 45, "dwell_us": 4.0,
                            "pulse_ms": 0.6, "dummies": 0} | (protocol or {})},
        "protocol_of": {"heart": ["c"]},
        "scanners": {"a": {"snr0": {"heart": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}
                     | (scanner or {})},
        "physiology": {"heartbeat": True, "levels": 4} | (body or {}),
        "heart_function": {"heart/healthy": {"ejection_fraction": [0.55, 0.7]}, "heart/infarct": {}},
    }  # fmt: skip
    config = ScannerTwinConfigSchema(**copy.deepcopy(row | over))
    out = TwinScanner.for_item(config, serves_kspace=False)
    out.device = torch.device("cpu")
    return out


def built(scanner, patient=SCAR, seed=11, item_seed=5):
    return scanner.build("c", patient_class=patient, preset="a", patient_seed=seed,
                         item_seed=item_seed, coil_seed=3)  # fmt: skip


def nmse(a, b):
    return float((a - b).square().sum() / b.square().sum())


def test_without_noise_or_undersampling_the_input_is_the_target():
    item = built(scanner_of({"mode": "retrospective", "frames": 6, "views": 4}, protocol=GATED))
    assert item["input"].shape == item["target"].shape == (6, N, N)
    # Lines of neighbouring states: small; the next frame is further away.
    assert nmse(item["input"], item["target"]) < 0.01
    assert nmse(item["target"].roll(3, 0), item["target"]) > 0.01
    assert item["frame_time_s"].diff().min() > 0 and item["frame_contraction"].max() <= 1


def test_a_comb_folds_the_frame_at_its_own_brightness():
    rest = {"body": {"levels": 2}}
    full = built(scanner_of({"frames": 2}, **rest))
    comb = built(scanner_of({"frames": 2}, scanner={"acceleration": 4.0}, **rest))
    # The folded copies stand on top: at the brightness of the whole image and four times its energy.
    raw = [i["input"] * i["scale"] for i in (full, comb)]
    assert 0.8 < float(raw[1].mean() / raw[0].mean()) < 4.0
    assert nmse(comb["input"], comb["target"]) > 0.2


def test_an_irregular_beat_changes_the_scan_and_provenance_says_which():
    plain = scanner_of({"frames": 8})
    odd = scanner_of({"frames": 8}, body={"rhythm": {"kind": "atrial_fibrillation"}})
    a, b = built(plain), built(odd)
    assert torch.equal(a["ejection_fraction"], b["ejection_fraction"])
    assert not torch.equal(a["frame_contraction"], b["frame_contraction"])
    plays = odd.plays("heart", "c", "a", 5)[1]
    said = cine_facts(odd.config, "c", plays)["cine"]
    assert len(set(said["beats_ms"])) > 1
    assert "beats_ms" not in cine_facts(plain.config, "c", plays)["cine"]


def test_missed_and_false_triggers_reach_the_images():
    cine = {"mode": "retrospective", "frames": 8}
    right = built(scanner_of(cine, protocol=GATED))
    wrong = built(scanner_of(cine, protocol=GATED,
                             body={"missed_triggers": 0.2, "false_triggers": 0.2}))  # fmt: skip
    assert nmse(wrong["input"], wrong["target"]) > 2 * nmse(right["input"], right["target"])


@pytest.fixture(scope="module")
def stack():
    scanner = scanner_of(MASKS | {"slices": 12, "slice_gap_mm": 3.0}, protocol=GATED)
    return scanner, built(scanner)


def test_the_masks_of_a_stack_give_the_ejection_fraction_of_the_patient(stack):
    _, item = stack
    labels = item["target"].long()[None]
    assert labels.shape == (1, 24, N, N) and labels.amax() < len(CLASSES)
    stated = {k: item[k][None] for k in ("ejection_fraction", "fractional_area_change")}
    got = heart_scores(labels, labels, **stated)
    assert got["val_ejection_fraction_error"] < 3.0
    assert got["val_fractional_area_change_error"] < 3.0
    assert (labels == CLASSES.index("wall_infarct")).any()


def test_the_infarct_of_the_labels_is_the_lesion_of_the_patient(stack):
    scanner, item = stack
    base = scanner.render(SCAR, 11, None, "a")
    spec, grid = spec_of(base, scanner.config)
    step = base.slice_mm + 3.0
    maps = render_slices(
        spec, N, 380.0, 1.5, grid["oversample"], "cpu",
        [{"z_mm": (i - 5.5) * step, "phase": (0.0, 0.0)} for i in range(12)], op="test",
    )  # fmt: skip
    area = sum(float((m.lesion >= 0.5).sum()) for m in maps) / grid["oversample"] ** 2
    dead = (item["target"][:12] >= CLASSES.index("wall_infarct")).sum()
    assert float(dead) == pytest.approx(area, rel=0.25)  # two cells a side: +-20 %
    cavity = sum(float(ventricle_truth(m)["cavity"].sum()) for m in maps) / grid["oversample"] ** 2
    inside = (item["target"][:12] == 1) | (item["target"][:12] == 4)
    assert float(inside.sum()) == pytest.approx(cavity, rel=0.02)


def test_healthy_patients_alone_are_served_and_have_no_infarct():
    scanner = scanner_of(
        MASKS | {"mode": "prospective"}, protocol=GATED | {"gate_ms": 10.0},
        patients=["heart/healthy"], heart_function={"heart/healthy": {}},
    )  # fmt: skip
    item = built(scanner, "heart/healthy")
    assert set(item["target"].unique().tolist()) == {0.0, 1.0, 2.0}


def test_errors_of_the_input_scan_alone_are_not_in_the_target():
    errors = {"gradient_delay_us": [2.0, 0.0, 0.0]}
    cine = {"mode": "retrospective", "frames": 4}
    clean = built(scanner_of(cine, protocol=GATED))
    late = built(scanner_of(cine, protocol=GATED, scanner={"errors": errors}))
    same = late["target"] * late["scale"], clean["target"] * clean["scale"]
    assert nmse(*same) < 1e-9
    assert nmse(late["input"] * late["scale"], clean["input"] * clean["scale"]) > 1e-6


def test_the_healthy_twin_of_an_infarct_keeps_its_size_and_not_its_scar():
    given = {"heart/healthy": {}, "heart/infarct": {"wall_motion": "akinetic", "cavity": 1.2}}
    scanner = scanner_of(MASKS, protocol=GATED, heart_function=given)
    base = scanner.render(SCAR, 11, None, "a")
    heart = spec_of(base, scanner.config)[0].heart
    twin = healthy_twin(base, config=scanner.config)
    assert not bool((twin.lesion > 0).any())
    plain = spec_of(base, scanner.config, healthy=True)[0].heart
    assert plain == replace(heart, wall_motion=type(heart)().wall_motion) and plain != heart


def test_a_low_field_cine_is_played_in_the_order_of_its_lines():
    low = {"field_t": 0.064, "scanner": {"concomitant": True, "b0_axis": "x", "acceleration": 2.0}}
    item = built(scanner_of({"frames": 4, "method": "stepped"}, **low))
    assert item["input"].shape == item["target"].shape == (4, N, N)
    about = json.loads(item["metadata"]["cine"])
    assert about["method"] == "stepped" and about["order_error"] == 0.0
    # What the concomitant fields bend, they bend in the target too.
    plain = built(scanner_of({"frames": 4}, field_t=0.064, scanner={"acceleration": 2.0}))
    assert nmse(item["target"], plain["target"]) > 0.01


def test_an_error_of_the_line_order_that_was_not_measured_is_null():
    scanner = {"concomitant": True, "acceleration": 2.0}
    about = json.loads(built(scanner_of({"frames": 2}, scanner=scanner))["metadata"]["cine"])
    assert about["order_error"] is None and "not measured" in about["order_case"]


def test_the_slice_lies_where_the_scanner_puts_it():
    low = {"field_t": 0.064, "scanner": {"concomitant": True, "b0_axis": "x"}}
    ways = [built(scanner_of({"frames": 2, "method": "stepped"}, **low))]
    low["scanner"]["offset_mm"] = 50.0
    ways.append(built(scanner_of({"frames": 2, "method": "stepped"}, **low)))
    assert [json.loads(w["metadata"]["cine"])["offset_mm"] for w in ways] == [[0.0], [50.0]]
    assert nmse(ways[1]["target"], ways[0]["target"]) > 1e-4


def test_a_navigator_reads_the_cine_while_the_breath_is_out():
    cine = {"mode": "prospective", "frames": 6, "views": 14}
    gate = {"ecg_gated": True}
    found = {}
    for window in (None, 0.2):
        body = {"breathing": True, "rr_ms": [900, 900]}
        body |= {} if window is None else {"navigator": {"window": window}}
        scanner = scanner_of(cine, protocol=gate, body=body)
        found[window] = item = built(scanner, "heart/healthy")
        seed = scanner.plays("heart", "c", "a", 5)[1]
        told = cine_facts(scanner.config, "c", seed)["cine"]
        assert ("navigator" in told) == (window is not None)
        if window is not None:
            [share] = json.loads(item["metadata"]["cine"])["navigator_efficiency"]
            assert share == told["navigator"]["efficiency"] and 0.1 < share < 0.6
    assert "navigator_efficiency" not in json.loads(found[None]["metadata"]["cine"])
    assert nmse(found[0.2]["input"], found[0.2]["target"]) < 0.7 * nmse(
        found[None]["input"], found[None]["target"]
    )


@pytest.mark.parametrize("method", ["steady", "stepped"])
def test_fresh_blood_brightens_the_cavity_of_the_input_and_the_target(method):
    cine = {"frames": 4, "method": method}
    plain, fresh = (built(scanner_of(cine | {"inflow": on})) for on in (False, True))
    raw = [{k: i[k] * i["scale"] for k in ("input", "target")} for i in (plain, fresh)]
    for key in ("input", "target"):
        added = raw[1][key].sum((1, 2)) / raw[0][key].sum((1, 2))
        assert added.min() > 1.0 and added.max() < 1.5, key
    assert nmse(fresh["input"], fresh["target"]) < 0.01
    about = json.loads(fresh["metadata"]["cine"])
    assert about["inflow"] == "plug" and min(about["inflow_gain"]) > 1.0
    assert "inflow" not in json.loads(plain["metadata"]["cine"])


def test_muscle_that_moves_through_the_slice_is_brighter_in_systole():
    plain, moved = (built(scanner_of({"frames": 4, "wall_history": on})) for on in (False, True))
    gain = json.loads(moved["metadata"]["cine"])["wall_gain"]
    assert max(gain) > 1.1 * min(gain) and min(gain) > 0.9
    assert "wall_gain" not in json.loads(plain["metadata"]["cine"])
    for key in ("input", "target"):
        added = (moved[key] * moved["scale"]).sum() / (plain[key] * plain["scale"]).sum()
        assert 1.0 < added < 1.5, key


def test_the_labels_do_not_depend_on_the_fresh_blood():
    ways = [
        built(
            scanner_of(
                MASKS | {"inflow": on, "views": 16, "slices": 7, "slice_gap_mm": 8.0},
                protocol=GATED,
            )
        )
        for on in (False, True)
    ]
    assert torch.equal(ways[0]["target"], ways[1]["target"])
    assert not torch.equal(ways[0]["input"], ways[1]["input"])
