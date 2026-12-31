"""``data.scanner_twin.spin_physics`` in the served item. All data is SIMULATED."""

import copy
import json
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.spin_physics", reason="needs a spectramr_io with spin physics")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_spin as spin_items
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from spectramr.data.plane.datasets._scanner_twin_tissue import adc_quantity

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
GRE = {"family": "gradient_echo", "tr_ms": 30, "te_ms": 6, "flip_deg": 30, "ideal_spoiling": True}
DWI = {"tr_ms": 4000, "te_ms": 90, "b_value": 1000}
EXCHANGE = {"pools": {"kind": "exchange", "solutes": []}}


def _scanner(
    spin, protocols, *, patient="brain/healthy", item="scan", errors=None, device="cpu", **over
):
    anatomy = patient.split("/")[0]
    preset = {"snr0": {anatomy: 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    row: dict[str, Any] = {
        "matrix": 32, "patients": [patient], "protocols": protocols, "item": item,
        "protocol_of": {anatomy: list(protocols)}, "scanners": {"a": preset | {"errors": errors}},
        **over,
    }  # fmt: skip
    if spin:
        row["spin_physics"] = spin
    scanner: Any = TwinScanner.for_item(
        ScannerTwinConfigSchema(**copy.deepcopy(row)), serves_kspace=False
    )
    scanner.device = torch.device(device)
    return scanner


def _item(scanner):
    config = scanner.config
    [name] = scanner.classes
    protocol = next(iter(config.protocols)) if config.item in ("scan", "volume") else config.item
    return item_kind(config.item).build(
        scanner, protocol=protocol, patient_class=name, preset="a", patient_seed=3, item_seed=5,
        coil_seed=1,
    )  # fmt: skip


def _image(item, key="target"):
    return item[key] * item["scale"]


@pytest.mark.parametrize("device", DEVICES)
def test_bound_protons_refresh_the_water_of_input_and_target(device):
    protocols = {"p": GRE}
    plain, bound = (
        _item(_scanner(spin, protocols, device=device, corrects=["noise"]))
        for spin in (None, EXCHANGE)
    )
    for key in ("input", "target"):
        # The T1 seen stays that of the maps, so a pool the short pulses spare refills the water.
        assert 1.01 < _image(bound, key).sum() / _image(plain, key).sum() < 1.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("pools", "quantity"),
    [("fibres", "mean_diffusivity"), ("tensor", "mean_diffusivity"),
     ("perfused", "tissue_diffusivity_without_ivim")],
)  # fmt: skip
def test_pools_with_a_diffusion_of_their_own_change_a_weighted_image(pools, quantity, device):
    plain, other = (
        _scanner(spin, {"p": DWI}, device=device) for spin in (None, {"pools": {"kind": pools}})
    )
    a, b = _image(_item(plain)), _image(_item(other))
    assert (b - a).norm() > 0.02 * a.norm()
    assert (adc_quantity(plain.config), adc_quantity(other.config)) == (None, quantity)


def test_labelled_blood_that_arrives_late_lowers_the_perfusion():
    pair = {
        k: {"tr_ms": 4500, "te_ms": 20, "asl": k, "asl_label_s": 1.8, "asl_delay_s": 1.8}
        for k in ("control", "label")
    }
    [arrived, at_once, late] = (
        _item(_scanner({"labelled_blood": row} if row else None, pair, item="session"))[
            "perfusion"
        ].sum()
        for row in (None, {"transit_s": 0.5, "cbf": 60.0}, {"transit_s": 2.5, "cbf": 60.0})
    )
    assert 0 < late < at_once
    assert arrived > 0


def test_measured_blood_flow_reaches_the_label_that_is_played():
    pair = {k: {"tr_ms": 4500, "te_ms": 20, "asl": k} for k in ("control", "label")}
    assumed, measured = (
        _item(_scanner({"labelled_blood": {}}, pair, item="session", **over))["perfusion"]
        for over in ({}, {"published_values": ["cerebral_blood_flow"]})
    )
    assert measured.isfinite().all() and (measured - assumed).abs().max() > 0


def test_iron_and_an_implant_act_on_played_spins():
    screw = {"implants": {"brain": {"kind": "screw", "at_mm": [20, 0, 0]}}}
    plain, metal = (_item(_scanner(EXCHANGE, {"p": GRE}, **over))["input"] for over in ({}, screw))
    assert (metal - plain).norm() > 0.05 * plain.norm()
    fibres = {"pools": {"kind": "fibres"}}
    plain, iron = (
        _item(_scanner(fibres, {"p": DWI}, **over))["input"]
        for over in ({}, {"magnetic_tissue": {"iron": {}}})
    )
    assert iron.isfinite().all() and (iron - plain).abs().max() > 0


@pytest.mark.parametrize(("spoiled", "least", "most"), [(True, 0.0, 0.01), (False, 0.05, 0.3)])
def test_followed_blood_meets_the_inflow_factors_where_those_are_exact(spoiled, least, most):
    protocol = {"p": GRE | {"ideal_spoiling": spoiled}}
    still, factors, followed = (
        _image(_item(_scanner(spin, protocol, patient="heart/healthy", **flow)))
        for spin, flow in (
            (None, {}), (None, {"blood_flow": {}}), ({"blood_history": {}}, {"blood_flow": {}}),
        )
    )  # fmt: skip
    assert (followed - still).abs().amax() > still.amax()  # fresh blood is bright
    assert least < (followed - factors).abs().amax() / still.amax() < most


@pytest.mark.parametrize("through", [False, True])
def test_a_followed_patient_blurs_the_input_and_not_the_target(through):
    errors = {
        "motion": {
            "kind": "drift",
            "translation_mm": 6.0,
            "rotation_deg": 1.0,
            "reference_pose": "kspace_centre",
        }
        | ({"through_plane": True} if through else {})
    }
    rows = {"corrects": ["noise", "motion"], "errors": errors}
    still = _item(_scanner(None, {"p": GRE}))
    moving = _item(_scanner({"follow_motion": True}, {"p": GRE}, **rows))
    assert (_image(moving) - _image(still)).norm() < 0.02 * _image(still).norm()
    assert (moving["input"] - moving["target"]).norm() > 0.005 * moving["target"].norm()


def test_the_layers_of_a_volume_each_have_their_pools(monkeypatch):
    made = []
    real = spin_items.spins.pools_for
    monkeypatch.setattr(spin_items.spins, "pools_for", lambda m, r: made.append(m) or real(m, r))
    row = {"item": "volume", "volume": {"partitions": 4, "slice_mm": 3.0, "imaging": "engine"}}
    plain, bound = (
        _item(_scanner(s, {"p": GRE | {"ideal_spoiling": False}}, **row)) for s in (None, EXCHANGE)
    )
    assert len(made) > 1 and len({id(m) for m in made}) == len(made)
    assert (_image(bound) - _image(plain)).norm() > 0.01 * _image(plain).norm()


def test_provenance_names_it():
    scanner = _scanner(EXCHANGE, {"p": GRE})
    facts = optional_facts(scanner.config, scanner)["spin_physics"]
    assert facts["settings"]["pools"]["kind"] == "exchange"
    assert "ASSUMPTIONS" in facts["pool_values"]
    json.dumps(facts)
    plain = _scanner(None, {"p": GRE})
    assert "spin_physics" not in optional_facts(plain.config, plain)
