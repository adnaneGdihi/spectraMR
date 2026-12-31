"""``data.scanner_twin.r2_prime`` by name: the measured or assumed R2' of every tissue. SIMULATED."""

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.tissue_dephasing", reason="needs a spectramr_io with R2' maps")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_dephasing as dephasing
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_body import prepared
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_preflight import unplayable_protocols
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts

N = 32
GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 20, "flip_deg": 30}
SE = {"tr_ms": 600, "te_ms": 20}
FOV = {"brain": 224.0, "knee": 84.0, "heart": 380.0, "abdomen": 400.0, "prostate": 400.0}


def _config(r2_prime, patient="brain/tumour", protocols=None, preset=None, **over):
    anatomy = patient.split("/")[0]
    protocols = protocols or {"gre": GRE}
    quiet = {"snr0": {anatomy: 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}
    rows: dict[str, Any] = {
        "matrix": N, "patients": [patient], "protocols": protocols, "r2_prime": r2_prime,
        "protocol_of": {anatomy: list(protocols)}, "scanners": {"a": quiet | (preset or {})},
        "fov_mm": {anatomy: FOV[anatomy]},
    }  # fmt: skip
    return ScannerTwinConfigSchema(**(rows | over))


def _scanner(*args, **kw):
    return TwinScanner.for_item(_config(*args, **kw), serves_kspace=False)


def _item(*args, protocol="gre", **kw):
    config = _config(*args, **kw)
    return TwinScanner.for_item(config, serves_kspace=False).build(
        protocol, preset="a", patient_seed=3, item_seed=5, coil_seed=1,
        patient_class=config.patients[0],
    )  # fmt: skip


def _level(item, key="target"):
    return item[key] * item["scale"]


def test_unset_is_published_for_a_brain_and_off_for_a_knee():
    knee = {"patient": "knee/healthy"}
    for over, same in (({}, "published"), (knee, "off")):
        unset, named = _item(None, **over), _item(same, **over)
        assert unset.keys() == named.keys()
        for key, value in unset.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, named[key]), key


@pytest.mark.parametrize("name", ["published", "assumed"])
def test_a_gradient_echo_loses_what_the_library_says_in_input_and_target(name):
    scanner = _scanner(name)
    maps = scanner.render("brain/tumour", 3)
    seen, _ = prepared(scanner.config, scanner.config.protocols["gre"], maps, None)
    rate = seen.r2_prime["white_matter"]
    if name == "assumed":
        assert rate == pytest.approx(3.0)
    else:
        t2 = float(maps.t2_ms[maps.labels == maps.label_names.index("white_matter")].median())
        assert rate == pytest.approx(1e3 / 55 - 1e3 / t2, rel=0.05)
        assert seen.record["r2_prime"]["tissues"]["white_matter"]["status"] == "measured"
    white = (maps.labels == maps.label_names.index("white_matter")).float()[None]
    inside = torch.nn.functional.avg_pool2d(white, maps.oversample) > 0.99
    plain, lossy = _item("off"), _item(name)
    for key in ("input", "target"):
        ratio = _level(lossy, key)[inside].mean() / _level(plain, key)[inside].mean()
        assert float(ratio) == pytest.approx(math.exp(-0.020 * rate), rel=0.03), key


def test_assumed_is_the_table_of_the_library():
    torch.testing.assert_close(_level(_item("assumed")), _level(_item({})), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["published", "assumed", {}])
def test_blood_loses_the_signal_of_its_susceptibility_whatever_names_the_rates(name):
    """1.3 ppm of an acute haemorrhage at 142 1/s per ppm; a tissue that no table names has 3 1/s."""
    row = {"inserted_lesions": {"brain": {"kind": "haemorrhage_acute", "radius_mm": [25, 26], "edge_mm": 0}}}
    plain, lossy = (_item(n, "brain/healthy", **row) for n in ("off", name))
    inside = lossy["lesion_mask"].reshape(1, N, N) > 0.99
    assert inside.sum() > 5
    ratio = _level(lossy)[inside].mean() / _level(plain)[inside].mean()
    assert float(ratio) < 0.15  # exp(-0.020 * 185) and the blur of its neighbours; 0.94 with 3 1/s


def test_provenance_names_the_rate_of_an_inserted_bleeding():
    row = {"inserted_lesions": {"brain": {"kind": "haemorrhage_acute", "radius_mm": [9, 10]}}}
    scanner = _scanner("published", "brain/healthy", **row)
    (note,) = optional_facts(scanner.config, scanner)["r2_prime"]["tissues"].values()
    assert note["haemorrhage_acute"]["r2_prime_per_s"] == pytest.approx(142 * 1.3)


def test_a_spin_echo_in_closed_form_keeps_its_echo():
    plain, lossy = (_item(name, protocols={"gre": SE}) for name in ("off", "published"))
    change = (_level(lossy) - _level(plain)).norm() / _level(plain).norm()
    assert 0 < change < 0.05


TWO = {"gre": GRE, "late": GRE | {"te_ms": 30}}
VOLUME = {
    "family": "gradient_echo",
    "tr_ms": 10,
    "te_ms": 4.6,
    "flip_deg": 15,
    "ideal_spoiling": True,
}


@pytest.mark.parametrize(
    ("protocol", "key", "over"),
    [
        ("session", "observed_contrasts", {"item": "session", "protocols": TWO}),
        ("stack", "neighbor_contrasts", {"item": "stack", "neighbor_slices": 1, "protocols": TWO}),
        ("gre", "input", {"item": "volume", "volume": {"partitions": 8, "slice_mm": 4.0},
                 "protocols": {"gre": VOLUME}}),
    ],
)  # fmt: skip
def test_every_kind_that_scans_takes_a_name(protocol, key, over):
    plain, lossy = (_item(name, protocol=protocol, **over) for name in ("off", "published"))
    assert _level(lossy, key).mean() < 0.99 * _level(plain, key).mean()


@pytest.mark.parametrize(
    "patient",
    ["knee/cartilage_damage", "heart/infarct/acute", "abdomen/fatty_liver", "prostate/healthy"],
)
def test_every_anatomy_has_a_measured_tissue_at_3_t(patient):
    scanner = _scanner("published", patient, matrix=128)
    facts = optional_facts(scanner.config, scanner)["r2_prime"]
    tissues = facts["tissues"][f"{patient} at 3 T"]
    assert facts["source"] == "published"
    assert "measured" in {row["status"] for row in tissues.values()}


BREATH = {"breathing": True, "heartbeat": False}


def test_a_pose_keeps_the_rates_of_the_patient():
    row = GRE | {"te_ms": 5}
    scanner = _scanner("published", "abdomen/fatty_liver", {"gre": row}, physiology=BREATH)
    maps = scanner.render("abdomen/fatty_liver", 3)
    at_rest, _ = prepared(scanner.config, scanner.config.protocols["gre"], maps, None)
    moved = dephasing.dephased(scanner.config, maps, like=at_rest)
    assert {k: moved.r2_prime[k] for k in at_rest.r2_prime} == at_rest.r2_prime
    item = _item("published", "abdomen/fatty_liver", {"gre": row}, physiology=BREATH)
    assert item["input"].isfinite().all()


def test_a_heart_drawn_at_the_gate_loses_the_same_signal():
    beat = {"filling": "early_and_atrial", "target_phase": "gate"}
    row = {"gre": GRE | {"te_ms": 5, "ecg_gated": True, "breath_hold": True}}
    plain, lossy = (
        _item(name, "heart/healthy", row, physiology=beat, matrix=64)
        for name in ("off", "published")
    )
    for key in ("input", "target"):
        assert 0.8 < _level(lossy, key).norm() / _level(plain, key).norm() < 0.99, key
    assert (lossy["input"] - lossy["target"]).norm() < 0.02 * lossy["target"].norm()


def test_a_tissue_that_only_a_pose_shows_has_a_rate():
    scanner = _scanner("published")
    maps = scanner.render("brain/tumour", 3)
    partial = dephasing.dephased(scanner.config, maps)
    shown = {k: v for k, v in partial.r2_prime.items() if k != "csf"} | {"white_matter": 9.0}
    like = replace(partial, r2_prime=shown)
    moved = dephasing.dephased(scanner.config, maps, like=like)
    assert (
        moved.r2_prime["csf"] == partial.r2_prime["csf"] and moved.r2_prime["white_matter"] == 9.0
    )


@pytest.mark.parametrize("patient", ["knee/healthy", "prostate/healthy"])
def test_published_is_refused_where_no_tissue_was_measured(patient):
    with pytest.raises(
        ValueError, match=rf"no T2\* of a tissue of {patient} was measured at 1.5 T"
    ):
        _scanner("published", patient, field_t=1.5)
    assert dephasing.unmeasured_dephasing(_config("assumed", patient, field_t=1.5)) == []


def test_a_patient_that_cannot_be_rendered_is_named_not_raised():
    [why] = dephasing.unmeasured_dephasing(_config("published", "knee/cartilage_damage"))
    assert "needs a pixel of at most" in why


def test_provenance_names_the_source_even_unset_and_nothing_when_off():
    for given, source in {None: "published", "off": None, "assumed": "assumed"}.items():
        scanner = _scanner(given)
        assert optional_facts(scanner.config, scanner).get("r2_prime", {}).get("source") == source


def test_the_audit_reports_it_before_a_run():
    config = _config("published", "knee/healthy", field_t=1.5)
    [why] = unplayable_protocols(SimpleNamespace(scanner_twin=config))
    assert why.startswith("r2_prime published: no T2* of a tissue of knee/healthy")
