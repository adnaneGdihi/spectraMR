"""``vessel_physics`` of a served 4-D flow item: what each option changes, against the library's own truth.
All data is SIMULATED."""

import json
import math
from functools import lru_cache

import numpy as np
import pytest
import torch

pytest.importorskip(
    "spectramr_io.vessel_anatomy", reason="needs a spectramr_io with nets of vessels"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_vessel_nets as nets
from spectramr.data.plane.datasets import _scanner_twin_vessel_physics as physics
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_blood import blood_of, slab_record
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding

N, NZ, T = 64, 16, 4
SLAB = {"partitions": NZ, "slice_mm": 2.5}  # the renal arteries leave at a height of 12 mm
PC = {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4.0, "flip_deg": 15}
SPEED = {"systolic_cm_s": [80, 90], "diastolic_cm_s": [10, 12]}
#: Forward in the first half of the beat, back in the second.
WAVE = [0.0, 1.0, -0.5, -0.5]
JET = {"vessel": "aorta", "narrowing": [0.5, 0.5]}


def _config(block, *, snr0=1e7, preset=None):
    return ScannerTwinConfigSchema(
        matrix=N, fov_mm={"abdomen": 224.0}, n_coils=2, item="phase_contrast",
        patients=["abdomen/healthy"], protocols={"pc": PC}, protocol_of={"abdomen": ["pc"]},
        scanners={"a": {"snr0": {"abdomen": snr0}, "acceleration": 1.0, "b0_hz_max": 0.0} | (preset or {})},
        phase_contrast={"heart_phases": T, "volume": SLAB} | block,
    )  # fmt: skip


def _item(block, *, patient=3, item_seed=5, **kwargs):
    scanner = TwinScanner.for_item(_config(block, **kwargs), serves_kspace=True)
    scanner.encoding = VelocityEncoding(2.0, "four_point_reference", ("x", "y", "z"))
    scanner.device = torch.device("cpu")
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class="abdomen/healthy", preset="a",
        patient_seed=patient, item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


@lru_cache(maxsize=8)
def _served(case):
    return _item(
        {
            "tubes": {},
            "net": {"vessel_physics": {"branching": True}},
            "walls": {"vessel_physics": {"walls": True}},
            "both": {"vessel_physics": {"branching": True, "walls": True}},
            "jet": {"jet": JET},
            "turbulent": {"jet": JET, "vessel_physics": {"turbulence": True}},
            "wave": {"speeds": {"aorta": SPEED | {"wave": WAVE}}},
            "reversal": {"speeds": {"aorta": SPEED | {"reversal_cm_s": [20, 30]}}},
        }[case]
    )


def _through(item, key):
    """``(partition, [T] mL/s)`` of the true velocity through a measurement plane."""
    plane = item[key] if item[key].ndim == 5 else item[key][:, None]
    return int(plane.flatten(0, 3).sum(0).argmax()), (item["velocity"] * plane).sum((0, 2, 3, 4))


@pytest.mark.parametrize("case", ["net", "walls", "both"])
def test_the_velocity_through_a_plane_is_the_volume_flow_of_the_library(case):
    item = _served(case)
    z, got = _through(item, "inlet_mask")
    assert torch.allclose(got, item["volume_flow_ml_s"][:, z], rtol=1e-3, atol=0.02)


def test_the_arteries_with_calibres_by_sex_are_those_of_the_stated_sex():
    # The iliac arteries begin about 95 mm below the renal arteries, so the slab reaches further than that.
    tall = {"volume": {"partitions": 84, "slice_mm": 2.5}}
    blood = {}
    for sex in (None, "male", "female"):
        block = {"vessel_physics": {"branching": True} | ({"sex": sex} if sex else {})}
        config = _config(tall | block)
        scanner = TwinScanner.for_item(config, serves_kspace=True)
        layers = scanner.layers("abdomen/healthy", 3, "a")
        code = layers[0].label_names.index("blood")
        blood[sex] = torch.stack([(m.labels == code).sum() for m in layers])
        if sex == "male":  # the wider arteries
            z = torch.tensor([m.record["volume"]["z_mm"] for m in layers])
            parts = layers[0].record["vessel_nets"]["aorta"].parts
        assert slab_record(config, "abdomen", 3)["blood"].get("sex") == sex
    assert torch.equal(blood[None], blood["male"])  # an arm that states none keeps its patients
    less = blood["male"] - blood["female"]
    elsewhere = torch.ones_like(z, dtype=torch.bool)
    for name in ("iliac_left", "iliac_right", "coeliac", "mesenteric"):
        heights, margin = parts[name].points_mm[:, 2], parts[name].radius_mm + 2.5
        there = (z > heights.min() - margin) & (z < heights.max() + margin)
        assert less[there].sum() > 0, name
        elsewhere &= ~there
    assert elsewhere.sum() > 10 and (less[elsewhere] == 0).all()


def test_a_drawn_sex_belongs_to_the_patient_and_moves_no_other_draw():
    row = _config({"vessel_physics": {"branching": True, "sex": "drawn"}}).phase_contrast
    drawn = [nets.sex_of(physics.physics_of(row), "abdomen", seed) for seed in range(200)]
    assert 70 < drawn.count("female") < 130 and set(drawn) == {"male", "female"}
    assert drawn == [nets.sex_of(physics.physics_of(row), "abdomen", seed) for seed in range(200)]
    assert nets.sex_of(physics.physics_of(row), "brain", 1) is None


def test_only_a_vessel_that_keeps_its_blood_has_an_outlet():
    has = {case: "outlet_mask" in _served(case) for case in ("tubes", "net", "walls", "both")}
    assert has == {"tubes": True, "net": False, "walls": False, "both": False}
    flow = _served("walls")[
        "volume_flow_ml_s"
    ]  # what an outlet would score as an error of the network
    assert (
        (flow[:, NZ // 4] - flow[:, 3 * NZ // 4]).abs().sum() / flow[:, NZ // 4].abs().sum()
    ) > 0.01


def test_branches_take_their_share_on_the_way_down():
    # The branches have waveforms of their own, so their shares hold for the mean over the beat.
    flow = _served("net")["volume_flow_ml_s"].mean(0)
    # ``vessel_anatomy.aortic_net``: 16 parts of the mesenteric artery run down through the whole slab, beside
    # the 36 of the aorta, of which the kidneys take 23.
    assert flow[0] / flow[-1] == pytest.approx((13 + 16) / (36 + 16), abs=1e-3)
    assert "volume_flow_ml_s" not in _served("tubes")


@pytest.mark.parametrize(
    ("case", "shape"), [("tubes", ()), ("net", ()), ("walls", (T,)), ("both", (T,))]
)
def test_moving_walls_give_the_masks_a_phase_axis_and_nothing_else_does(case, shape):
    item = _served(case)
    assert item["vessel_mask"].shape == (*shape, N, N, NZ)
    assert item["inlet_mask"].shape == (3, *shape, N, N, NZ)
    assert item["velocity"].shape == (3, T, N, N, NZ)


def test_the_lumen_is_widest_in_systole():
    area = _served("walls")["inlet_mask"].sum((0, 2, 3, 4))
    strain = json.loads(_served("walls")["metadata"]["blood"])["wall_strain"]["aorta"]
    assert area.argmax() <= 1 and 1.0 < area.max() / area.min() < (1 + strain) ** 2 + 1e-3


@pytest.mark.parametrize(
    ("case", "off"),
    [("net", "tubes"), ("walls", "tubes"), ("reversal", "tubes"), ("turbulent", "jet")],
)
def test_an_option_changes_blood_and_leaves_the_tissue(case, off):
    on, plain = _served(case)["image_ref"], _served(off)["image_ref"]
    scale = _served(case)["scale"] / _served(off)["scale"]
    change = (on * scale - plain).abs().amax((0, 1))
    near = torch.nn.functional.max_pool3d(
        sum(m.reshape(-1, N, N, NZ).amax(0) for m in (_served(case)["vessel_mask"], _served(off)["vessel_mask"]))[None],
        9, stride=1, padding=4,
    )[0] > 0  # fmt: skip
    assert change[near].max() > 0.02 * plain.abs().max()
    assert change[~near].square().sum() < 0.05 * change.square().sum()


def test_turbulence_serves_its_spread():
    item = _served("turbulent")
    assert item["velocity_spread"].shape == (T, N, N, NZ)
    assert item["velocity_spread"].max() > 0.1 and "velocity_spread" not in _served("jet")
    assert torch.equal(item["velocity"], _served("jet")["velocity"])


def test_turbulence_takes_the_signal_that_its_spread_says():
    """A normal spread ``s`` of velocities leaves ``exp(-(pi s / venc)^2 / 2)`` of an encoded image,
    against its reference."""
    on, off = _served("turbulent"), _served("jet")
    full = on["vessel_mask"].bool() & (on["velocity_spread"][0] > 0.15)
    ratio = [(i["image_ref"][:, 0].abs()) for i in (on, off)]
    left = ((ratio[0][3] / ratio[0][0]) / (ratio[1][3] / ratio[1][0]))[full]
    want = torch.exp(-((math.pi * on["velocity_spread"][0] / on["venc"][2]) ** 2) / 2)[full]
    assert full.sum() > 20
    assert left.median() == pytest.approx(float(want.median()), abs=0.02)
    assert want.median() < 0.98


def test_a_patient_without_the_stenosis_has_no_turbulence():
    block = {"heart_phases": 1, "jet": JET | {"share": 0.5}, "vessel_physics": {"turbulence": True}}
    facts = [slab_record(_config(block), "abdomen", seed)["blood"] for seed in range(12)]
    assert {f["turbulence"] for f in facts} == {True, False}
    assert all(f["turbulence"] is (f["stenosis"] is not None) for f in facts)
    healthy = next(seed for seed, f in enumerate(facts) if not f["turbulence"])
    spread = _item(block, patient=healthy)["velocity_spread"]
    assert spread.shape == (1, N, N, NZ) and not spread.any()


def test_reversed_blood_runs_back():
    aorta = _through(_served("reversal"), "inlet_mask")[1]
    drawn = json.loads(_served("reversal")["metadata"]["blood"])["vessels_cm_s"]["aorta"]
    assert 20 <= drawn["reversal"] <= 30
    assert aorta[0] < 0 < aorta[1]  # down in systole, back up after it


def test_a_wave_of_the_config_is_the_speed_of_the_blood():
    item, config = _served("wave"), _config({"speeds": {"aorta": SPEED | {"wave": WAVE}}})
    drawn = json.loads(item["metadata"]["blood"])["vessels_cm_s"]["aorta"]
    plain = _config({"speeds": {"aorta": SPEED}}).phase_contrast
    one, two = (blood_of(r, "abdomen", 3).speeds["aorta"] for r in (plain, config.phase_contrast))
    assert (one.systolic_cm_s, one.diastolic_cm_s) == (two.systolic_cm_s, two.diastolic_cm_s)
    low, top = drawn["diastolic"], drawn["systolic"]
    at = np.interp((np.arange(T) + 0.5) / T, np.arange(5) / 4, [*WAVE, WAVE[0]])
    aorta = _through(item, "inlet_mask")[1].numpy()
    np.testing.assert_allclose(
        aorta / aorta[0], (low + (top - low) * at) / (low + (top - low) * at[0]), rtol=1e-4
    )


def test_a_patient_has_the_same_vessels_on_every_scanner_and_others_differ():
    block = {"vessel_physics": {"branching": True, "walls": True}}
    config = _config(block)
    row = [slab_record(config, "abdomen", seed)["blood"] for seed in (3, 3, 4)]
    assert row[0] == row[1] and row[0]["wall_strain"] != row[2]["wall_strain"]
    assert row[0]["net"] == "aorta"
    fixed = _config({"vessel_physics": {"walls": {"aorta": 0.1}}})
    assert slab_record(fixed, "abdomen", 3)["blood"]["wall_strain"] == {"aorta": 0.1}


def test_a_reversal_moves_no_other_draw():
    speeds = {"aorta": SPEED}
    plain = _config({"speeds": speeds, "speed_scale": [0.8, 1.2]}).phase_contrast
    back = {"aorta": SPEED | {"reversal_cm_s": [20, 30]}}
    on = _config({"speeds": back, "speed_scale": [0.8, 1.2]}).phase_contrast
    one, two = (blood_of(r, "abdomen", 7).speeds for r in (plain, on))
    assert one["vena_cava"] == two["vena_cava"]
    assert one["aorta"].systolic_cm_s == two["aorta"].systolic_cm_s
    assert (one["aorta"].shape, two["aorta"].shape) == ("pulse", "triphasic")


def test_layers_thinner_than_a_partition_keep_its_grid_and_its_flow():
    slab = {"partitions": NZ // 2, "slice_mm": 5.0, "layers_per_partition": 2}
    item = _item({"heart_phases": 1, "volume": slab, "vessel_physics": {"branching": True}})
    assert item["velocity"].shape == (3, 1, N, N, NZ // 2)
    z, got = _through(item, "inlet_mask")
    assert torch.allclose(got, item["volume_flow_ml_s"][:, z], rtol=1e-3)


def test_phases_that_share_a_readout_share_its_noise():
    """120 phases of one beat of 1 s and one line of 32 ms at a time: neighbours take the same readout."""
    noise = torch.randn(2, 3, 3, 1, 4, 5, dtype=torch.complex64)
    readouts = torch.tensor([[[0, 1, 2, -1]], [[0, 4, 2, -1]], [[6, 1, 2, -1]]])  # [T, kz, ky]
    got = physics.share_noise(noise, readouts)
    for t, kz, ky in torch.cartesian_prod(torch.arange(3), torch.arange(1), torch.arange(4)):
        first = int((readouts[:, kz, ky] == readouts[t, kz, ky]).nonzero()[0])
        assert torch.equal(got[:, :, t, kz, ky], noise[:, :, first, kz, ky])


@pytest.mark.parametrize(("views", "shared"), [(1, False), (16, True)])
def test_a_scan_over_real_beats_has_the_noise_of_its_readouts(views, shared):
    """A line is read again after ``views`` times 32 ms: 16 leave two readouts of it to a beat of about a
    second, so that some of the four phases share one; with 1 every phase has its own."""
    quiet, loud = (_item({"views": views}, snr0=s) for s in (1e9, 30.0))
    noise = loud["input"] * loud["scale"] - quiet["input"] * quiet["scale"]
    lines = noise.abs().amax((0, 1, 3))  # [T, ky, kz]
    assert lines.min() > 0
    same = [
        ((noise[:, :, a] - noise[:, :, b]).abs().amax((0, 1, 2)) < 1e-3 * lines[a]).float().mean()
        for a in range(T)
        for b in range(a)
    ]
    assert (max(same) > 0.5) if shared else (max(same) == 0)


def test_more_lines_than_a_beat_has_time_for_are_refused_before_any_step():
    with pytest.raises(ValueError, match="too short for"):
        _item({"views": 200})


def test_a_patient_that_moves_with_the_blood():
    errors = {"motion": {"kind": "step", "translation_mm": 4.0, "rotation_deg": 3.0}}
    item = _item({"heart_phases": 1}, preset={"errors": errors})
    still = _item({"heart_phases": 1})
    assert torch.equal(item["velocity"], still["velocity"])
    assert torch.allclose(item["image_ref"] * item["scale"], still["image_ref"] * still["scale"])
    change = (item["input"] * item["scale"] - still["input"] * still["scale"]).norm()
    assert change > 0.05 * (still["input"] * still["scale"]).norm()
