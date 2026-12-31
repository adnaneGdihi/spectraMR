"""The options of ``data.scanner_twin.functional`` reach the library, and the served truth is that of the
run that was played. All data is SIMULATED."""

import copy
from typing import Any

import pytest
import torch

library = pytest.importorskip(
    "spectramr_io.functional_series", reason="needs a spectramr_io with BOLD runs"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema  # noqa: E402
from spectramr.data.plane.datasets import scanner_twin  # noqa: E402, F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner  # noqa: E402
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind  # noqa: E402

N, T = 32, 12
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77, "dwell_us": 8.0}
REST = {"kind": "rest", "networks": 2}


def _config(functional: dict[str, Any], **over: Any):
    row: dict[str, Any] = {
        "item": "series",
        "patients": ["brain/healthy"],
        "protocols": {"bold": EPI},
        "protocol_of": {"brain": ["bold"]},
        "scanners": {
            "a": {
                "snr0": {"brain": 50.0},
                "acceleration": 1.0,
                "b0_hz_max": 0.0,
                "b1_range": [1, 1],
            }
        },
        "corrects": ["noise"],
        "functional": {
            "volumes": T,
            "paradigm": {"kind": "blocks", "on_s": 8.0, "off_s": 8.0},
            **functional,
        },
    }
    return ScannerTwinConfigSchema(matrix=N, fov_mm={"brain": 224.0}, **copy.deepcopy(row | over))


def _item(config, monkeypatch, device="cpu"):
    """The item, and the arguments and result of the library's first series, the input."""
    calls = []
    real = library.functional_series

    def spy(*args, **kw):
        calls.append((args, kw, real(*args, **kw)))
        return calls[-1][2]

    monkeypatch.setattr(library, "functional_series", spy)
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    item = item_kind("series").build(
        scanner, protocol="bold", patient_class="brain/healthy", preset="a",
        patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip
    return item, calls


OPTIONS = {
    "default": {},
    "published amplitude": {"amplitude_per_s": "published"},
    "relative": {"regions": 3, "relative_amplitudes": [1.0, -0.45, 0.5]},
    "spread": {"amplitude_spread": [0.2, 0.3]},
    "veins": {"veins": {}},
    "response": {"hrf": "published"},
    "networks": {"networks": ["motor", "visual"], "outside": "move"},
    "networks of a rest": {
        "networks": ["default_mode", "visual"], "outside": "move", "reach_mm": 15,
        "paradigm": REST | {"between": -0.5},
    },
    "rest": {"paradigm": REST},
    "two conditions": {
        "paradigm": {
            "kind": "schedule",
            "conditions": [
                {"onsets_s": [0, 12], "durations_s": 1.0}, {"onsets_s": [6], "durations_s": 2.0}
            ],
        },
        "relative_amplitudes": [1.0, 0.5, 2.0],
    },
}  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPTIONS)
def test_the_served_amplitude_is_the_one_that_was_played(name, device, monkeypatch):
    """Against the library's map, and against the change of R2* that the courses of the run hold."""
    item, calls = _item(_config(OPTIONS[name]), monkeypatch, device)
    (_, _, _, spec), _, run = calls[0]
    assert item["amplitude_per_s"].shape == (item["design"].shape[-1], N, N)
    torch.testing.assert_close(
        item["amplitude_per_s"].sum(0), run.amplitude_per_s[0], atol=1e-5, rtol=1e-5
    )
    follows = spec.conditions(spec.region_count)
    for q, k in enumerate(follows):
        inside = run.region_fraction[q, 0] > 0.99
        if not inside.any() or spec.paradigm.__class__.__name__ == "Rest":
            continue
        # What was played in a region: its course over the regressor of its condition.
        design, course = item["design"][:, k], item["courses"][:, q]
        size = float((design @ course) / (design @ design))
        assert float(item["amplitude_per_s"][k][inside].mean()) == pytest.approx(size, rel=0.12)


def test_the_options_change_what_is_served(monkeypatch):
    rest, calls = _item(_config(OPTIONS["networks of a rest"]), monkeypatch)
    count = rest["courses"].shape[-1]
    assert calls[0][0][3].radius_mm == 15
    assert rest["correlation"].shape == (count, count) and rest["correlation"][0, -1] < 0
    plain, _ = _item(_config({}), monkeypatch)
    assert "correlation" not in plain and "vein_fraction" not in plain
    assert plain["percent_change"].shape == (1, N, N) and plain["percent_change"].amax() > 0
    veins, _ = _item(_config(OPTIONS["veins"]), monkeypatch)
    assert veins["vein_fraction"].amax() > 0
    fall, _ = _item(_config(OPTIONS["relative"]), monkeypatch)
    assert fall["percent_change"].amin() < 0 < fall["percent_change"].amax()


@pytest.mark.parametrize("kind", ["walk", "adults", "children"])
def test_the_head_moves_as_the_group_says(kind, monkeypatch):
    nuisance = {"motion": {"kind": kind, "step_mm": 0.05, "step_deg": 0.05}}
    item, calls = _item(_config({"nuisance": nuisance}, corrects=["motion"]), monkeypatch)
    motion = calls[0][1]["nuisance"].motion
    assert motion.kind == ("walk" if kind == "walk" else "returns")
    if kind != "walk":
        assert motion == type(motion).published(kind)
    assert calls[1][1]["nuisance"].motion is None and item["motion"].any()


def test_published_nuisances_and_what_the_target_lacks(monkeypatch):
    config = _config({"nuisance": "published"}, corrects=["physiology", "motion"])
    _, calls = _item(config, monkeypatch)
    run, still = (kw["nuisance"] for _, kw, _ in calls)
    assert run.noise is not None and run.respiration_b0_hz > 0 and run.motion is not None
    assert still.noise is None and still.respiration_b0_hz == 0 and still.motion is None
    assert still.drift_hz == run.drift_hz > 0
    named = {"noise": {"ratio": "gonzalez_castillo_2011", "cycle_length_mm": 9.0}}
    _, calls = _item(_config({"nuisance": named}, corrects=["physiology"]), monkeypatch)
    noise = calls[0][1]["nuisance"].noise
    assert noise.ratio == "gonzalez_castillo_2011" and noise.cycle_length_mm == 9.0


@pytest.mark.parametrize(("given", "method"), [(None, "shared"), ("tissues", "tissues")])
def test_a_series_plays_its_poses_together_unless_told(given, method, monkeypatch):
    over = {} if given is None else {"play_sum": given}
    _, calls = _item(_config({}, **over), monkeypatch)
    assert [kw["method"] for _, kw, _ in calls] == [method, method]


def test_the_named_dephasing_reaches_the_run(monkeypatch):
    seen = {}
    for given in (None, "assumed", "off"):
        item, calls = _item(_config({}, r2_prime=given), monkeypatch)
        assert [kw.get("r2_prime") for _, kw, _ in calls] == [
            False if given == "off" else given
        ] * 2
        seen[given] = float(item["scale"])
    # Less dephasing leaves more signal: cortex 6.7 and 4.0 1/s at 3 T, then none.
    assert seen[None] < seen["assumed"] < seen["off"]


def test_a_node_outside_the_slices_is_refused_or_left_out(monkeypatch):
    with pytest.raises(ValueError, match="left_motor"):
        _item(_config({"networks": ["motor"]}), monkeypatch)
    both = {"networks": ["motor", "visual"], "outside": "drop", "slices": 4, "slice_mm": 10.0}
    _, calls = _item(_config(both), monkeypatch)
    assert calls[0][0][3].radius_mm is None
    held = calls[0][2].region_fraction.flatten(1).amax(1) > 0
    assert not held[:2].any() and held[2:].any()


SHORT = {"bold": EPI | {"dwell_us": 4.0, "te_ms": 16}}


@pytest.mark.parametrize("device", DEVICES)
def test_a_balloon_serves_the_blood_behind_the_response(device, monkeypatch):
    item, calls = _item(_config({"balloon": {"flow_change": 0.6}}), monkeypatch, device)
    assert [kw["balloon"].flow_change for _, kw, _ in calls] == [0.6, 0.6]
    flow, volume, dark = (item[k] for k in ("blood_flow", "blood_volume", "deoxyhaemoglobin"))
    assert flow.shape == volume.shape == dark.shape == item["courses"].shape
    # The response of a block may pass its sustained level, 1.6, before it settles.
    assert 1.3 < float(flow.max()) < 1.8 and 1 < float(volume.max()) < float(flow.max())
    assert float(dark.min()) < 0.95
    plain, _ = _item(_config({}), monkeypatch, device)
    assert "blood_flow" not in plain and not torch.equal(plain["target"], item["target"])


@pytest.mark.parametrize("device", DEVICES)
def test_every_echo_is_served_and_later_ones_change_more(device, monkeypatch):
    times = [16, 42, 68]
    config = _config({"echo_times_ms": times}, protocols=SHORT)
    item, _ = _item(config, monkeypatch, device)
    assert item["input"].shape == item["target"].shape == (3 * T, N, N)
    torch.testing.assert_close(item["te_s"].cpu(), torch.tensor(times) * 1e-3)
    level = item["target"].reshape(3, T, N, N).mean((1, 2, 3))
    assert level[0] > level[1] > level[2]
    change = item["percent_change"].amax((1, 2))
    assert change.shape == (3,) and change[0] < change[1] < change[2]
    one, _ = _item(_config({}, protocols=SHORT), monkeypatch, device)
    torch.testing.assert_close(item["target"][:T] * item["scale"], one["target"] * one["scale"])


def test_a_spin_echo_run_and_its_veins(monkeypatch):
    protocols = {"bold": EPI | {"family": "spin_echo_planar", "te_ms": 80}}
    changes = {}
    for ratio in (0.0, 3.0):
        config = _config({"veins": {"spin_echo": ratio}}, protocols=protocols)
        item, _ = _item(config, monkeypatch)
        changes[ratio] = float(item["percent_change"].amax())
    assert 0 < changes[0.0] < changes[3.0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_painted_vein_drains_the_region_near_it(device, monkeypatch):
    functional = {"networks": ["visual"], "outside": "move"}
    plain, _ = _item(_config(functional), monkeypatch, device)
    veins = {"vessels": ["sagittal_sinus"], "reach_mm": 25}
    item, calls = _item(_config(functional | {"veins": veins}), monkeypatch, device)
    assert "sagittal_sinus" in calls[0][0][0][0].record["vessel_paths"]
    assert item["vein_fraction"].amax() > 0.5
    # At the back of the head, where the sinus runs.
    row = item["vein_fraction"][0].sum(1).argmax()
    assert row > 0.75 * N or row < 0.25 * N
    assert item["percent_change"].amax() > plain["percent_change"].amax()
