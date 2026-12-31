"""Protocols played by the sequence engine through the route's item builder. SIMULATED."""

import math
from collections import namedtuple
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_play
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

N = 32
PROTOCOLS = {
    "t1w": {"tr_ms": 600, "te_ms": 20},
    "gre": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 6, "flip_deg": 40},
    "ir": {"family": "inversion_recovery", "tr_ms": 2500, "te_ms": 20, "ti_ms": 500},
    "tse": {"family": "fast_spin_echo", "tr_ms": 3000, "te_ms": 60, "echo_train": 8, "echo_spacing_ms": 10},
    "epi": {"family": "echo_planar", "tr_ms": 3000, "te_ms": 30, "dwell_us": 10.0},
}  # fmt: skip
QUIET = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}
SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}


def _scanner(protocols, serves_kspace=False, matrix=N, item="scan", r2_prime=None, gib=None, **scanners):
    config = ScannerTwinConfigSchema(
        matrix=matrix,
        patients=["brain/tumour"],
        protocols=protocols,
        protocol_of={"brain": list(protocols)},
        scanners=scanners or {"a": QUIET},
        item=item,
        r2_prime=r2_prime,
        play_memory_gib=gib,
    )
    return TwinScanner(config, serves_kspace=serves_kspace)


def _build(protocols, name, preset="a", **kw):
    return _scanner(protocols, **kw).build(name, preset=preset, **SEEDS)


@pytest.mark.parametrize("name", ["gre", "ir", "tse", "epi"])
def test_a_played_family_images_the_target_and_says_how_it_was_acquired(name):
    row: dict[str, Any] = PROTOCOLS[name]
    item = _build({name: row}, name)
    assert item["input"].shape == item["target"].shape == (1, N, N) and item["mask"].all()
    assert (item["input"] - item["target"]).abs().max() < 2e-3  # no noise, no line dropped
    flip = row.get("flip_deg", 90)
    want = [row["tr_ms"] / 1e3, row["te_ms"] / 1e3, row.get("ti_ms", 0) / 1e3, math.radians(flip)]
    got = item["acquisition_vector"][0]
    assert item["acquisition_vector"].shape == (1, 12) and got.dtype == torch.float32
    torch.testing.assert_close(got[:4], torch.tensor(want), atol=1e-4, rtol=1e-4)
    assert got[4] < 0.005 and got[5:8].tolist() == [7.0, 7.0, 5.0]
    assert got[8] == 3.0 and got[9] == pytest.approx(math.log10(3))
    assert got[11] == pytest.approx({"tse": 0.08, "epi": 0.32}.get(name, 0.01))


def test_a_played_spin_echo_is_the_closed_form_one(monkeypatch):
    """Concomitant fields need the engine; at 11.7 T and with these gradients they are nothing."""
    calls = []
    play = _scanner_twin_play.played_acquisition
    monkeypatch.setattr(
        "spectramr.data.plane.datasets._scanner_twin_item.played_acquisition",
        lambda *a, **k: calls.append(1) or play(*a, **k),
    )
    noisy = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "coils": {"kind": "seeded"}}
    protocols = {"t1w": PROTOCOLS["t1w"]}
    a = _build(protocols, "t1w", a=noisy | {"field_t": 11.7})
    assert not calls
    b = _build(protocols, "t1w", a=noisy | {"field_t": 11.7, "concomitant": True})
    assert calls and torch.equal(a["mask"], b["mask"])
    # The closed form spoils between repetitions; the engine keeps what CSF still has after a TR.
    want, got = (i["target"] * i["scale"] for i in (a, b))
    assert (got - want).norm() < 0.01 * want.norm()
    torch.testing.assert_close(a["acquisition_vector"], b["acquisition_vector"], atol=2e-3, rtol=0)
    # One noise level, two draws.
    noise = [(i["input"] - i["target"]).std() for i in (a, b)]
    assert float(noise[0] / noise[1]) == pytest.approx(1, abs=0.15)


def test_the_declared_noise_is_the_noise_of_a_played_scan():
    protocols = {"gre": PROTOCOLS["gre"]}
    preset = QUIET | {"snr0": {"brain": 10.0}}
    item = _build(protocols, "gre", serves_kspace=True, a=preset)
    off = item["input"] - item["target"]
    level = torch.view_as_real(off).std()
    assert float(level / item["acquisition_vector"][0, 10]) == pytest.approx(1, abs=0.05)


def test_a_coarse_played_scan_is_the_centre_of_the_fine_one():
    row = PROTOCOLS["gre"] | {"te_ms": 8, "dummies": 60}
    fine = _build({"gre": row}, "gre", matrix=64)
    coarse = _build({"gre": row | {"matrix": 32}}, "gre", matrix=64)
    assert coarse["mask"].sum() == 32 * 32 and coarse["mask"][0, 16:48, 16:48].all()
    want = (coarse["mask"] * fine["measured_kspace"] * fine["scale"])[..., 16:48, 16:48]
    got = (coarse["measured_kspace"] * coarse["scale"])[..., 16:48, 16:48]
    # The readout of the fine one starts earlier: T2* and the approach to the steady state differ.
    assert (got - want).abs().norm() < 0.03 * want.abs().norm()
    assert coarse["acquisition_vector"][0, 5] == 2 * fine["acquisition_vector"][0, 5]


def test_scans_of_a_session_share_the_coils_and_a_file_plays_as_its_family(tmp_path):
    protocols = {"t1w": PROTOCOLS["t1w"], "gre": PROTOCOLS["gre"]}
    one = {"item": "session", "r2_prime": "off"}  # unset, a file is not known to be a gradient echo
    scanner = _scanner(protocols, **one)
    text, _ = scanner.encoded("brain", "gre", 5.0, N)
    (tmp_path / "own.seq").write_text(text)
    session = scanner.build("session", preset="a", **SEEDS)
    assert session["acquisition_vector"].shape == (2, 12)
    rows = session["acquisition_params"]
    assert "family" not in rows[0] and rows[1]["family"] == "gradient_echo"
    both = protocols | {"gre": {"file": str(tmp_path / "own.seq")}}
    again = _scanner(both, **one).build("session", preset="a", **SEEDS)
    torch.testing.assert_close(again["input"], session["input"])
    torch.testing.assert_close(again["acquisition_vector"], session["acquisition_vector"])


_OFF_GRID = {
    "spokes": {"family": "radial", "golden_angle": True, "spokes": 64},
    "half": {"family": "radial", "half_spokes": True, "selective": False, "te_ms": 1.2},
    "spiral": {"family": "spiral", "interleaves": 8, "dwell_us": 5.0, "max_slew_t_m_s": 120.0},
}


@pytest.mark.parametrize(("name", "readouts"), [("spokes", 64), ("half", 101), ("spiral", 8)])
def test_a_trajectory_off_the_grid_images_the_patient_and_keeps_every_nth_readout(name, readouts):
    row = PROTOCOLS["gre"] | _OFF_GRID[name] | {"recon": "least_squares"}
    presets = {"a": QUIET, "b": QUIET | {"acceleration": 2.0}}
    scanner = _scanner({name: row}, **presets)
    assert scanner.encoded("brain", name, 5.0, N)[1].readouts == readouts
    ((_, _, lines),) = scanner.plays("brain", name, "b", 5)[1]
    assert lines == list(range(lines[0], readouts, 2)) and lines[0] in (0, 1)
    full, half = (scanner.build(name, preset=k, **SEEDS) for k in presets)
    assert (full["input"] - full["target"]).abs().max() < 2e-3
    assert 0.7 < full["mask"].mean() < 0.85 and half["mask"].mean() < full["mask"].mean()  # a disc
    assert (half["input"] - half["target"]).norm() > 0.1 * half["target"].norm()
    adjoint = _build({name: row | {"recon": "gridding"}}, name)  # the default
    # Each item is scaled by its own input.
    off = (adjoint["input"] * adjoint["scale"] - full["input"] * full["scale"]) / full["scale"]
    assert 0.02 < off.norm() / full["input"].norm() < 0.3
    ends = [i["target"] * i["scale"] for i in (adjoint, full)]  # the target is made as the input is
    assert 0 < (ends[0] - ends[1]).norm() / ends[1].norm() < 0.3
    gre = _build({"gre": PROTOCOLS["gre"]}, "gre")
    pair = torch.stack([(i["target"] * i["scale"]).flatten() for i in (full, gre)])
    assert torch.corrcoef(pair)[0, 1] > 0.8  # a disc of a square at 32 x 32


def test_reversible_dephasing_takes_what_the_table_says_from_a_gradient_echo_at_its_echo():
    pytest.importorskip("spectramr_io.functional_tissue")
    row = PROTOCOLS["gre"] | {"te_ms": 30, "tr_ms": 100}
    plain = _scanner({"gre": row}, a=QUIET)
    state = plain.config.model_dump()
    maps = plain.render("brain/tumour", SEEDS["patient_seed"])
    white = (maps.labels == maps.label_names.index("white_matter")).float()[None]
    inside = torch.nn.functional.avg_pool2d(white, maps.oversample) > 0.99
    level = {}
    for key, table in {"off": "off", "table": {}, "own": {"white_matter": 20.0}}.items():
        scanner = TwinScanner(ScannerTwinConfigSchema(**state | {"r2_prime": table}))
        item = scanner.build("gre", preset="a", **SEEDS)
        level[key] = float((item["target"] * item["scale"])[inside].mean())
    assert level["table"] / level["off"] == pytest.approx(math.exp(-0.030 * 3.0), rel=0.02)
    assert level["own"] / level["off"] == pytest.approx(math.exp(-0.030 * 20.0), rel=0.05)


def test_a_spin_echo_states_one_protocol_whether_scanned_or_played():
    """Collation of a batch from two scanners compares these rows exactly."""
    row = {"tr_ms": 4000, "te_ms": 90, "min_amplitude": 0.01}
    protocols = {"b0": row, "b1000": row | {"b_value": 1000}}
    presets = {"a": QUIET, "b": QUIET | {"acceleration": 2.0, "concomitant": True}}
    scanner = _scanner(protocols, item="session", **presets)
    a, b = (scanner.build("session", preset=k, **SEEDS)["acquisition_params"] for k in presets)
    assert a == b


def test_a_file_that_leaves_the_grid_of_the_config_is_refused(tmp_path):
    text, _ = _scanner({"gre": PROTOCOLS["gre"]}).encoded("brain", "gre", 5.0, N)
    (tmp_path / "own.seq").write_text(text)
    with pytest.raises(ValueError, match=r"protocols\.gre: .* beyond the k-space"):
        _build({"gre": {"file": str(tmp_path / "own.seq"), "matrix": 16}}, "gre")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", ["gre", "tse", "epi"])
def test_cuda_plays_the_cpu_items_without_noise(name):
    protocols = {name: PROTOCOLS[name]}
    preset = QUIET | {
        "field_t": 0.064,
        "b0_axis": "x",
        "concomitant": True,
        "coils": {"kind": "solenoid"},
    }
    host = _build(protocols, name, a=preset)
    scanner = _scanner(protocols, a=preset)
    scanner.device = torch.device("cuda")
    item = scanner.build(name, preset="a", **SEEDS)
    assert item["target"].is_cuda and item["input"].is_cuda
    assert (item["target"].cpu() - host["target"]).abs().max() < 1e-4


@pytest.mark.parametrize("name", ["gre", "tse"])
def test_a_still_moving_play_is_the_still_play_of_the_two_pools_of_a_fatty_liver(name):
    """Water and fat share one slice, so no layer is offset along z, where concomitant fields act."""
    motion = pytest.importorskip("spectramr_io.patient_motion")
    config = ScannerTwinConfigSchema(
        matrix=N,
        patients=["abdomen/fatty_liver"],
        protocols={name: PROTOCOLS[name]},
        protocol_of={"abdomen": [name]},
    )
    scanner = TwinScanner(config)
    maps = scanner.render("abdomen/fatty_liver", 3)
    assert len(maps.layers) == 2
    code = scanner.encoded("abdomen", name, maps.slice_mm, N)[1]
    plain = pytest.importorskip("spectramr_io.scanner_twin").ScannerCondition(
        3.0, 2, coil_seed=1, concomitant=True
    )
    clean = _scanner_twin_play.play_clean(code, maps, plain, N, 0.0, {"min_amplitude": 0.01})
    moved = motion.play_moving(
        code.sequence, lambda phase: maps, plain, motion.Physiology(), noise_seed=None,
        matrix=(N, N), offset_mm=0.0, min_amplitude=0.01,
    )  # fmt: skip
    assert torch.equal(moved.signal, clean.signal)


def test_measured_layers_are_stacked_and_pools_are_not(monkeypatch):
    offsets, out = [], namedtuple("Out", "signal noise_std")

    def play(seq, layer, scanner, *, offset_mm, **kw):
        offsets.append(offset_mm)
        return out(torch.zeros(1), None)

    monkeypatch.setattr(_scanner_twin_play, "_engine", lambda: SimpleNamespace(play=play))
    monkeypatch.setattr(_scanner_twin_play, "replace", lambda out, **kw: out._replace(**kw))
    for record in ({"source": "measured"}, {"anatomy": "abdomen"}):
        layers = [SimpleNamespace(record=record)] * 2
        maps = SimpleNamespace(layers=layers, slice_mm=5.0)
        _scanner_twin_play.play_clean(SimpleNamespace(sequence=None), maps, None, N, 1.0, {})
    assert offsets == [-0.25, 2.25, 1.0, 1.0]


def test_a_memory_limit_holds_for_an_item_and_changes_no_image(monkeypatch):
    from spectramr_io import play_memory as library

    seen = []
    inside = library.play_memory

    def spied(gib):
        seen.append(gib)
        return inside(gib)

    monkeypatch.setattr(library, "play_memory", spied)
    limited = _build({"gre": PROTOCOLS["gre"]}, "gre", gib=0.25)["input"]
    # The item, and the scan within it, which the scan agent asks for on its own.
    assert seen == [0.25, 0.25]
    free = _build({"gre": PROTOCOLS["gre"]}, "gre")["input"]
    assert len(seen) == 2
    torch.testing.assert_close(limited, free, rtol=1e-4, atol=1e-5)
