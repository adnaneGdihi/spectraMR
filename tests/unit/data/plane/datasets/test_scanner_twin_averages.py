"""Signal averages: noise, motion between the repetitions, and the scan time. SIMULATED."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr_io.patient_motion import Breathing, Heartbeat, Physiology

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_conditions as conditions
from spectramr.data.plane.datasets._scanner_twin_averages import Repeat
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/healthy"}
SPIN_ECHO = {"tr_ms": 500, "te_ms": 20}
GRADIENT_ECHO = {"family": "gradient_echo", "tr_ms": 20, "te_ms": 5, "flip_deg": 15}
FINE = {"digitiser": {"bits": 24, "fill": 0.8}}
STILL = {"kind": "drift", "translation_mm": 1e-6, "rotation_deg": 0.0}


def _scanner(averages, protocol=SPIN_ECHO, item="scan", snr=12.0, matrix=16, **preset):
    names = ("p", "q") if item == "session" else ("p",)
    config = ScannerTwinConfigSchema(
        matrix=matrix, item=item, patients=["brain/healthy"],
        protocols={k: protocol | {"averages": averages} for k in names},
        protocol_of={"brain": list(names)},
        scanners={"a": {"snr0": {"brain": snr}, "acceleration": 1.0} | preset},
    )  # fmt: skip
    return TwinScanner(config)


def _item(*args, **kw):
    item = _scanner(*args, **kw).build("p", preset="a", **SEEDS)
    return {k: item[k] * item["scale"] for k in ("measured_kspace", "target")}


def _noise(averages, **kw):
    """The noise of a scan: what differs from the scan of a receiver without any."""
    noisy, clean = _item(averages, **kw), _item(1, **(kw | {"snr": 1e7}))
    return (noisy["measured_kspace"] - clean["measured_kspace"]).abs().square().mean().sqrt()


@pytest.mark.parametrize("protocol", [SPIN_ECHO, GRADIENT_ECHO], ids=["closed_form", "played"])
def test_averages_alone_are_a_scan_of_the_root_of_them_times_the_signal_to_noise(protocol):
    averaged, better = _item(9, protocol), _item(1, protocol, snr=36.0)
    torch.testing.assert_close(averaged["measured_kspace"], better["measured_kspace"])
    torch.testing.assert_close(averaged["target"], _item(1, protocol)["target"])


@pytest.mark.parametrize(
    "preset",
    [{}, FINE, {"errors": {"motion": STILL}}, {"artefacts": {"emi": 1e-9}}],
    ids=["nothing", "converter", "motion", "artefact"],
)
def test_the_noise_falls_by_the_square_root_whichever_way_it_is_simulated(preset):
    ratio = _noise(1, **preset) / _noise(4, **preset)
    # 4 coils x 16 x 16 complex samples: each level is known to about 2 percent.
    assert float(ratio) == pytest.approx(2.0, rel=0.1)


def test_the_noise_level_the_item_states_is_that_of_the_average():
    for preset in ({}, FINE):
        one, many = (
            _scanner(n, item="session", **preset).build("session", preset="a", **SEEDS)
            for n in (1, 16)
        )
        std = [i["acquisition_vector"][0, 10] * i["scale"] for i in (one, many)]
        assert float(std[0] / std[1]) == pytest.approx(4.0, rel=1e-5)
        assert many["acquisition_params"][0]["averages"] == 16
        assert "averages" not in one["acquisition_params"][0]


def _ghost(averages, motion):
    moved, still = (
        _item(n, snr=1e6, errors={"motion": m})["measured_kspace"]
        for n, m in ((averages, motion), (1, STILL))
    )
    return float((moved - still).norm() / still.norm())


def test_a_patient_who_jitters_blurs_less_when_averaged_but_never_as_one_who_is_still():
    motion = {"kind": "jitter", "translation_mm": 4.0, "rotation_deg": 0.0}
    one, many = _ghost(1, motion), _ghost(6, motion)
    assert 0.01 < many < 0.7 * one


def test_a_drift_runs_once_through_all_the_repetitions():
    row = SimpleNamespace(kind="drift", translation_mm=2.0, rotation_deg=1.0, through_plane=False)
    move, turn = conditions._poses(row, 40, 7)
    parts = [Repeat(i, 4, 7, {}).part_of((move, turn)) for i in range(4)]
    for whole, column in ((move, 0), (turn, 1)):
        np.testing.assert_array_equal(np.concatenate([p[column] for p in parts]), whole)
    means = [p[0][:, 0].mean() for p in parts]
    assert np.all(np.diff(means) > 0) or np.all(np.diff(means) < 0)


def test_each_repetition_is_given_its_own_part_of_the_motion():
    scanner = _scanner(3, errors={"motion": {"kind": "drift", "translation_mm": 3.0}})
    seen, scan = [], scanner._scan

    def watch(anatomy, protocol, maps, condition, lines, noise):
        seq = scanner.sequence(anatomy, protocol, maps.slice_mm, lines)[1]
        motion = conditions.input_errors(condition, seq, noise).errors.motion
        seen.append((noise, np.asarray(motion.translation_mm)[:, 0]))
        return scan(anatomy, protocol, maps, condition, lines, noise)

    scanner._scan = watch
    scanner.build("p", preset="a", **SEEDS)
    assert len({noise for noise, _ in seen}) == 3
    course = np.concatenate([x for _, x in seen])
    steps = np.diff(course)
    np.testing.assert_allclose(steps, steps[0], rtol=1e-3)  # one line, centred on the mean pose
    assert abs(course.mean()) < 1e-3 * abs(course).max()


def test_the_body_goes_on_where_the_last_repetition_left_it():
    at = Physiology(Breathing(4.0, 0.25), Heartbeat(800.0, 0.5))
    later = Repeat(2, 4, 0, {}).later(at, SimpleNamespace(duration_s=5.0))
    assert later.breathing.start == pytest.approx((0.25 + 10.0 / 4.0) % 1)
    assert later.heartbeat.start == pytest.approx((0.5 + 10.0 / 0.8) % 1)
    held = Repeat(1, 2, 0, {}).later(
        Physiology(None, Heartbeat(800.0)), SimpleNamespace(duration_s=0.4)
    )
    assert held.breathing is None and held.heartbeat.start == pytest.approx(0.5)


def test_the_visibility_of_a_lesion_grows_with_the_averages():
    found = []
    for n in (1, 4):
        config = _scanner(n).config.model_copy(update={"patients": ["brain/tumour"]})
        scanner = TwinScanner(config)
        found.append(scanner.visibility("brain/tumour", scanner.render("brain/tumour", 3)))
    assert found[1]["p"] == pytest.approx(2 * found[0]["p"], rel=1e-5)
    assert not math.isclose(found[0]["p"], 0.0)
