"""Every ASL, MT, CEST and thermometry fit recovers known maps through the quantitative loader."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.solver_seats.facts import judge_seats
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.models.generators.classical_recon import ClassicalRecon, solver_meta
from tests.unit.data import _solver_items as items
from tests.unit.infrastructure.solver_seats import _arms, _net, _series


@pytest.fixture
def solved(monkeypatch):
    """What every solve of the run returned."""
    seen, solve = [], ClassicalRecon.reconstruct

    def spy(self, *args, **kwargs):
        result = solve(self, *args, **kwargs)
        seen.append(result.outputs)
        return result

    monkeypatch.setattr(ClassicalRecon, "reconstruct", spy)
    return seen


def _close(outputs, series) -> None:
    assert outputs["valid"].min() == 1
    for name, truth in series.maps.items():
        got = outputs[name][0].cpu().numpy()
        np.testing.assert_allclose(
            got, truth, rtol=series.rtol, atol=5e-2 * series.rtol * np.abs(truth).max() + 1e-4
        )


@pytest.mark.parametrize("case", _series.CASES)
def test_the_arm_returns_the_maps_the_images_were_made_from(tmp_path, solved, case) -> None:
    method, make = _series.CASES[case]
    series = make()
    given = _series.settings(_series.raw(tmp_path, method, series), tmp_path)
    assert crc.classical_recon_defects(given, solver_meta(method)) == []
    metrics, generator = items.validation_pass(given)
    assert metrics["val_batches_failed"] == 0 < metrics["val_batches_attempted"]
    assert metrics["val_failed_voxel_share"] == 0
    largest = max(np.abs(m).max() for m in series.maps.values())
    assert metrics["val_mae"] <= 2 * series.rtol * largest, metrics["val_mae"]
    _close(solved[0], series)
    assert unwrap_model(generator).solver_record["solver"] == method


@pytest.mark.parametrize("case", _series.CASES)
def test_the_fit_feeds_a_network_from_its_seat(tmp_path, solved, case) -> None:
    method, make = _series.CASES[case]
    series = make()
    given = _series.settings(_series.raw(tmp_path, method, series, _net.NAME), tmp_path)
    judged = judge_seats(given)
    assert judged is not None and judged.defects() == []
    metrics, generator = items.validation_pass(given)
    assert metrics["val_batches_failed"] == 0 < metrics["val_batches_attempted"]
    _close(solved[0], series)
    # The network starts at the identity, so its maps are the fit's.
    largest = max(np.abs(m).max() for m in series.maps.values())
    assert metrics["val_mae"] <= 2 * series.rtol * largest
    assert list(unwrap_model(generator).solver_record["seats"]) == ["input_fit"]


@pytest.mark.parametrize(("case", "name"), [("cest_asym", "shift"), ("asl_cbf", "m0")])
def test_a_voxel_without_an_input_value_is_not_scored_as_measured(
    tmp_path, solved, case, name
) -> None:
    method, make = _series.CASES[case]
    series = make()
    series.inputs[name] = np.where(_series.ROW > 0.9, np.nan, series.inputs[name])
    metrics, _ = items.validation_pass(
        _series.settings(_series.raw(tmp_path, method, series), tmp_path)
    )
    assert metrics["val_failed_voxel_share"] == pytest.approx(1 / 16)
    assert solved[0]["valid"][0][:-1].min() == 1 and solved[0]["valid"][0][-1].max() == 0


def test_the_drift_is_what_the_correction_takes_off(tmp_path, solved) -> None:
    series = _series.prf_with_drift()
    arm = _series.raw(tmp_path, "prf_temperature", series)
    del arm["model"]["model_kwargs"]["drift_order"]
    arm["data"]["quantitative"]["input_maps"] = []
    items.validation_pass(_series.settings(arm, tmp_path))
    error = solved[0]["temperature"][0].numpy() - series.maps["temperature"]
    assert np.abs(error).max() > 5


def _plant(arm, *path, value) -> None:
    *lead, last = path
    for key in lead:
        arm = arm[key]
    arm[last] = value


SCAN = ("data", "acquisition_metadata", "defaults")
QUANT = ("data", "quantitative")
KWARGS = ("model", "model_kwargs")


@pytest.mark.parametrize(
    ("case", "path", "value", "says"),
    [
        ("mtr", (*SCAN, "mt_state"), [1, 0], "mt_state"),
        ("mtr", (*SCAN, "mt_state"), [0, 2], "one of"),
        ("mtr", SCAN, {}, "mt_state"),
        ("mtsat", (*SCAN, "TR"), [28.0, 18.0], "defaults.TR"),
        ("mtsat", (*SCAN, "TR"), [0.028, 0.018, 0.028], "state it in ms"),
        ("asl_cbf", (*SCAN, "asl_label"), [1.0, 0.0, 1.0, 0.0], "one of"),
        ("asl_cbf", (*SCAN, "PLD"), 1.8, "state it in ms"),
        ("asl_cbf", (*SCAN, "PLD"), [1800.0, 1500.0, 1800.0, 1800.0], "PLD"),
        ("asl_cbf", (*QUANT, "input_maps"), [], "m0"),
        ("asl_cbf", (*QUANT, "input_holds"), "magnitude", "input_holds"),
        ("asl_cbf", (*KWARGS, "solver_params", "tau"), 1.5, "defaults.LD; state it there"),
        ("asl_cbf", (*SCAN, "LD"), 1.8, "state it in ms"),
        ("asl_buxton", (*SCAN, "LD"), 1500.0, "label_duration_ms"),
        ("asl_buxton", (*QUANT, "input_holds"), "magnitude", "input_holds"),
        ("wassr", (*SCAN, "offset_ppm"), _series.OFFSETS[1:], "offset"),
        ("cest_asym", (*KWARGS, "solver_params", "offset"), -3.5, "offset"),
        ("cest_asym", (*QUANT, "input_maps"), ["b1"], "does not read"),
        ("prf_temperature", (*QUANT, "input_holds"), "magnitude", "input_holds: complex"),
        ("prf_temperature", (*SCAN, "B0"), 127.7, "tesla"),
        ("prf_temperature", ("model", "in_channels"), 5, "even"),
        ("prf_temperature", ("model", "out_channels"), 1, "out_channels: 3"),
        ("prf_temperature", (*KWARGS, "solver_params"), {"te": 10.0}, "state it there"),
        ("prf_with_drift", (*KWARGS, "drift_order"), 4, "drift_order"),
        ("prf_with_drift", (*QUANT, "input_maps"), [], "drift_reference"),
        ("mtr", (*KWARGS, "drift_order"), 1, "returns no temperature"),
    ],
)
def test_planted_an_arm_the_audit_refuses(tmp_path, case, path, value, says) -> None:
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs

    method, make = _series.CASES[case]
    arm = _series.raw(tmp_path, method, make())
    _plant(arm, *path, value=value)
    given = _series.settings(arm, tmp_path)
    try:
        built = resolve_generator_kwargs(given, model_cls=ClassicalRecon)
        found = [r.message for r in ClassicalRecon.model_kwarg_refusals(built, out_channels=None)]
    except ValueError as exc:
        found = [str(exc)]
    found += [text for _, text in crc.classical_recon_defects(given, solver_meta(method))]
    assert any(says in text for text in found), found


def test_planted_a_seat_on_magnitudes_that_need_a_sign(tmp_path) -> None:
    arm = _series.raw(tmp_path, "wassr", _series.wassr(), _net.NAME)
    arm["data"]["quantitative"]["input_holds"] = "magnitude"
    judged = judge_seats(_series.settings(arm, tmp_path))
    assert judged is not None and any("input_holds" in text + key for key, text in judged.defects())


RECORD_OWNED = {"asl_buxton": "post_label_delay_ms", "wassr": "saturation_offset_ppm"}


@pytest.mark.parametrize("seated", [None, _net.NAME])
@pytest.mark.parametrize(
    ("case", "values", "says"),
    [
        (
            "asl_buxton",
            [500.0, 1000.0, 1500.0, 2000.0, 2500.0],
            "5 post_label_delay_ms for 6",
        ),
        ("asl_buxton", [1000.0] * 6, "s0"),
        ("asl_buxton", [500.0, 1000.0] * 3, "s0"),
        ("wassr", [*np.linspace(-5, 5, 22)], "s0"),  # no unsaturated reference
        ("wassr", [*np.linspace(-3, 3, 7)], "7 saturation_offset_ppm for 22"),
    ],
)
def test_planted_values_only_the_records_state(tmp_path, case, values, says, seated) -> None:
    method, make = _series.CASES[case]
    series, key = make(), RECORD_OWNED[case]
    field = {"asl_buxton": "PLD", "wassr": "offset_ppm"}[case]
    series.record[key] = series.scan.pop(field, None) or series.record[key]
    good = _series.raw(tmp_path, method, series, seated)
    good["data"]["acquisition_metadata"]["fields"] = [*series.scan, field]

    def defects(arm) -> list[str]:
        given = _series.settings(arm, tmp_path)
        judged = judge_seats(given)
        found = (
            judged.defects() if judged else crc.classical_recon_defects(given, solver_meta(method))
        )
        return [f"{key} {text}" for key, text in found]

    assert defects(good) == []
    if seated is None:
        good["model"]["in_channels"] += 3
        assert any("model.in_channels" in text for text in defects(good))
        good["model"]["in_channels"] -= 3
    records = json.loads((tmp_path / "manifest.json").read_text())
    path = tmp_path / "planted.json"
    path.write_text(json.dumps([r | {key: values} for r in records]))
    good["data"]["source"]["index_path"] = str(path)
    found = defects(good)
    assert any(says in text for text in found), found


@pytest.mark.parametrize("seated", [None, _net.NAME])
def test_planted_a_temperature_of_another_number_of_frames(tmp_path, seated) -> None:
    arm = _series.raw(tmp_path, "prf_temperature", _series.prf_temperature(), seated)
    arm["model"] |= {"in_channels": 5 if seated else 10, "out_channels": 5}
    given = _series.settings(arm, tmp_path)
    judged = judge_seats(given)
    found = (
        judged.defects()
        if judged
        else crc.classical_recon_defects(given, solver_meta("prf_temperature"))
    )
    assert any(k == "model.out_channels" and "3 images" in text for k, text in found), found


@pytest.mark.parametrize("seated", [None, _net.NAME])
def test_planted_two_field_strengths(tmp_path, seated) -> None:
    arm = _series.raw(tmp_path, "prf_temperature", _series.prf_temperature(), seated)
    physics = arm.setdefault("physics", {})
    for stated, clean in ((3.0, True), (1.5, False)):
        physics["field_strength"] = stated
        given = _series.settings(arm, tmp_path)
        judged = judge_seats(given)
        found = (
            judged.defects()
            if judged
            else crc.classical_recon_defects(given, solver_meta("prf_temperature"))
        )
        assert (found == []) is clean, found
        if clean:
            continue
        assert any("physics.field_strength 1.5" in text for _, text in found)
        with pytest.raises(Exception, match=r"physics\.field_strength 1\.5"):
            items.validation_pass(given)


def test_planted_a_drift_order_the_seat_s_solver_lacks(tmp_path) -> None:
    arm = _series.raw(tmp_path, "prf_temperature", _series.prf_with_drift(), _net.NAME)
    arm["physics"]["solvers"]["input_fit"]["drift_order"] = 4
    judged = judge_seats(_series.settings(arm, tmp_path))
    assert judged is not None
    assert "physics.solvers.input_fit.drift_order" in dict(judged.defects())


@pytest.mark.gpu
@pytest.mark.parametrize("case", _series.CASES)
def test_the_fit_runs_on_the_gpu_and_agrees_with_the_cpu(tmp_path, monkeypatch, case) -> None:
    method, make = _series.CASES[case]
    series, runs = make(), []
    solve = ClassicalRecon.reconstruct

    def spy(self, images, *, arrays=None, **kwargs):
        result = solve(self, images, arrays=arrays, **kwargs)
        runs.append(({"images": images, **(arrays or {})}, result.outputs))
        return result

    monkeypatch.setattr(ClassicalRecon, "reconstruct", spy)
    arm = _series.raw(tmp_path, method, series)
    for device in ("cpu", "cuda"):
        arm["training"]["device"] = device
        metrics, _ = items.validation_pass(_series.settings(arm, tmp_path), device)
        assert metrics["val_batches_failed"] == 0
    (given, expected), (handed, outputs) = runs[0], runs[-1]
    for tensors, device in ((given | expected, "cpu"), (handed | outputs, "cuda")):
        where = {name: value.device.type for name, value in tensors.items()}
        assert set(where.values()) == {device}, where
    _close(outputs, series)
    for name in series.maps:
        apart = float((outputs[name].cpu() - expected[name]).abs().max())
        largest = float(expected[name].abs().max())
        print(f"GPU-CPU {case} {name}: {apart:.3g} of {largest:.3g}")
        assert apart <= series.rtol * largest


PRF = {"te": 10.0, "b0": 3.0}


def _drift_record(reference: bool = True) -> dict:
    """Heated frames with a field drift, scored on their temperature."""
    item = _series.item("prf_with_drift") | {"unit": "a.u."}
    if not reference:
        item["arrays"] = {}
    truth = _series.prf_with_drift().maps["temperature"]
    return item | {"references": {"temperature": (truth, "degC", "temperature")}}


def _drift_item(tmp_path, reference: bool = True):
    return items.settings(
        tmp_path,
        "prf_temperature",
        _drift_record(reference),
        PRF,
        workflow={"regime": "mri_quantitative"},
    )


def _ordered(given, order: int):
    model = given.model
    kwargs = {**model.model_kwargs, "drift_order": order}
    return given.model_copy(update={"model": model.model_copy(update={"model_kwargs": kwargs})})


def test_the_drift_comes_off_an_item_too(tmp_path) -> None:
    given = _drift_item(tmp_path)
    assert crc.classical_recon_defects(_ordered(given, 1), solver_meta("prf_temperature")) == []
    corrected, _ = items.validation_pass(_ordered(given, 1))
    left_in, _ = items.validation_pass(given)
    assert corrected["val_temperature_nmse"] < 1e-6 < 1e-2 < left_in["val_temperature_nmse"]


def test_planted_an_item_without_the_unheated_tissue(tmp_path) -> None:
    given = _ordered(_drift_item(tmp_path, reference=False), 1)
    found = crc.classical_recon_defects(given, solver_meta("prf_temperature"))
    assert any("drift_reference" in text for _, text in found), found


@pytest.mark.parametrize("reference", [True, False])
def test_the_seat_takes_the_drift_off_an_item_or_names_the_map_it_lacks(
    tmp_path, reference
) -> None:
    seat = {"input_fit": {"method": "prf_temperature", "params": PRF, "drift_order": 1}}
    given = _arms.arm(tmp_path, _drift_record(reference), ["temperature"], 1, seat)
    judged = judge_seats(given)
    assert judged is not None
    if not reference:
        assert any("drift_reference" in text for _, text in judged.defects())
        return
    assert judged.defects() == []
    metrics, _ = items.validation_pass(given)
    assert metrics["val_temperature_nmse"] < 1e-6
