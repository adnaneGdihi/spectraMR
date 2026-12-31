"""The configs of the model and SENSE passes, and the wiring up to the report (passes stubbed)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane.datasets._scanner_twin_shared import SharedScan, shared_scan
from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
from spectramr.pipelines import stress_test

ARM = Path("experiments/inprogress/scanner_twin/scanner_twin_uniform.yaml")


SCAN = SimpleNamespace(
    noise_std=torch.tensor(0.5), measured=torch.ones((4, 4, 4), dtype=torch.complex64)
)


@pytest.fixture
def run(tmp_path, monkeypatch):
    declared = yaml.safe_load(ARM.read_text())
    settings = TrainingSettings.settings_from_dict(declared)
    (tmp_path / "ck.safetensors").write_bytes(b"weights")
    artifact = tmp_path / "resolved.json"
    artifact.write_text(json.dumps({DECLARED_KEY: declared}))
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump({"axes": {"noise": {"low": {"scanner": {"snr0": {"brain": 3.0}}}}}})
    )
    monkeypatch.setattr(stress_test, "regrade_artifact", lambda _: artifact)
    monkeypatch.setattr(
        stress_test,
        "settings_from_resolved_config",
        lambda path: (
            TrainingSettings.settings_from_dict(json.loads(Path(path).read_text())[DECLARED_KEY])
            if Path(path) != artifact
            else settings
        ),
    )
    calls = []

    def score(config, checkpoint, device, out):
        calls.append((config, checkpoint))
        if checkpoint is not None:  # what the model pass leaves behind: its scans
            shared_scan(config.data.scanner_twin, ("scan",), lambda: SharedScan(None, 3.0, SCAN))
        cases = {
            "a/sim-heldout-brain.healthy-0-t1w/0": 0.5,
            "a/sim-heldout-brain.healthy-1-t1w/0": 0.7,
        }
        return {"nmse": cases, "zf_nmse": cases, "loss": cases}

    monkeypatch.setattr(stress_test, "_score", score)
    result = stress_test.run_stress_test(tmp_path / "ck.safetensors", spec, tmp_path / "out")
    return calls, result, tmp_path / "out"


def test_each_condition_is_scored_by_the_model_and_by_sense(run):
    calls, _, out = run
    models = [c for c, ck in calls if ck is not None]
    solvers = [c for c, ck in calls if ck is None]
    methods = [c.model.model_kwargs["method"] for c in solvers]
    assert methods == ["zero_filled", "cg_sense"] * 2
    assert not any(c.physics.data_consistency.enabled for c in solvers)
    assert all(c.model.model_domain == "kspace" for c in solvers)  # else they are handed images
    sense = solvers
    assert len(models) == 2
    weight = 2 * 0.25 * 16 / 64  # 2 s^2 N / |y|^2 of SCAN
    params = [c.model.model_kwargs["solver_params"] for c in solvers[1::2]]
    assert params == [{"max_iter": 30, "mu": weight, "lambda_scale": "absolute"}] * 2
    assert all(c.training.test_pass_only for c, _ in calls)
    assert {c.run.seed for c, _ in calls} == {42}
    assert [c.data.scanner_twin.scanners["stress"].snr0["brain"] for c in models] == [12.0, 3.0]
    assert sense[0].model.model_type == "classical_recon"
    assert sense[0].data.domain.output.serves_kspace
    assert not models[0].data.domain.output.serves_kspace
    report = json.loads((out / "stress_report.json").read_text())
    assert report["data"] == "SIMULATED" and report["simulated"] is True
    assert report["conditions"]["noise=low"]["seen_noise"] is False
    assert report["conditions"]["noise=low"]["sense"]["mu"] == 0.125
    assert (out / "stress_figure.png").is_file() and (
        out / "runs/nominal/model/condition.yaml"
    ).is_file()


def test_a_scanners_file_with_an_unknown_key_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("axes: {a: {b: {}}}\nfields: 3\n")
    with pytest.raises(ValueError, match="Extra inputs"):
        stress_test.load_spec(path)


def test_solver_passes_are_handed_the_unit_norm_maps_of_a_combining_network():
    coils = torch.full((2, 4, 4), 0.5, dtype=torch.complex64)
    torch.testing.assert_close(
        stress_test._unit_norm(coils).abs().square().sum(0), torch.ones(4, 4)
    )
