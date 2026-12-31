"""``infer --adapt-*`` through the real pipeline."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.domain.exceptions import ConfigurationError
from spectramr.pipelines.infer import open_model, run_inference_pipeline
from tests.unit.pipelines._tensor_arm import CPU, saved, tensor_arm
from tests.unit.pipelines.test_infer_chain import _prediction

STEPS = InferenceAdaptationConfig(objective="kspace_consistency", steps=4, learning_rate=3e-3)


def test_an_adapted_run_differs_and_leaves_the_loaded_model_as_it_was(tmp_path) -> None:
    config, scans = tensor_arm(tmp_path, returns="image")
    install_plan(SeedPlan.from_settings(config))
    path = saved(config, tmp_path / "run")
    loaded = open_model(config, path, CPU)
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}

    def run(name: str, adaptation=None) -> dict:
        return run_inference_pipeline(
            None, path, scans[0].parent, tmp_path / name,
            device="cpu", settings=config, loaded=loaded, adaptation=adaptation,
        )  # fmt: skip

    plain, adapted, again = run("plain"), run("adapted", STEPS), run("again")
    assert "adaptation_at_predict" not in plain
    record = adapted["adaptation_at_predict"]
    assert record["items"] and record["objective"] == "kspace_consistency"
    assert all(i["objective_after"] < i["objective_before"] for i in record["items"])
    assert not torch.equal(_prediction(plain), _prediction(adapted))
    assert torch.equal(_prediction(plain), _prediction(again))
    assert all(torch.equal(v, before[k]) for k, v in loaded.model.state_dict().items())


def test_an_arm_that_cannot_be_adapted_is_refused_before_its_weights_are_read(tmp_path) -> None:
    config, _ = tensor_arm(tmp_path)
    path = saved(config, tmp_path / "run")
    loaded = open_model(config, path, CPU)
    path.write_bytes(b"no checkpoint")
    replay = STEPS.model_copy(update={"objective": "replay"})
    with pytest.raises(ConfigurationError, match="its input is a session file"):
        open_model(config, path, CPU, adaptation=replay)
    with pytest.raises(ConfigurationError, match="its input is a session file"):
        run_inference_pipeline(
            None, path, tmp_path, tmp_path / "out", device="cpu", settings=config, loaded=loaded,
            adaptation=replay,
        )  # fmt: skip
