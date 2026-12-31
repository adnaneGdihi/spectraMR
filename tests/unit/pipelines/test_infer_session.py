"""``infer`` on session files, from an arm's own export to its outputs."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.data.session_file import write_session_file
from spectramr.domain.exceptions import ConfigurationError
from spectramr.pipelines import serve
from spectramr.pipelines.infer import open_model, run_inference_pipeline
from spectramr.pipelines.infer_session import session_inputs
from spectramr.pipelines.session_export import export_sessions
from tests.unit.data._session_files import record, tiny_arm
from tests.unit.pipelines._tensor_arm import CPU, saved
from tests.utils import h5_fixture as h5fx

REPLAY = InferenceAdaptationConfig(objective="replay", steps=2, learning_rate=1e-3)


@pytest.fixture()
def opened(tmp_path):
    config = tiny_arm()
    install_plan(SeedPlan.from_settings(config))
    path = saved(config, tmp_path / "run")
    return config, path, open_model(config, path, CPU)


def _infer(opened, source: Path, out: Path, **more) -> dict:
    config, path, loaded = opened
    return run_inference_pipeline(
        None, path, source, out, device="cpu", settings=config, loaded=loaded, **more
    )


def _maps(path: str) -> dict[str, torch.Tensor]:
    with h5fx.File(path, "r") as f:
        return {k: torch.as_tensor(f[k][()]) for k in ("t1_ms", "t2_ms", "pd")}


def test_exported_sessions_are_mapped_and_adaptation_leaves_no_trace(opened, tmp_path) -> None:
    config, _, loaded = opened
    (path,) = export_sessions(config, tmp_path / "in", limit=1)
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    plain = _infer(opened, path, tmp_path / "plain")
    adapted = _infer(opened, tmp_path / "in", tmp_path / "adapted", adaptation=REPLAY)
    assert plain["num_slices"] == adapted["num_slices"] == 1
    a, b = _maps(plain["outputs"][0]), _maps(adapted["outputs"][0])
    assert a["t1_ms"].isfinite().all() and not torch.equal(a["t1_ms"], b["t1_ms"])
    assert all(torch.equal(v, before[k]) for k, v in loaded.model.state_dict().items())
    assert plain["adaptation_at_predict"] is None
    (row,) = adapted["adaptation_at_predict"]["items"]
    assert row["objective_after"] < row["objective_before"]
    summary = json.loads((tmp_path / "adapted" / "run_summary.json").read_text())
    assert summary["adaptation_at_predict"]["steps"] == 2
    assert summary["input_routing"]["route"] == "session_files"


def test_a_session_with_fewer_contrasts_is_mapped_as_such(opened, tmp_path) -> None:
    write_session_file(tmp_path / "in" / "a.h5", record(("t1w", "t2w")))
    result = _infer(opened, tmp_path / "in", tmp_path / "out")
    assert result["num_slices"] == 2
    assert _maps(result["outputs"][0])["t1_ms"].isfinite().all()


def test_inputs_and_options_of_another_kind_are_refused(opened, tmp_path) -> None:
    from tests.unit.pipelines._tensor_arm import tensor_arm

    path = write_session_file(tmp_path / "in" / "a.h5", record())
    with pytest.raises(ConfigurationError, match="not read for session files"):
        _infer(opened, path, tmp_path / "out", acceleration=4.0)
    consistency = REPLAY.model_copy(update={"objective": "kspace_consistency"})
    with pytest.raises(ConfigurationError, match="adapted with the objective replay"):
        _infer(opened, path, tmp_path / "out", adaptation=consistency)
    other, scans = tensor_arm(tmp_path / "tensor")
    with pytest.raises(ConfigurationError, match="are not session files"):
        session_inputs(opened[0], [path, scans[0]])
    with pytest.raises(ConfigurationError, match="which only an arm with"):
        session_inputs(other, [path])
    assert session_inputs(other, scans) is False
    with pytest.raises(ConfigurationError, match="maps sessions of several"):
        serve.checkpoint(opened[0], opened[1], CPU, axis="last")


def test_a_gate_or_an_unserved_setting_is_not_dropped_for_sessions(opened, tmp_path) -> None:
    config, path, loaded = opened
    source = write_session_file(tmp_path / "in" / "a.h5", record())
    gate = SimpleNamespace(fresh=lambda: object())
    with pytest.raises(ConfigurationError, match=r"ood_gate .* is not served for session"):
        _infer((config, path, dataclasses.replace(loaded, gate=gate)), source, tmp_path / "out")
    validation = config.validation.model_copy(update={"export_kspace": True})
    other = config.model_copy(update={"validation": validation})
    with pytest.raises(ConfigurationError, match=r"validation\.export_kspace"):
        _infer((other, path, dataclasses.replace(loaded, config=other)), source, tmp_path / "out")


def test_the_outputs_of_an_earlier_run_are_not_written_over(opened, tmp_path) -> None:
    write_session_file(tmp_path / "in" / "a.h5", record())
    _infer(opened, tmp_path / "in", tmp_path / "out")
    with pytest.raises(FileExistsError, match="earlier run"):
        _infer(opened, tmp_path / "in", tmp_path / "out")
