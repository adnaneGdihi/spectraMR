"""``open_model`` once, ``run_inference_pipeline(loaded=...)`` many times."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.pipelines import infer
from spectramr.pipelines.infer_model import LoadedModel


def _loaded(config, path: Path) -> LoadedModel:
    return LoadedModel(config, path, torch.nn.Identity(), object(), None, "supervised", False)


def test_a_loaded_model_serves_only_what_it_was_opened_from(tmp_path) -> None:
    config: Any = object()
    other: Any = object()
    path = tmp_path / "a.pt"
    loaded = _loaded(config, path)
    loaded.check(config, path)
    loaded.check(config, str(path))
    with pytest.raises(ConfigurationError, match=r"came from .*a\.pt"):
        loaded.check(config, tmp_path / "b.pt")
    with pytest.raises(ConfigurationError, match="its own settings"):
        loaded.check(other, path)


def test_the_pipeline_checks_a_given_model_and_does_not_open_another(monkeypatch, tmp_path) -> None:
    from tests.unit.pipelines.test_infer import _n2n_settings

    monkeypatch.setattr(infer, "_describe_inference_source", lambda *a: {"path": "x", "kind": "y"})
    monkeypatch.setattr(infer, "open_model", lambda *a: pytest.fail("opened a second model"))
    settings = _n2n_settings()
    call: dict[str, Any] = {
        "config_path": None,
        "input_path": None,
        "output_path": tmp_path,
        "device": "cpu",
    }
    given = _loaded(settings, tmp_path / "a.pt")
    with pytest.raises(ConfigurationError, match="the loaded model came from"):
        infer.run_inference_pipeline(
            checkpoint_path=tmp_path / "b.pt", settings=settings, loaded=given, **call
        )
    with pytest.raises(ValueError, match="input_path is required"):  # past the load
        infer.run_inference_pipeline(
            checkpoint_path=tmp_path / "a.pt", settings=settings, loaded=given, **call
        )


def test_a_multi_stage_arm_is_refused_by_name(tmp_path) -> None:
    from spectramr.pipelines.infer_model import load_model
    from tests.unit.pipelines.test_infer import _n2n_settings

    device = torch.device("cpu")
    with pytest.raises(ConfigurationError, match="multi-stage arm is not implemented"):
        load_model(
            _n2n_settings(), tmp_path / "a.pt", device, paradigm="x", multi_stage=True, part="model"
        )
