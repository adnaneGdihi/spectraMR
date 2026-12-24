"""SPEC-LIFECYCLE-001 X3: the one loader table of the operation runner."""

from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.config.schemas.enums import SplitRole
from spectramr.infrastructure.builders.directors import data_pipeline_director as director
from spectramr.infrastructure.checkpoint_ops import runner_io as io


class _Director:
    builds: ClassVar[list] = []
    devices: ClassVar[list] = []

    def __init__(self, settings, device=None):
        self.settings, self.device = settings, device
        _Director.devices.append(device)

    def build_dataloaders(self, **kwargs):
        _Director.builds.append((self.settings, kwargs))
        return "train-loader", "val-loader"


@pytest.fixture
def builds(monkeypatch):
    _Director.builds, _Director.devices = [], []
    monkeypatch.setattr(director, "DataPipelineDirector", _Director)
    return _Director.builds


def test_the_table_names_exactly_train_val_calibration_and_test():
    assert set(io.LOADERS) == {"train", "val", "calibration", "test"}


def test_an_unknown_loader_raises_naming_the_operation():
    with pytest.raises(ValueError, match=r"op_x.*bogus"):
        io.build_loaders(("bogus",), object(), "op_x")


def test_test_serves_one_slice_per_batch_from_its_own_build(builds, monkeypatch):
    for name in ("calibration", "test"):
        monkeypatch.setitem(
            io.LOADERS, name, replace(io.LOADERS[name], settings=lambda s, n=name: f"{n}-settings")
        )
    loaders = io.build_loaders(("calibration", "test"), "settings", "op")
    assert loaders == {"calibration": "val-loader", "test": "val-loader"}
    assert [s for s, _ in builds] == ["calibration-settings", "test-settings"]
    assert [k["val_batch_size"] for _, k in builds] == [1, 1]
    assert {k["split_role"] for _, k in builds} == {SplitRole.EVALUATION}
    assert io.LOADERS["test"].manifest_key == "test_index_path"


def test_train_and_val_share_one_build_under_the_training_role(builds):
    loaders = io.build_loaders(("train", "val"), "settings", "op")
    assert loaders == {"train": "train-loader", "val": "val-loader"}
    assert [(s, k["split_role"]) for s, k in builds] == [("settings", SplitRole.TRAINING)]


def test_val_alone_is_built_under_the_evaluation_role(builds):
    assert io.build_loaders(("val",), "settings", "op") == {"val": "val-loader"}
    assert builds[0][1]["split_role"] is SplitRole.EVALUATION


def test_calibration_serves_one_slice_per_batch_from_its_own_build(builds, monkeypatch):
    spec = io.LOADERS["calibration"]
    monkeypatch.setitem(
        io.LOADERS, "calibration", replace(spec, settings=lambda s: "calibration-settings")
    )
    loaders = io.build_loaders(("val", "calibration"), "settings", "op")
    assert loaders["calibration"] == "val-loader"
    assert [(s, k.get("val_batch_size")) for s, k in builds] == [
        ("settings", None),
        ("calibration-settings", 1),
    ]


def test_manifest_sha256_hashes_the_declared_manifest_and_refuses_an_undeclared_one(tmp_path):
    file = tmp_path / "calibration.json"
    file.write_text("[]")
    declared = SimpleNamespace(
        data=SimpleNamespace(source=SimpleNamespace(calibration_index_path=str(file)))
    )
    assert len(io.manifest_sha256("calibration", declared)) == 64
    with pytest.raises(ValueError, match="calibration_index_path"):
        io.manifest_sha256(
            "calibration", SimpleNamespace(data=SimpleNamespace(source=SimpleNamespace()))
        )


def test_the_scoring_forward_is_the_resolved_strategy_forward_tensor_on_the_one_model(monkeypatch):
    import torch
    from torch import nn

    from spectramr.infrastructure.inference import inference_factory
    from spectramr.infrastructure.training.utils import domain_inference

    monkeypatch.setattr(inference_factory, "resolve_inference_family", lambda cfg: "reconstruction")
    monkeypatch.setattr(domain_inference, "infer_output_domain", lambda cfg: "image")
    model = nn.Linear(2, 2)
    forward = io.scoring_forward(SimpleNamespace(model_dump=dict), model, "cpu")
    assert type(forward.__self__).__name__ == "ReconstructionInferenceStrategy"
    assert forward.__self__.model is model
    x = torch.randn(3, 2)
    assert torch.equal(forward(x), model(x))


def test_the_lazy_scoring_forward_builds_no_strategy_until_called(monkeypatch):
    import torch

    built = []
    monkeypatch.setattr(io, "scoring_forward", lambda s, m, d: built.append(1) or (lambda x: x + 1))
    forward = io.lazy_scoring_forward(None, None, "cpu")
    assert built == []
    assert torch.equal(forward(torch.zeros(1)), torch.ones(1))
    forward(torch.zeros(1))
    assert built == [1]


def test_the_operations_device_reaches_the_director_and_its_stamp_the_report(builds, monkeypatch):
    monkeypatch.setattr(io, "active_plan", lambda: object())
    io.build_loaders(("val",), "settings", "op", "cuda")
    assert _Director.devices == ["cuda"]
    stamped = SimpleNamespace(chain_stamp={"chain_device": "cuda", "host_batches": 1})
    loaders = {"val": stamped, "calibration": []}
    assert io.chain_stamps(loaders) == {"val": {"chain_device": "cuda", "host_batches": 1}}


def test_the_device_chain_draws_from_the_runs_plan_when_no_run_installed_one(builds, monkeypatch):
    installed = []
    monkeypatch.setattr(io, "active_plan", lambda: None)
    monkeypatch.setattr(io, "install_plan", installed.append)
    monkeypatch.setattr(io.SeedPlan, "from_settings", lambda settings: f"plan of {settings}")
    io.build_loaders(("val",), "settings", "op", "cuda")
    assert installed == ["plan of settings"]
