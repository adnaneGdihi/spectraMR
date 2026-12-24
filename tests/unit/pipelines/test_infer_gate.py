"""The predict-time gate loader: declared, required, stamped and rebuilt from the checkpoint (U9)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.ood_gate import OODGatePredictConfig
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
from spectramr.infrastructure.calibration.ood_gate_runtime import OODGateRuntime
from spectramr.infrastructure.checkpointing.restore import CheckpointPartMissingError
from spectramr.pipelines import infer_gate


def _config(**gate):
    cert = SimpleNamespace(ood_gate=OODGatePredictConfig(**gate) if gate else None)
    return SimpleNamespace(certification=cert)


def _section(model: nn.Module, **over):
    fitted = ConformalOODGate(0.1, None).fit(
        torch.linspace(0.01, 0.05, 30, dtype=torch.float64), None
    )
    stamps = {
        "weights_sha256": checksum_parameters(model, list(model.state_dict())),
        "input_sampling": "retrospective",
        "transform_signature": "sig",
    }
    return fitted, {**fitted.to_manifest(), **stamps, **over}


@pytest.fixture(autouse=True)
def _retrospective(monkeypatch):
    monkeypatch.setattr(infer_gate, "declared_input_sampling", lambda config: "retrospective")


def _load(config, section, model, monkeypatch, tables=None):
    monkeypatch.setattr(infer_gate, "read_gate_state", lambda path, producer: (section, tables))
    return infer_gate.load_ood_gate(config, "ckpt.pt", model, "sig")


def test_an_arm_that_declares_no_gate_runs_ungated(monkeypatch):
    assert _load(_config(), {"alpha": 0.1}, nn.Linear(2, 2), monkeypatch) is None


def test_no_gate_in_the_checkpoint_is_allowed_unless_required(monkeypatch):
    model = nn.Linear(2, 2)
    assert _load(_config(on_reject="abstain"), None, model, monkeypatch) is None
    with pytest.raises(ConfigurationError, match="checkpoint-op run"):
        _load(_config(on_reject="abstain", require_gate=True), None, model, monkeypatch)


def test_a_gated_checkpoint_loads_a_runtime(monkeypatch):
    model = nn.Linear(2, 2)
    fitted, section = _section(model)
    runtime = _load(_config(on_reject="abstain"), section, model, monkeypatch, fitted.ops_tensors())
    assert isinstance(runtime, OODGateRuntime)


def test_changed_weights_refuse(monkeypatch):
    model = nn.Linear(2, 2)
    fitted, section = _section(model, weights_sha256="other")
    with pytest.raises(ConfigurationError, match="weights_sha256"):
        _load(_config(on_reject="abstain"), section, model, monkeypatch, fitted.ops_tensors())


def test_a_checkpoint_without_the_ops_entry_is_refused(monkeypatch):
    model = nn.Linear(2, 2)

    def _missing(path, producer):
        raise CheckpointPartMissingError(f"no ops[{producer!r}]")

    monkeypatch.setattr(infer_gate, "read_gate_state", _missing)
    with pytest.raises(CheckpointPartMissingError, match="fit_ood_gate"):
        infer_gate.load_ood_gate(_config(on_reject="abstain"), "ckpt.pt", model, "sig")


def test_the_predict_block_is_closed_and_has_no_unwired_choice():
    with pytest.raises(ValueError):
        OODGatePredictConfig(on_reject="classical_sense")
    with pytest.raises(ValueError):
        OODGatePredictConfig(on_reject="abstain", alpha=0.1)
