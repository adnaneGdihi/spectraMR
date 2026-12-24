r"""Unit tests for the PR-CC Tier-2 conformal probe.

Targets ``spectramr.infrastructure.validation.phys_residual_conformal_probe``.

The probe is the locally-runnable, scientifically-rigorous proof that PR-CC fires:
on a phantom with KNOWN (PD, T1, T2) it (a) certifies the conformal coverage
guarantee and that an injected hallucination is flagged, and (b) checks the
configured model actually outputs (rho, T1, T2) parameter maps. It never raises
(returns a failed ProbeResult instead) so the audit CLI can map it to an exit code.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def _block(**over):
    from spectramr.config.schemas.phys_residual_op import PhysResidualConformalOpConfig

    kw = {"tr_ms": 3000.0, "te_ms": 90.0, "default_b0": 0.3, "seed": 42}
    return PhysResidualConformalOpConfig(**{**kw, **over})


def _config(model_type: str = "bloch_field_bottleneck"):
    model = SimpleNamespace(
        model_type=model_type,
        model_kwargs={},
        in_channels=1,
        out_channels=1,
        input_type="image",
        spatial_dims=2,
    )
    return SimpleNamespace(model=model, physics=SimpleNamespace(field_strength=0.3))


def _probe(block=None, config=None):
    from spectramr.infrastructure.validation.phys_residual_conformal_probe import (
        phys_residual_conformal_probe,
    )

    return phys_residual_conformal_probe(block or _block(), config or _config(), device="cpu")


def test_probe_passes_on_param_map_model() -> None:
    res = _probe()
    assert res.passed, res.message
    assert res.category == "phys_residual_conformal_coverage"
    assert res.severity == "info"


def test_probe_fails_when_model_lacks_param_output() -> None:
    # configurable_unet (1->1) has no predict_parameters and no 3-channel output.
    res = _probe(config=_config(model_type="configurable_unet"))
    assert not res.passed
    assert res.severity == "error"
    assert "contract" in res.message


def test_probe_fails_on_miscalibrated_coverage(monkeypatch) -> None:
    from spectramr.infrastructure.calibration import phys_residual_certificate as mod

    real = mod.PhysResidualConformalCertificate.certify

    def low_coverage(self, *a, **k):
        return real(self, *a, **k).__class__(**{**real(self, *a, **k).__dict__, "coverage": 0.1})

    monkeypatch.setattr(mod.PhysResidualConformalCertificate, "certify", low_coverage)
    res = _probe()
    assert not res.passed and res.severity == "error"
    assert "mis-calibrated" in res.message


def test_probe_fails_when_hallucination_not_flagged(monkeypatch) -> None:
    import torch

    from spectramr.infrastructure.calibration import phys_residual_certificate as mod

    real = mod.PhysResidualConformalCertificate.certify

    def never_flags(self, *a, **k):
        r = real(self, *a, **k)
        return r.__class__(**{**r.__dict__, "flagged": torch.zeros_like(r.flagged)})

    monkeypatch.setattr(mod.PhysResidualConformalCertificate, "certify", never_flags)
    res = _probe()
    assert not res.passed and res.severity == "error"
    assert "did not flag" in res.message


def test_probe_never_raises_on_bad_config() -> None:
    res = _probe(config=SimpleNamespace(model=None))
    assert not res.passed
    assert res.category == "phys_residual_conformal_coverage"


def _write_op(tmp_path, **block):
    import yaml

    path = tmp_path / "op.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "operation": "phys_residual_conformal",
                "sources": [str(tmp_path / "run" / "checkpoints" / "best.safetensors")],
                "block": {"tr_ms": 3000.0, "te_ms": 90.0, "default_b0": 0.3, "seed": 42, **block},
            }
        )
    )
    return path


def _audit(path, monkeypatch, config=None, probe=True):
    import argparse

    from spectramr.cli.commands import audit_one
    from spectramr.infrastructure.checkpoint_ops import runner_io as io

    monkeypatch.setattr(io, "load_settings", lambda *a, **k: config or _config())
    monkeypatch.setattr(
        "spectramr.cli.commands.audit_probe_gate._gate_probe_acceleration",
        lambda args, cfg, report: SimpleNamespace(device="cpu", accelerated=False, source="test"),
    )
    args = argparse.Namespace(probe=probe, json=True, device="cpu", strict=True)
    return audit_one._audit_one(args, str(path))


def test_audit_operation_yaml_reaches_probe_and_passes(tmp_path, monkeypatch, capsys) -> None:
    import json

    assert _audit(_write_op(tmp_path), monkeypatch) == 0
    recs = json.loads(capsys.readouterr().out)["results"]
    assert any(r["category"] == "phys_residual_conformal_coverage" and r["passed"] for r in recs)


def test_audit_operation_yaml_red_on_non_param_map_model(tmp_path, monkeypatch) -> None:
    assert _audit(_write_op(tmp_path), monkeypatch, config=_config("configurable_unet")) == 2


def test_audit_operation_yaml_red_on_unknown_block_key(tmp_path, monkeypatch) -> None:
    assert _audit(_write_op(tmp_path, bogus=1), monkeypatch, probe=False) == 2
