"""``spectramr audit`` fails on an arm the data plane refuses, before any loader exists."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.cli.commands import audit_one
from spectramr.cli.commands.audit_plane import plane_preflight_result
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from spectramr.infrastructure.validation.config_health_checker import (
    HealthCheckReport,
    HealthCheckResult,
)


def _settings(*, group_balanced: bool = False) -> SimpleNamespace:
    data = SimpleNamespace(
        sampling=SimpleNamespace(group_balanced=group_balanced),
        modes=SimpleNamespace(infer=None),
        meta_learning=None,
        latent_diffusion=None,
        multi_domain=None,
    )
    return SimpleNamespace(data=data)


def test_a_group_balanced_arm_fails_the_audit() -> None:
    result = plane_preflight_result(_settings(group_balanced=True))
    assert not result.passed
    assert result.severity == "error"
    assert "group_balanced" in result.message


def test_a_preflight_that_cannot_run_fails_rather_than_passes(monkeypatch) -> None:
    def _boom(self, *args, **kwargs):
        raise FileNotFoundError("manifest missing")

    monkeypatch.setattr(DataPipelineDirector, "preflight_plane", _boom)
    result = plane_preflight_result(_settings())
    assert not result.passed
    assert "manifest missing" in result.message


def test_an_arm_the_plane_serves_passes(monkeypatch) -> None:
    monkeypatch.setattr(DataPipelineDirector, "preflight_plane", lambda self, *a, **k: None)
    result = plane_preflight_result(_settings())
    assert result.passed


def test_the_audit_report_carries_the_plane_verdict(monkeypatch) -> None:
    refused = HealthCheckResult(
        passed=False, check_name="plane_preflight", message="plane refused", severity="error"
    )
    monkeypatch.setattr(
        "spectramr.infrastructure.validation.strict_audit.audit_report",
        lambda _path, _cfg: HealthCheckReport(),
    )
    monkeypatch.setattr(
        "spectramr.cli.commands.audit_plane.plane_preflight_result", lambda _cfg: refused
    )
    report = audit_one._audit_report("arm.yaml", object())
    assert not report.passed
    assert report.errors[0].check_name == "plane_preflight"


def test_the_real_side_of_a_mixed_arm_is_checked_too(monkeypatch) -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    real = {"dataset_type": "m4raw", "loader": {"batch_size": 1}, "domain": {"target_channels": 8}}
    data = DataConfigSchema(
        dataset_type="scanner_twin",
        loader={"batch_size": 1},
        domain={"output": "kspace", "target_channels": 8},
        mixed={"real_share": 0.5, "real": real},
    )

    class _Run(SimpleNamespace):
        def model_copy(self, update):
            return _Run(**{**vars(self), **update})

    seen = []
    monkeypatch.setattr(
        DataPipelineDirector,
        "preflight_plane",
        lambda self, *a, **k: seen.append(self._config.data.dataset_type),
    )
    assert plane_preflight_result(_Run(data=data)).passed
    assert seen == ["scanner_twin", "m4raw"]
