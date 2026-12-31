"""The data plane's pre-flight for ``spectramr audit``: the build's refusals, no loaders built."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.config_health_checker import HealthCheckResult

_CHECK = "plane_preflight"


def _stub_auto_patch(slice_hw: tuple[int, int]) -> tuple[tuple[int, int], dict[str, Any]]:
    # The audit holds no model, so ``patch_size: auto`` resolves to the slice; refusals ignore size.
    return slice_hw, {}


def _preflight(config: Any) -> None:
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )
    from spectramr.infrastructure.builders.directors.domain_overrides import (
        _apply_domain_overrides,
    )
    from spectramr.infrastructure.builders.directors.mixed import real_settings

    multi_domain = getattr(config.data, "multi_domain", None)
    if multi_domain is not None and multi_domain.enabled:
        # A multi-domain run builds one sub-director per domain, never the parent as a whole.
        configs = [_apply_domain_overrides(config, d) for d in multi_domain.domains]
    elif getattr(getattr(config.data, "mixed", None), "real", None) is not None:
        configs = [config, real_settings(config)]
    else:
        configs = [config]
    for cfg in configs:
        director = DataPipelineDirector(cfg)
        director.patch_resolver = _stub_auto_patch
        director.preflight_plane()


def plane_preflight_result(config: Any) -> HealthCheckResult:
    """An error result when the plane refuses what ``build_dataloaders`` would build, else a pass."""
    try:
        _preflight(config)
    except Exception as exc:
        return HealthCheckResult(
            passed=False,
            check_name=_CHECK,
            message=str(exc),
            severity="error",
            category="plane",
            fix_hint="Change the YAML as the refusal says; the plane serves no other path.",
        )
    return HealthCheckResult(
        passed=True,
        check_name=_CHECK,
        message="the data plane accepts this arm.",
        severity="info",
        category="plane",
    )
