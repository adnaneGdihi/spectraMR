"""Configuration Health Checker.

This module provides comprehensive validation of experiment configurations,
checking for completeness, registry compatibility, and common misconfigurations.

Every health-check failure carries a structured ``category`` /
``yaml_keys`` / ``fix_hint`` triple so the campaign aggregator and the
``python -m spectramr.cli audit`` command can group failures the same way the
hand-curated ``ERRORS_GROUPED_SUMMARY.md`` does — automatically.
"""

from spectramr.infrastructure.validation.config_health.checker import (
    ConfigHealthChecker,
    validate_config_health,
)
from spectramr.infrastructure.validation.config_health.identity_paths import (
    IDENTITY_PATHS,
    RESULTS_PREFIX,
    results_relative,
)
from spectramr.infrastructure.validation.config_health.loss_declarations import (
    dual_surface_loss_declarations,
)
from spectramr.infrastructure.validation.config_health.results import (
    FATAL_HEALTH_CHECKS,
    HealthCheckReport,
    HealthCheckResult,
)

__all__ = [
    "FATAL_HEALTH_CHECKS",
    "IDENTITY_PATHS",
    "RESULTS_PREFIX",
    "ConfigHealthChecker",
    "HealthCheckReport",
    "HealthCheckResult",
    "dual_surface_loss_declarations",
    "results_relative",
    "validate_config_health",
]
