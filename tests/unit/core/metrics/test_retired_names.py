"""The k-space filling cohort is refused kspace_error; every other arm keeps it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.retired_names import retired_metric_message, retired_metric_refusal
from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
    cohort_metric_refusal,
    validation_metric_set,
)
from spectramr.models.capabilities import StrategyCapabilities

_BOTH = r"kspace_error_combined.*kspace_error_per_coil"


class _Strategy:
    capabilities = StrategyCapabilities()


def _config(dataset="m4raw", model="kspace_cold_diffusion", compute=(), scoring=None, **flags):
    return SimpleNamespace(
        data=SimpleNamespace(dataset_type=dataset),
        model=SimpleNamespace(model_type=model),
        workflow=SimpleNamespace(cohort="kspace_filling" if model == "kspace_cold_diffusion" else None),
        metrics=MetricsConfigSchema(compute=list(compute), **flags),
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=scoring)),
    )


def test_all_three_names_are_registered() -> None:
    import spectramr.core.metrics  # noqa: F401  (the registry walk)

    for name in ("kspace_error", "kspace_error_combined", "kspace_error_per_coil"):
        assert MetricsRegistry.is_registered(name)


def test_the_table_text_is_not_gated() -> None:
    """The gate is the caller's; the table refuses on any config handed to it."""
    assert retired_metric_refusal(_config("fastmri_brain", compute=["kspace_error"]))


def test_lookup_folds_case() -> None:
    assert retired_metric_message("KSpaceError") is not None
    assert retired_metric_message("kspace_error_combined") is None


@pytest.mark.parametrize(
    ("kwargs", "where"),
    [
        ({"compute": ["psnr", "kspace_error"]}, "metrics.compute"),
        ({"compute": ["psnr"], "scoring": ["psnr", "kspace_error"]}, "validation.scoring.compute"),
        ({"compute_kspace_error": True}, "metrics.compute_kspace_error"),
    ],
)
def test_a_cohort_arm_is_refused_on_every_surface(kwargs, where) -> None:
    config = _config(**kwargs)
    assert where in cohort_metric_refusal(config)
    with pytest.raises(ValueError, match=_BOTH):
        validation_metric_set(config, _Strategy)


def test_a_non_cohort_arm_keeps_kspace_error() -> None:
    config = _config("fastmri_brain", model="unet", compute=["psnr", "kspace_error"])
    assert cohort_metric_refusal(config) is None
    assert "kspace_error" in validation_metric_set(config, _Strategy).registry


def test_a_cohort_arm_on_the_new_names_passes() -> None:
    config = _config(compute=["psnr", "kspace_error_combined"])
    assert cohort_metric_refusal(config) is None
    assert "kspace_error_combined" in validation_metric_set(config, _Strategy).registry


def test_a_fastmri_cohort_arm_is_refused() -> None:
    config = _config("kspace", compute=["psnr", "kspace_error"])
    assert cohort_metric_refusal(config) is not None
