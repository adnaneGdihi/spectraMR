"""Planted violations for ``check_normalization_kspace_compatibility``.

The check asks the resolver the transform builders call, so each shape below is
one the loader also refuses. Before 2026-11-20 it passed percentile as
phase-safe (false under the default clamp) and missed ``fastmri``/``fastmri_brain``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker


def _config(dataset_type, normalization_type, *, kwargs=None, coil_mode="none", kspace_norm=False):
    return SimpleNamespace(
        data=SimpleNamespace(
            dataset_type=dataset_type,
            coils=SimpleNamespace(processing_mode=coil_mode),
            domain=SimpleNamespace(output="image"),
            processing=DataProcessingConfigSchema(
                normalization_type=normalization_type,
                normalization_kwargs=kwargs or {},
                enable_kspace_normalization=kspace_norm,
            ),
        )
    )


def _check(config):
    return ConfigHealthChecker().check_normalization_kspace_compatibility(config)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_config("kspace", "percentile"), id="percentile-clamped-on-kspace"),
        pytest.param(_config("fastmri_brain", "robust_percentile"), id="robust-on-fastmri_brain"),
        pytest.param(_config("fastmri", "minmax"), id="minmax-on-fastmri"),
        pytest.param(_config("m4raw", "standard", coil_mode="svd"), id="zscore-on-svd"),
        pytest.param(
            _config("kspace", "percentile", kwargs={"clamp": False, "out_range": [-1, 1]}),
            id="shifted-percentile",
        ),
    ],
)
def test_a_phase_destroying_normaliser_on_served_kspace_is_an_error(config) -> None:
    result = _check(config)
    assert not result.passed
    assert result.severity == "error"
    assert "would run on complex k-space" in result.message


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_config("kspace", "percentile", kwargs={"clamp": False}), id="clamp-false"),
        pytest.param(
            _config("fastmri_brain", "percentile", kspace_norm=True), id="kspace-norm-only"
        ),
        pytest.param(_config("kspace", "minmax", coil_mode="rss_image"), id="rss_image-magnitude"),
        pytest.param(_config("nifti", "minmax"), id="image-dataset"),
    ],
)
def test_a_pure_divide_or_a_magnitude_input_passes(config) -> None:
    assert _check(config).passed
