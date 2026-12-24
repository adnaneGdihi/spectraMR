"""SPEC-LIFECYCLE-001 U8: an arm without a hallucination metric is refused at admission."""

import subprocess
import sys

import pytest
import torch

from spectramr.config.schemas.evaluation_protocol import HALLUCINATION_METRICS
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.hallucination_admission import (
    refuse_arm_without_hallucination_metric,
)


def test_an_arm_omitting_nse_hall_and_eta_null_is_refused():
    with pytest.raises(ConfigurationError, match="nse_hall"):
        refuse_arm_without_hallucination_metric(
            {"name": "a", "metrics": {"compute": ["psnr", "ssim"]}}
        )


@pytest.mark.parametrize("name", sorted(HALLUCINATION_METRICS))
def test_an_arm_computing_either_metric_is_admitted(name):
    refuse_arm_without_hallucination_metric({"name": "a", "metrics": {"compute": ["psnr", name]}})


def test_an_arm_with_no_metrics_block_is_refused():
    with pytest.raises(ConfigurationError):
        refuse_arm_without_hallucination_metric({"name": "a"})


def test_the_legacy_compute_flag_still_counts():
    refuse_arm_without_hallucination_metric({"name": "a", "metrics": {"compute_nse_hall": True}})


def test_both_metrics_resolve_from_a_cold_import_of_the_package_alone():
    code = (
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        "print(all(n in R.list_available() for n in ('nse_hall','eta_null')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_eta_null_is_scored_from_the_mask_the_report_path_supplies():
    metric = MetricsRegistry.get("eta_null")
    mask = torch.zeros(16, 16)
    mask[:, ::3] = 1.0
    value = metric(torch.randn(1, 1, 16, 16), None, context=MetricContext(mask=mask))
    assert 0.0 < value < 1.0
