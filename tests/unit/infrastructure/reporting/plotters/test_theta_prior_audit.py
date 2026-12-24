"""SPEC-LIFECYCLE-001 D10: the audit plot of the logged theta draws against the declared prior."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from spectramr.config.schemas.theta_prior import ThetaPriorConfig
from spectramr.infrastructure.physics.digital_twin.theta_log import THETA_LOG_NAME
from spectramr.infrastructure.reporting import plotters
from spectramr.infrastructure.reporting.catalog.examples_theta import make_theta_example
from spectramr.infrastructure.reporting.plotters.theta_prior_audit import (
    THETA_AUDIT_FIGURE,
    audit_axes,
    load_prior,
    load_records,
)


def _run_dir(tmp_path, example):
    (tmp_path / THETA_LOG_NAME).write_text(
        "\n".join(json.dumps(r) for r in example["records"]) + "\n"
    )
    config = {"physics": {"digital_twin": {"theta_prior": example["prior"]}}}
    (tmp_path / "resolved_config.json").write_text(json.dumps(config))
    return tmp_path


def test_it_is_registered_and_renders_from_a_run_directory(tmp_path) -> None:
    run = _run_dir(tmp_path, make_theta_example())
    out = plotters.dispatch_detailed(
        pd.DataFrame(),
        [THETA_AUDIT_FIGURE],
        tmp_path / "fig",
        formats=("png",),
        dpi=60,
        run_dir=run,
    )[THETA_AUDIT_FIGURE]
    assert out.path is not None and out.path.exists() and out.reason is None


def test_a_run_without_a_log_or_a_prior_draws_nothing(tmp_path) -> None:
    out = plotters.dispatch_detailed(
        pd.DataFrame(), [THETA_AUDIT_FIGURE], tmp_path / "fig", formats=("png",), run_dir=tmp_path
    )[THETA_AUDIT_FIGURE]
    assert out.path is None


def test_draws_from_the_prior_sit_near_it_and_a_shifted_log_does_not(tmp_path) -> None:
    example = make_theta_example()
    prior = ThetaPriorConfig.model_validate(example["prior"])
    honest = audit_axes(example["records"], prior)
    assert honest["noise"]["tv"] < 0.15 and honest["b0"]["tv"] < 0.15
    # Plant: every draw of the uniform axis lands in the first bin of the support.
    shifted = json.loads(json.dumps(example["records"]))
    for record in shifted:
        counts = record["axes"]["noise"]["counts"]
        counts[:] = [0, record["n_rows"], *([0] * (len(counts) - 2))]
    assert audit_axes(shifted, prior)["noise"]["tv"] > 0.8


def test_draws_outside_the_support_are_counted(tmp_path) -> None:
    example = make_theta_example()
    prior = ThetaPriorConfig.model_validate(example["prior"])
    example["records"][0]["axes"]["noise"]["counts"][-1] = 7
    assert audit_axes(example["records"], prior)["noise"]["outside"] == 7


def test_the_run_directory_loaders_round_trip(tmp_path) -> None:
    example = make_theta_example()
    run = _run_dir(tmp_path, example)
    assert load_records(run) == example["records"]
    assert load_prior(run) == ThetaPriorConfig.model_validate(example["prior"])
    assert load_prior(tmp_path / "missing") is None


def test_the_figure_is_reachable_from_a_cold_import() -> None:
    code = (
        "import spectramr.infrastructure.reporting.plotters as p;"
        "print('theta_prior_audit' in p.list_available())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


@pytest.mark.parametrize("figure", [THETA_AUDIT_FIGURE])
def test_the_catalog_has_an_example_that_renders(figure, tmp_path) -> None:
    from spectramr.infrastructure.reporting.catalog.registry import EXAMPLES

    frame, kwargs = EXAMPLES[figure]
    out = plotters.dispatch_detailed(
        frame(), [figure], tmp_path, formats=("png",), dpi=60, **kwargs()
    )
    assert out[figure].path is not None
