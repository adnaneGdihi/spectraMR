"""SPEC-LIFECYCLE-001 U2: the R1 conformal certificate as an operation reproduces the golden exactly."""

import subprocess
import sys

import pytest
import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.r1_conformal_op import R1ConformalOpConfig
from spectramr.infrastructure.checkpoint_ops import r1_conformal as op
from spectramr.infrastructure.checkpoint_ops import registry
from tests.fixtures.calibration_cohort import Scale, cohort
from tests.unit.infrastructure.checkpoint_ops._calibration_support import (
    ctx_of,
    golden_text,
    normalised,
    op_config,
    run_through_runner,
)

pytestmark = pytest.mark.unit

KNOBS = {"score_fn": "absolute_residual", "alpha": 0.1, "n_calibration": 10, "seed": 0}


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _ctx(tmp_path, batches=None, **block):
    cfg = op_config(
        R1ConformalOpConfig,
        **{
            **KNOBS,
            "n_calibration": 4,
            "foreground_threshold": None,
            "marker_basis_path": None,
            "weight_part": "generator",
            **block,
        },
    )
    return ctx_of(cfg, Scale(0.9), Scale(0.0), batches or cohort(), tmp_path)


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("r1_conformal")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True and entry.cls.max_sources == 1
    assert set(entry.required_witnesses) == {
        "operation_declaration_resolves",
        "calibration_split_disjoint",
    }


@pytest.mark.parametrize("batch", [None, 1])
def test_the_operation_reproduces_the_characterisation_golden_exactly(batch, tmp_path):
    result = op.R1Conformal().run(_ctx(tmp_path, cohort(batch=batch)))
    assert normalised(result.report.certificate, tmp_path) == golden_text("r1_conformal")


def test_the_certificate_and_its_provenance_land_in_the_manifest_and_the_quantile_in_ops(tmp_path):
    state = op.R1Conformal().run(_ctx(tmp_path)).state
    entry = state["meta"]["manifest"]["certificates"]["r1_conformal"]
    provenance = entry.pop("provenance")
    assert provenance["seed"] == 0 and provenance["weight_part"] == "generator"
    assert provenance["weights_sha256"] and provenance["calibration_manifest_sha256"]
    quantile = state["ops"]["r1_conformal"]["quantile"]
    assert quantile.dtype == torch.float64 and float(quantile) == entry["quantile"]


def test_the_generator_part_is_loaded_and_an_unknown_score_raises(tmp_path):
    ctx = _ctx(tmp_path)
    loaded = []
    object.__setattr__(ctx, "load_weights", lambda i, part: loaded.append(part))
    op.R1Conformal().run(ctx)
    assert loaded == ["generator"]
    with pytest.raises(KeyError, match="no_such_score"):
        op.R1Conformal().run(_ctx(tmp_path, score_fn="no_such_score"))


def test_reachable_from_a_cold_import_of_the_package_alone():
    code = (
        "import spectramr.infrastructure.checkpoint_ops as c;"
        "print('r1_conformal' in c.registry.CHECKPOINT_OPS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_full_loop_through_the_runner_with_the_real_witnesses(tmp_path, monkeypatch):
    result, back, _ = run_through_runner(
        tmp_path, monkeypatch, "r1_conformal", KNOBS, Scale(0.0), cohort(per_subject=8)
    )
    cert = back["meta"]["manifest"]["certificates"]["r1_conformal"]
    assert cert["quantile"] == result.report.certificate["quantile"]
    assert cert["checkpoint_path"].endswith("step_00000001.pt")
    assert "quantile" in back["ops"]["r1_conformal"]


def test_a_producer_declaring_adapters_or_conditioning_is_refused_naming_the_key(tmp_path):
    from types import SimpleNamespace

    ctx = _ctx(tmp_path)
    for settings, key in (
        (SimpleNamespace(adapters=object()), "adapters"),
        (
            SimpleNamespace(
                adapters=None,
                model=SimpleNamespace(
                    conditioning=SimpleNamespace(enabled=True, sources=["contrast_id"])
                ),
            ),
            "model.conditioning",
        ),
    ):
        object.__setattr__(ctx, "settings", settings)
        with pytest.raises(ValueError, match=key):
            op.R1Conformal().run(ctx)
