"""Characterisation goldens for the calibration certificates, from the code as it stands.

Each case runs one certificate through its production entry point on a tiny CPU cohort
(8x8 images, 4 subjects, a fixed linear model, seed 0) and pins the report byte for byte.
Nothing here is random across runs: every draw is seeded and the thread count is pinned,
so equality is exact (to float32 rounding for PAC-Bayes, which runs a convolution). The strategy's seeds come from the run's plan; ``zero_plan`` pins them. Regenerate only with ``SPECTRAMR_REGEN_GOLDEN=1`` and name the change.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from spectramr.config.schemas.certification import CertificationConfigSchema
from spectramr.infrastructure.calibration.equivariance_conformal_scoring import (
    run_equivariance_calibration,
)
from spectramr.infrastructure.calibration.phys_residual_certificate import (
    PhysResidualConformalCertificate,  # noqa: F401  (import proves the module is reachable)
)
from spectramr.infrastructure.training.strategies.conformal_calibration_strategy import (
    ConformalCalibrationStrategy,
)
from spectramr.infrastructure.calibration.phys_residual_calibration import (
    run_phys_residual_calibration,
)
from tests.fixtures.calibration_cohort import Scale as _Scale
from tests.fixtures.calibration_cohort import cohort as _cohort
from tests.fixtures.equivariance_cohort import KNOBS, equivariance_loader, ramp_op
from tests.fixtures.golden_compare import assert_same_to_fp32
from tests.fixtures.golden_io import GOLDEN_ROOT, golden_json
from tests.fixtures.phys_residual_cohort import (
    ACQUISITION,
    phys_residual_batches,
    phys_residual_params,
)
from tests.fixtures.run_state_files import write_run_state

pytestmark = pytest.mark.unit

_DIR = GOLDEN_ROOT / "calibration"


@pytest.fixture(autouse=True)
def _one_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


@pytest.fixture
def zero_plan(monkeypatch):
    """The strategy's two draws at seed 0, the seed the goldens state; records their streams.

    The strategy takes its seeds from the run's ``SeedPlan`` and the operation tests, which read
    the same golden files, declare seed 0. Pinning the seed keeps one golden for both.
    """
    from spectramr.infrastructure.training.strategies import conformal_calibration_strategy as mod

    asked: list[tuple] = []

    class _ZeroPlan:
        def split_seed(self, *key) -> int:
            asked.append(("split_seed", *key))
            return 0

        def stream_bits(self, *key, bits: int) -> int:
            asked.append(("stream_bits", *key, bits))
            return 0

    monkeypatch.setattr(mod, "run_plan", _ZeroPlan)
    return asked


def _strategy(model: nn.Module, certs: dict, ckpt: str | None) -> ConformalCalibrationStrategy:
    strat = object.__new__(ConformalCalibrationStrategy)
    strat.device = torch.device("cpu")
    strat._enabled_certs = list(certs)
    strat.config = types.SimpleNamespace(
        run=types.SimpleNamespace(seed=0),
        model=types.SimpleNamespace(checkpoint_path=ckpt),
        checkpoint=types.SimpleNamespace(produced_by_arm="producer_arm"),
        certification=types.SimpleNamespace(**certs),
    )
    strat.env = types.SimpleNamespace(generator=model)
    return strat


def _normalise(payload: Any, tmp_path: Path) -> Any:
    text = json.dumps(payload, default=str, sort_keys=True).replace(str(tmp_path), "<tmp>")
    return json.loads(text)


def _check(name: str, compute, tmp_path: Path, *, exact: bool = True) -> None:
    got = _normalise(compute(), tmp_path)
    want = golden_json(_DIR / f"{name}.json", lambda: _normalise(compute(), tmp_path))
    if not exact:
        assert_same_to_fp32(got, want)
        return
    assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)


def _run_cert(tmp_path: Path, key: str, cfg: Any, report_key: str) -> dict:
    ckpt = str(write_run_state(tmp_path / "best.pt", {"generator": _Scale(0.9).state_dict()}))
    strat = _strategy(_Scale(0.0), {key: cfg}, ckpt)
    return strat.run_calibration(_cohort())[report_key]


def test_r1_conformal_golden(tmp_path, zero_plan) -> None:
    cfg = types.SimpleNamespace(
        score_fn="absolute_residual",
        alpha=0.1,
        foreground_threshold=None,
        n_calibration=4,
        output_artefact=None,
        maps=False,
    )
    _check("r1_conformal", lambda: _run_cert(tmp_path, "conformal", cfg, "r1_cdfc"), tmp_path)
    assert zero_plan == [("split_seed", "conformal_subject_split", "calibration")]


def test_r2_chd_golden(tmp_path, zero_plan) -> None:
    cfg = types.SimpleNamespace(
        beta=0.2, delta=0.05, n_calibration=4, foreground_threshold=None, output_artefact=None
    )
    _check("r2_chd", lambda: _run_cert(tmp_path, "chd", cfg, "r2_chd"), tmp_path)
    assert zero_plan == [("split_seed", "conformal_subject_split", "calibration")]


def test_dice_risk_golden(tmp_path) -> None:
    def compute() -> dict:
        ckpt = str(write_run_state(tmp_path / "best.pt", {"generator": _Scale(0.9).state_dict()}))
        cfg = types.SimpleNamespace(
            enabled=True,
            alpha=0.3,
            delta=0.05,
            segmenter_backend="label_dice",
            n_classes=5,
            checkpoint_path=ckpt,
            output_artefact=None,
            independence_unit="subject",
        )
        strat = _strategy(_Scale(0.0), {"dice_risk": cfg}, None)
        return strat.run_calibration(_cohort())["r6_dice_risk"]

    _check("dice_risk", compute, tmp_path)


def test_pac_bayes_golden(tmp_path, zero_plan) -> None:
    def compute() -> dict:
        torch.manual_seed(0)
        posterior, prior = nn.Conv2d(1, 1, 3, padding=1), nn.Conv2d(1, 1, 3, padding=1)
        with torch.no_grad():
            posterior.weight.zero_()
            posterior.weight[0, 0, 1, 1] = 1.0  # identity map: low NMSE
            posterior.bias.zero_()
        q = write_run_state(tmp_path / "q.pt", {"generator": posterior.state_dict()})
        p = write_run_state(tmp_path / "p.pt", {"generator": prior.state_dict()})
        cert = CertificationConfigSchema(
            pac_bayes={
                "enabled": True,
                "delta": 0.05,
                "tv_tolerance_tau": 0.05,
                "loss_bound_M": 1.0,
                "checkpoint_path": str(q),
                "prior_checkpoint_path": str(p),
                "kl_estimator": "isotropic_gaussian",
                "posterior_sigma": 1e-2,
                "prior_sigma": 1e-2,
                "num_mc_samples": 3,
                "risk_loss": "nmse",
                "loss_out_of_range": "truncate",
                "independence_unit": "subject",
                "output_artefact": None,
            }
        )
        strat = object.__new__(ConformalCalibrationStrategy)
        strat.device = torch.device("cpu")
        strat._enabled_certs = ConformalCalibrationStrategy._collect_enabled_certs(cert)
        strat.config = types.SimpleNamespace(run=types.SimpleNamespace(seed=0), certification=cert)
        strat.env = types.SimpleNamespace(generator=nn.Conv2d(1, 1, 3, padding=1))
        return strat.run_calibration(_cohort())["r5_pac_bayes"]

    # A convolution: its last bits follow the CPU's instruction set (AVX2 or AVX-512).
    _check("pac_bayes", compute, tmp_path, exact=False)
    assert zero_plan == [("stream_bits", "strategy_rng", "pac_bayes_mc", 31)]


@pytest.mark.parametrize("split", ["within_sample", "held_out"])
def test_equivariance_calibration_golden(split, tmp_path) -> None:
    def compute() -> dict:
        return run_equivariance_calibration(
            ramp_op,
            equivariance_loader(0),
            alpha=KNOBS["alpha"],
            num_rotations=KNOBS["num_rotations_K"],
            group=KNOBS["group"],
            seed=KNOBS["seed"],
            max_shift_px=KNOBS["max_shift_px"],
            exchangeability_split=split,
            test_dataloader=equivariance_loader(1) if split == "held_out" else None,
        )

    _check(f"equivariance_{split}", compute, tmp_path)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_phys_residual_calibration_golden(batch_size, tmp_path) -> None:
    def compute() -> dict:
        params = phys_residual_params()
        return run_phys_residual_calibration(
            lambda x: params.expand(x.shape[0], -1, -1, -1),
            phys_residual_batches(params, batch_size),
            alpha=0.1,
            acquisition=ACQUISITION,
            contrast_type="spin_echo",
            stratify_by="none",
            calibration_fraction=0.5,
            device="cpu",
        )

    _check(f"phys_residual_bs{batch_size}", compute, tmp_path)
