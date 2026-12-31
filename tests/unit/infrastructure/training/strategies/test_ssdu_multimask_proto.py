"""SPEC-LIFECYCLE-001 S1/S2/S3 acceptance plants; the X8 memory plant is still a strict xfail.

Notation: in this repo SSDU's Lambda is the INPUT set and Theta the LOSS set
(``robust_ssdu.py`` ``split_acquired_mask``); the spec's "held-out Lambda" means Theta.
"""

import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.training.ssdu import SSDUTrainingConfigSchema
from spectramr.infrastructure.training.strategies import robust_ssdu
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import split_acquired_mask
from spectramr.infrastructure.training.strategies.ssdu_strategy import (
    SSDUReconstructionStrategy,
)
from spectramr.models.losses.ssdu_loss import MultiMaskSSDULoss


def _acquired(b: int = 2, h: int = 8, w: int = 8) -> torch.Tensor:
    acq = torch.zeros(b, 1, h, w)
    acq[..., ::2] = 1.0
    return acq


def _expect(fn, exc: type[Exception], pattern: str) -> None:
    """Pass only when ``fn`` raises ``exc`` whose message contains ``pattern``."""
    try:
        fn()
    except Exception as err:
        assert isinstance(err, exc) and pattern in str(err), f"{type(err).__name__}: {err}"
        return
    raise AssertionError(f"did not raise {exc.__name__}")


def _strategy(monkeypatch, *, num_masks: int, losses: dict, key: str = "ssdu"):
    """The real ``__init__`` over a stub config and loss table, without building a model."""
    ssdu = SSDUTrainingConfigSchema(num_masks=num_masks)
    config = SimpleNamespace(training=SimpleNamespace(ssdu=ssdu))

    def bare_init(self, env=None, device=None, **kwargs):
        self.config = config
        self.env = SimpleNamespace(generator=None, discriminator=None, losses=losses)

    monkeypatch.setattr(ReconstructionTrainingStrategy, "__init__", bare_init)
    from spectramr.infrastructure.training import strategy_factory

    monkeypatch.setattr(strategy_factory, "declared_strategy_key", lambda _config: key)
    return SSDUReconstructionStrategy()


# --- characterization of current behaviour (green) -------------------------


def test_split_is_location_wise_and_partitions_acquired() -> None:
    acq = _acquired()
    lam, theta = split_acquired_mask(acq, 0.4, generator=torch.Generator().manual_seed(0))
    assert lam.shape == theta.shape == acq.shape
    assert torch.equal(lam + theta, acq)
    assert torch.equal(lam * theta, torch.zeros_like(acq))


def test_split_accepts_b1hw_bhw_and_hw_masks() -> None:
    for shape in ((2, 1, 8, 8), (2, 8, 8), (8, 8)):
        acq = torch.ones(shape)
        lam, theta = split_acquired_mask(acq, 0.5, generator=torch.Generator().manual_seed(1))
        assert torch.equal(lam + theta, acq)


def test_strategy_raises_for_several_masks_without_the_multi_mask_loss(monkeypatch) -> None:
    # Pinned "num_masks != 1 raises" before S2; K > 1 is now refused only without its loss.
    _expect(
        lambda: _strategy(monkeypatch, num_masks=3, losses={}),
        ValueError,
        "ssdu.num_masks=3 requires the multi_mask_ssdu loss",
    )
    _expect(
        lambda: _strategy(
            monkeypatch, num_masks=3, losses={"multi_mask_ssdu": object(), "ssdu_normalized": object()}
        ),
        ValueError,
        "no other SSDU loss",
    )


def test_multi_mask_ssdu_loss_is_reachable_by_name_through_the_loss_registry() -> None:
    code = (
        "from spectramr.models.losses import create_loss, list_available;"
        "print('multi_mask_ssdu' in list_available(), type(create_loss('multi_mask_ssdu')).__name__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()[-2:]
    assert out == ["True", MultiMaskSSDULoss.__name__]


# --- S1: per-coil masks are refused ---------------------------------------


def test_s1_multichannel_mask_raises_naming_prop_2() -> None:
    _expect(
        lambda: split_acquired_mask(torch.ones(2, 4, 8, 8), 0.4),
        ValueError,
        "Prop. 2",
    )


def test_s1_multichannel_message_names_per_coil_coupling() -> None:
    _expect(
        lambda: split_acquired_mask(torch.ones(2, 4, 8, 8), 0.4),
        ValueError,
        "per-coil mask",
    )


# --- S2: K splits, one forward per split ----------------------------------


def test_s2_num_splits_returns_k_distinct_lambdas_with_disjoint_thetas() -> None:
    lam, theta = split_acquired_mask(
        _acquired(), 0.4, generator=torch.Generator().manual_seed(0), num_splits=3
    )
    assert lam.shape == theta.shape == (3, 2, 1, 8, 8)
    assert not torch.equal(lam[0], lam[1])
    assert torch.equal(lam * theta, torch.zeros_like(lam))


def test_s2_objective_runs_one_forward_per_split_and_stacks_predictions() -> None:
    from spectramr.infrastructure.training.strategies import ssdu_objective

    src = inspect.getsource(ssdu_objective.ssdu_reconstruct)
    assert "torch.stack" in src, "predictions must be stacked into (K, B, ...)"


def test_s2_strategy_accepts_k_gt_1_with_the_multi_mask_loss(monkeypatch) -> None:
    _strategy(monkeypatch, num_masks=3, losses={"multi_mask_ssdu": object()})


def test_s2_strategy_refuses_ssdu_loss_with_k_gt_1(monkeypatch) -> None:
    _expect(
        lambda: _strategy(monkeypatch, num_masks=3, losses={"ssdu": object()}),
        ValueError,
        "requires the multi_mask_ssdu loss",
    )


def test_s2_strategy_refuses_multi_mask_loss_with_k_equal_1(monkeypatch) -> None:
    _expect(
        lambda: _strategy(monkeypatch, num_masks=1, losses={"multi_mask_ssdu": object()}),
        ValueError,
        "multi_mask_ssdu needs num_masks > 1",
    )


def test_s2_loss_single_prediction_fallback_raises() -> None:
    pred = torch.randn(1, 2, 8, 8)
    ctx = {
        "target_kspace": torch.randn(1, 1, 8, 8, dtype=torch.complex64),
        "theta_masks": [_acquired(1), _acquired(1)],
    }
    _expect(lambda: MultiMaskSSDULoss()(pred, pred, context=ctx), ValueError, "pre-rolled")


# --- S3: split density as schema fields -----------------------------------


def test_s3_schema_declares_split_density_and_std() -> None:
    fields = SSDUTrainingConfigSchema.model_fields
    assert "split_density" in fields and "split_density_std" in fields


def test_s3_split_reads_the_density_knobs() -> None:
    params = inspect.signature(robust_ssdu.split_acquired_mask).parameters
    assert "split_density" in params and "split_density_std" in params


def test_s3_gaussian_density_requires_std_and_uniform_forbids_it() -> None:
    assert "split_density" in SSDUTrainingConfigSchema.model_fields
    _expect(
        lambda: SSDUTrainingConfigSchema(split_density="gaussian"), ValueError, "split_density_std"
    )
    _expect(
        lambda: SSDUTrainingConfigSchema(split_density="uniform", split_density_std=0.3),
        ValueError,
        "split_density_std",
    )


# --- memory plant (the X8 owner is elsewhere) -----------------------------


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 S2")
def test_s2_k_fold_activation_growth_is_refused_above_the_16_gb_budget(monkeypatch) -> None:
    """K=5 splits of a 4 GB forward keep 20 GB of graphs until backward; budget is 16 GB."""
    from spectramr.core import memory_budget

    monkeypatch.setattr(memory_budget, "memory_budget_bytes", lambda *a, **k: 16 * 2**30)
    _expect(
        lambda: _strategy(monkeypatch, num_masks=5, losses={"multi_mask_ssdu": object()}),
        memory_budget.MemoryBudgetError,
        "budget",
    )
