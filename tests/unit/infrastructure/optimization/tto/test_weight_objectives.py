"""SPEC-LIFECYCLE-001 F9: the weight-space test-time objectives, registered under ``register_tto_objective``.

The plants of the former prototype (enum + dispatch dict, ``tta_ssdu_holdout_proto``) are re-pointed
at the registry (kind="weights"); the pin plants now compare the registry with the schema Literal.
"""

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from spectramr.config.schemas.early_stopping import EarlyStoppingConfigSchema
from spectramr.config.schemas.enums import MetricMode
from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.infrastructure.optimization.tto import objectives as tto_objectives
from spectramr.infrastructure.optimization.tto import weight_objectives as p
from spectramr.infrastructure.services.early_stopping import EarlyStoppingService
from spectramr.infrastructure.services.iteration_counter_service import IterationCounterService
from spectramr.models.losses.kspace_consistency_tta_loss import KspaceConsistencyTTALoss


def _omega() -> torch.Tensor:
    return (torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(0)) > 0.4).float()


def _measured(requires_grad: bool = False) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    y = torch.randn(2, 1, 8, 8, dtype=torch.complex64, generator=g)
    return y.requires_grad_(requires_grad)


# --- declarations ------------------------------------------------------------------------------


def test_the_weight_objectives_are_exactly_three_and_pinned_to_the_schema_literal():
    # Changed on purpose: norm_stats_adapt (F10) joined the registry and the schema Literal.
    assert sorted(tto_objectives.WEIGHT_OBJECTIVES) == [
        "kspace_consistency",
        "norm_stats_adapt",
        "ssdu_holdout",
    ]
    assert tto_objectives.list_tto_objectives("weights") == tuple(tto_objectives.WEIGHT_OBJECTIVES)
    p.assert_registry_pinned(tto_objectives.WEIGHT_OBJECTIVES)


def test_an_unknown_objective_is_rejected_by_the_typed_config():
    with pytest.raises(ValidationError):
        SpectraTTAConfig(objective="ssdu")
    assert SpectraTTAConfig().objective == "kspace_consistency"


def test_the_config_is_frozen_and_the_fractions_are_open_intervals():
    cfg = SpectraTTAConfig()
    with pytest.raises(ValidationError):
        cfg.theta_fraction = 0.5  # type: ignore[misc]
    for bad in (0.0, 1.0):
        with pytest.raises(ValidationError):
            SpectraTTAConfig(holdout_fraction=bad)
    with pytest.raises(ValidationError):
        SpectraTTAConfig(bogus=1)  # type: ignore[call-arg]


def test_the_tissue_map_and_weight_kinds_do_not_leak_into_each_other():
    assert tto_objectives.list_tto_objectives() == ("bloch_signal",)
    with pytest.raises(ValueError, match="already registered"):
        tto_objectives.register_tto_objective("ssdu_holdout")(type("Dup", (), {}))
    with pytest.raises(ValueError, match="kind"):
        tto_objectives.register_tto_objective("x", kind="bogus")


def test_the_existing_early_stopping_service_already_stops_on_a_rising_val_ssdu_holdout():
    # The monitor owner exists; F9 adds a metric key, not a second early-stop implementation.
    cfg = EarlyStoppingConfigSchema(
        enabled=True, patience=2, metric="val_ssdu_holdout", mode=MetricMode.MIN
    )
    service = EarlyStoppingService(cfg)
    for i, value in enumerate((1.0, 2.0, 3.0, 4.0)):
        service.update(value, i)
    assert service.should_stop()


def test_the_step_budget_runtime_owner_refuses_to_go_past_max_iterations():
    counter = IterationCounterService(SimpleNamespace(max_iterations=2, max_steps_per_epoch=0))
    counter.increment()
    counter.increment()
    with pytest.raises(RuntimeError, match="max_iterations=2"):
        counter.increment()


def test_the_weight_objectives_are_reachable_from_a_cold_import_of_the_tto_package():
    code = textwrap.dedent(
        """
        from spectramr.infrastructure.optimization.tto import WEIGHT_OBJECTIVES, TTO_OBJECTIVES
        print(sorted(WEIGHT_OBJECTIVES), sorted(TTO_OBJECTIVES))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "['kspace_consistency', 'norm_stats_adapt', 'ssdu_holdout'] ['bloch_signal']"


# --- plants (flipped: each asserts its original acceptance criterion) ---------------------------


def test_gamma_never_contributes_a_gradient_and_theta_and_lambda_do():
    measured = _measured(requires_grad=True)
    omega, cfg = _omega(), SpectraTTAConfig(objective="ssdu_holdout")
    objective = p.SsduHoldoutObjective(cfg, KspaceConsistencyTTALoss())
    loss = objective.loss(
        nn.Conv2d(2, 2, 1), measured.detach(), measured, omega, torch.Generator().manual_seed(3)
    )
    loss.backward()
    gamma = p.draw_early_stop_set(omega, cfg.holdout_fraction, p.gamma_seed(cfg)).bool()
    assert measured.grad.abs()[gamma].sum() == 0
    assert measured.grad.abs()[(omega > 0) & ~gamma].sum() > 0


def test_lambda_and_theta_are_disjoint_and_exclude_gamma_and_cover_omega():
    omega, cfg = _omega(), SpectraTTAConfig()
    split = p.split_three_way(omega, cfg, torch.Generator().manual_seed(5))
    assert (split.lam * split.theta).sum() == 0
    assert ((split.lam + split.theta) * split.gamma).sum() == 0
    assert torch.equal(split.lam + split.theta + split.gamma, omega)


def test_gamma_cache_equals_a_fresh_draw_and_follows_edits_and_a_new_tensor():
    from spectramr.infrastructure.training.strategies.robust_ssdu import split_acquired_mask

    omega = _omega()
    fresh = split_acquired_mask(omega, 0.2, torch.Generator().manual_seed(7))[1]
    first = p.draw_early_stop_set(omega, 0.2, 7)
    assert torch.equal(first, fresh) and p.draw_early_stop_set(omega, 0.2, 7) is first
    omega[0, 0, 0, :] = 1.0  # in-place edit invalidates the entry
    again = split_acquired_mask(omega, 0.2, torch.Generator().manual_seed(7))[1]
    assert torch.equal(p.draw_early_stop_set(omega, 0.2, 7), again)
    other = omega.clone()
    assert p.draw_early_stop_set(other, 0.2, 7) is not again


def test_gamma_is_the_same_on_every_call_for_a_seed_and_differs_across_seeds():
    omega = _omega()
    a = p.draw_early_stop_set(omega, 0.2, 7)
    assert torch.equal(a, p.draw_early_stop_set(omega, 0.2, 7))
    assert not torch.equal(a, p.draw_early_stop_set(omega, 0.2, 8))


def test_an_unknown_objective_raises_naming_the_declared_set():
    with pytest.raises(p.UnknownObjectiveError, match=r"kspace_consistency.*ssdu_holdout"):
        p.resolve_objective("kspace_consistency_v2")


def test_a_registered_but_undeclared_objective_fails_the_dispatch_pin():
    # Re-pointed: the pin is registry vs the SpectraTTAConfig.objective Literal (was enum vs dict).
    rogue = {**tto_objectives.WEIGHT_OBJECTIVES, "rogue": p.SsduHoldoutObjective}
    with pytest.raises(p.UndeclaredObjectiveError, match="rogue"):
        p.assert_registry_pinned(rogue)


def test_a_declared_dispatch_with_a_missing_entry_fails_the_pin():
    partial = {"kspace_consistency": p.KspaceConsistencyObjective}
    with pytest.raises(p.UndeclaredObjectiveError, match="ssdu_holdout"):
        p.assert_registry_pinned(partial)


def test_the_step_budget_is_required_and_a_declared_one_is_returned():
    assert p.require_step_budget(250) == 250
    for missing in (None, 0, -1):
        with pytest.raises(p.StepBudgetMissingError, match="max_iterations"):
            p.require_step_budget(missing)


def test_early_stop_fires_when_the_loss_on_gamma_degrades():
    scale = nn.Parameter(torch.ones(()))
    omega, measured = _omega(), _measured()
    cfg = SpectraTTAConfig(objective="ssdu_holdout")
    service = EarlyStoppingService(
        EarlyStoppingConfigSchema(
            enabled=True, patience=2, metric="val_ssdu_holdout", mode=MetricMode.MIN
        )
    )
    for step in range(6):
        with torch.no_grad():
            scale.mul_(2.0)  # each pass the model fits the measurement worse
        metrics = p.gamma_validation_metrics(
            lambda image: image * scale, measured, omega, config=cfg,
            consistency=KspaceConsistencyTTALoss(),
        )
        service.update(float(metrics["val_ssdu_holdout"]), step)
    assert service.should_stop()


# --- F10: norm_stats_adapt ----------------------------------------------------------------------


def test_norm_stats_adapt_recomputes_a_cumulative_average_and_leaves_non_stat_modules_in_eval():
    from spectramr.infrastructure.optimization.tto.norm_stats_objective import (
        NormStatsAdaptObjective,
    )

    net = nn.Sequential(nn.Conv2d(2, 2, 1), nn.BatchNorm2d(2), nn.Dropout(0.5)).eval()
    net[1].running_mean.fill_(9.0)  # source statistics must not leak into the recompute
    objective = NormStatsAdaptObjective(SpectraTTAConfig(), KspaceConsistencyTTALoss())
    objective.require_applicable(net)
    xs = [torch.randn(2, 2, 8, 8, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    for x in xs:
        objective.loss(net, x, _measured(), _omega(), torch.Generator())
    with torch.no_grad():
        feats = torch.cat([net[0](x) for x in xs])
    torch.testing.assert_close(net[1].running_mean, feats.mean(dim=(0, 2, 3)), atol=1e-5, rtol=1e-4)
    assert net[2].training is False and net[1].training is True
    assert objective.report().n_batches == 3 and objective.report().n_modules == 1


def test_norm_stats_adapt_refuses_a_model_without_running_statistics():
    from spectramr.infrastructure.optimization.norm_statistics import (
        NormStatisticsNotApplicableError,
    )
    from spectramr.infrastructure.optimization.tto.norm_stats_objective import (
        NormStatsAdaptObjective,
    )

    objective = NormStatsAdaptObjective(SpectraTTAConfig(), KspaceConsistencyTTALoss())
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.InstanceNorm2d(2), nn.GroupNorm(1, 2))
    with pytest.raises(NormStatisticsNotApplicableError) as caught:
        objective.require_applicable(model)
    assert caught.value.report.applicable is False


# --- rule 17 characterization: ssdu_holdout versus the SSDU split and loss owners ---------------


def test_ssdu_holdout_split_is_split_acquired_mask_and_its_loss_is_the_l1_multi_mask_ssdu_loss():
    from spectramr.infrastructure.training.strategies.robust_ssdu import split_acquired_mask
    from spectramr.models.losses.ssdu_loss import MultiMaskSSDULoss, SSDULoss

    omega, measured, cfg = _omega(), _measured(), SpectraTTAConfig(objective="ssdu_holdout")
    seed = torch.Generator().manual_seed(p.gamma_seed(cfg))
    gamma = split_acquired_mask(omega, cfg.holdout_fraction, seed)[1]
    gen = torch.Generator().manual_seed(7)
    lam, theta = split_acquired_mask(omega - gamma, cfg.theta_fraction, gen)
    split = p.split_three_way(omega, cfg, torch.Generator().manual_seed(7))
    assert torch.equal(split.gamma, gamma)
    assert torch.equal(split.lam, lam) and torch.equal(split.theta, theta)

    conv = nn.Conv2d(2, 2, 1)
    got = p.SsduHoldoutObjective(cfg, KspaceConsistencyTTALoss()).loss(
        conv, measured, measured, omega, torch.Generator().manual_seed(7)
    )
    pred = KspaceConsistencyTTALoss._to_complex(conv(p._image_input(measured, lam)))
    ctx = {"target_kspace": measured, "theta_masks": [theta]}
    # Same L1 magnitude mean as MultiMaskSSDULoss(norm="l1"); the SSDU default (L2) is a different number.
    torch.testing.assert_close(got, MultiMaskSSDULoss(norm="l1")(pred[None], None, context=ctx))
    l2 = SSDULoss()(pred, None, context={"target_kspace": measured, "theta_mask": theta})
    assert not torch.allclose(got, l2)


def test_gamma_seed_keeps_zero_unless_the_deprecated_field_is_set():
    assert p.gamma_seed(SpectraTTAConfig(objective="ssdu_holdout")) == 0
    assert p.gamma_seed(SpectraTTAConfig(objective="ssdu_holdout", split_seed=7)) == 7
