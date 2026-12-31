"""Stub-level checks for the S1 audit fixes (no model is built)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.infrastructure.training.strategies import (
    bald_acquisition_strategy,
    diff_siren,
    distillation_strategy,
    field_fno_strategy,
    motion_meta_strategy,
    pinn_strategy,
    virtual_fiducial_strategy,
)
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.concomitant_aware_recon_strategy import (
    ConcomitantAwareReconStrategy,
)
from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
    OperatorIdBCHTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.vf_admm_steps import block_to_complex


def test_bald_never_acquires_past_the_declared_budget():
    s = object.__new__(bald_acquisition_strategy.BALDAcquisitionStrategy)
    s._active = SimpleNamespace(enabled=True, retrain_every=1, target_rate=0.125, query_batch=7)
    s._step_count, s._n_acquired = 0, 30
    s._acquired_mask = torch.zeros(256, dtype=torch.bool)
    s._masked = lambda x: x
    s._bald_score = lambda x: torch.rand(256)
    s._maybe_acquire_lines(torch.zeros(1, 1, 4, 256))
    assert s._n_acquired == 32


def test_vf_admm_decodes_the_block_layout():
    pred = torch.cat([torch.ones(1, 2, 3, 3), 2 * torch.ones(1, 2, 3, 3)], dim=1)
    out = block_to_complex(pred)
    assert out.shape == (1, 2, 3, 3) and torch.all(out.imag == 2) and torch.all(out.real == 1)


def test_operator_id_validation_is_its_own_step():
    assert "validation_step" in OperatorIdBCHTrainingStrategy.__dict__
    assert OperatorIdBCHTrainingStrategy.default_validation_mirrors_training is True


def test_diff_siren_freezes_cascades_until_the_switch_epoch():
    s = object.__new__(diff_siren.DIFFSirenStrategy)
    s.model = SimpleNamespace(cascades=torch.nn.Linear(2, 2))
    s.curriculum_switch_epoch, s.is_stage_2 = 3, False
    s.logging_service = MagicMock()
    s.on_epoch_start(0)
    assert not s.model.cascades.weight.requires_grad
    s.on_epoch_start(3)
    assert s.model.cascades.weight.requires_grad and s.is_stage_2


def test_field_fno_refuses_a_chain_it_would_not_apply():
    s = object.__new__(field_fno_strategy.FieldFNOStrategy)
    s.adapter_chains = {"pre_model": [object()]}
    s._verify_strategy_config = lambda: None
    with pytest.raises(ValueError, match="raw batch"):
        s._setup_strategy_specific_components()


def test_pinn_refuses_an_unread_pde_type():
    s = object.__new__(pinn_strategy.ConcretePINNSensitivityStrategy)
    s._verify_strategy_config = lambda: None
    s.config = SimpleNamespace(
        physics=SimpleNamespace(pinn=SimpleNamespace(pde_type="wave_equation"))
    )
    with pytest.raises(ValueError, match="laplace"):
        s._setup_strategy_specific_components()


def test_concomitant_kspace_input_is_rotated_in_the_image_domain():
    from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

    phasor = torch.exp(1j * torch.rand(1, 4, 4))
    s = object.__new__(ConcomitantAwareReconStrategy)
    s.config = SimpleNamespace(model=SimpleNamespace(input_type="kspace"))
    s.__dict__["_concomitant_op"] = SimpleNamespace(phasor=phasor)
    s._concomitant_enabled = True
    s.__class__ = type(
        "_S",
        (ConcomitantAwareReconStrategy,),
        {"concomitant_op": property(lambda self: self._concomitant_op)},
    )
    x = torch.rand(1, 2, 4, 4)
    out = s._correct_input(x)
    expected = fft2c(ifft2c(torch.complex(x[:, 0::2], x[:, 1::2])) * phasor)
    assert torch.allclose(out[:, 0::2], expected.real, atol=1e-5)


@pytest.mark.parametrize(
    "module", [distillation_strategy, motion_meta_strategy, virtual_fiducial_strategy]
)
def test_strategies_use_the_declared_weight_helpers(module):
    assert hasattr(module, "fixed_validation_draws") or hasattr(module, "declared_vf_weight")


def test_live_or_static_weight_prefers_the_declared_table():
    from types import SimpleNamespace

    s = object.__new__(BaseTrainingStrategy)
    s._loss_weight_table = {"ssim": SimpleNamespace(weight=0.5)}
    s._live_loss_weight = lambda name: 0.25  # the live (scheduled) weight, not the static one
    assert s._live_or_static_weight("ssim", 0.5) == 0.25
    assert s._live_or_static_weight("hfen", 9.0) == 9.0


def test_live_or_static_weight_raises_when_the_two_declarations_differ():
    from types import SimpleNamespace

    import pytest

    from spectramr.domain.exceptions import ConfigurationError

    s = object.__new__(BaseTrainingStrategy)
    s._loss_weight_table = {"ssim": SimpleNamespace(weight=0.5)}
    with pytest.raises(ConfigurationError, match="strategy block"):
        s._live_or_static_weight("ssim", 9.0)
