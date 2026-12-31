"""SPEC-LIFECYCLE-001 F9/F10 characterization: what the three TTA strategies and the TTO optimizer do today.

Green against the unchanged code. Every test pins a fact the F9 objective election rests on; a test
named ``..._defect`` pins behaviour the implementation PR is expected to change (update it there).
"""

import inspect
import re
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.infrastructure.optimization.tto import objectives as tto_objectives
from spectramr.infrastructure.optimization.tto import optimizer as tto_optimizer
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies import spectra_tta_strategy as spectra_mod
from spectramr.infrastructure.training.strategies import test_time_adaptation_strategy as ttt_mod
from spectramr.infrastructure.training.strategies import ulf_redegrad_tta_strategy as ulf_mod
from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
    SpectraTestTimeAdaptationStrategy,
    _is_adaptable_param,
)
from spectramr.infrastructure.training.strategies.ulf_lowpass_operator import UlfLowpassOperator
from spectramr.infrastructure.training.strategies.ulf_redegrad_tta_strategy import (
    redegrad_tta_render,
)
from spectramr.models.losses.kspace_consistency_tta_loss import KspaceConsistencyTTALoss
from tests.unit.infrastructure.training.strategies._inline_step import inline_step, inline_strategy
from tests.utils.weight_table_stub import declare

_DI = "spectramr.infrastructure.di.di_container.resolve_service"
_LOSS_BUILDER = "spectramr.infrastructure.training.builders.loss_builder.LossBuilder"
_NO_LATENCY_OR_STOP = ("cuda.Event", "perf_counter", "time.time", "EarlyStopping", "early_stop")


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.norm = nn.InstanceNorm2d(4, affine=True)
        self.adapter = nn.Conv2d(4, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.norm(self.conv(x)))


class _Env:
    def __init__(self, gen: nn.Module, config: object) -> None:
        self.device = torch.device("cpu")
        self.config = config
        self.models = {"generator": gen}
        self.discriminator = None

    @property
    def generator(self) -> nn.Module:
        return self.models["generator"]


def _spectra(gen: nn.Module) -> SpectraTestTimeAdaptationStrategy:
    cfg = MagicMock()
    cfg.optimization.gradient.clip.enabled = False
    cfg.optimization.gradient.activation_offload = "none"
    cfg.optimization.precision.dtype = "float32"
    cfg.optimization.gradient.clip.value = 1.0
    cfg.optimization.gradient.clip.method = "norm"
    cfg.training.spectra_tta = SpectraTTAConfig()
    cfg.model.model_domain = "image"
    cfg.model.input_type = "image"
    cfg.adapters = None
    with patch(_DI, return_value=MagicMock()):
        strat = SpectraTestTimeAdaptationStrategy(env=_Env(gen, cfg))
    return declare(strat, kspace_consistency_tta=1.0)


def _ttt(steps: int = 3):
    env = MagicMock()
    env.device = torch.device("cpu")
    env.config = MagicMock()
    env.config.training.ttt = None
    env.config.training.adaptation_config.adaptation_steps = steps
    env.config.training.adaptation_config.adaptation_lr = 1e-4
    env.config.optimization.gradient.clip.enabled = False
    env.config.optimization.gradient.activation_offload = "none"
    env.config.optimization.gradient.clip.method = "norm"
    env.config.optimization.gradient.clip.value = 1.0
    env.config.optimization.precision.dtype = "float32"
    env.config.model.model_type = "ttt_adaptation"
    env.model_type = "ttt_adaptation"
    weight = nn.Parameter(torch.ones(()))
    env.generator = MagicMock(side_effect=lambda x: x * weight)
    env.models = {"generator": env.generator}
    with patch(_LOSS_BUILDER, new_callable=lambda: MagicMock(return_value=MagicMock())):
        return ttt_mod.TttAdaptationStrategy(env=env), env


def _kspace_batch(shape=(1, 1, 8, 8)):
    from spectramr.data.batch_types import BatchAdapter

    x, tgt = torch.randn(shape), torch.randn(shape)
    mask = (torch.rand(shape) > 0.5).float()
    meas = fft2c(tgt.to(torch.complex64)) * mask
    batch = BatchAdapter.from_dict(
        {"input": x, "target": tgt, "mask": mask, "measured_kspace": meas}
    )
    return batch, x, tgt, mask, meas


def _assert_no_latency_and_no_early_stop(module) -> None:
    source = inspect.getsource(module)
    assert not [token for token in _NO_LATENCY_OR_STOP if token in source]


# --- spectra_tta (spectra_tta_strategy.py) ---------------------------------------------------


def test_spectra_trains_the_masked_kspace_consistency_loss_on_the_measured_kspace() -> None:
    strat = _spectra(_Backbone())
    batch, x, tgt, mask, meas = _kspace_batch()
    losses = strat._compute_losses_impl(x, tgt, epoch=0, batch=batch)
    assert isinstance(strat.consistency_loss, KspaceConsistencyTTALoss)
    assert set(losses) == {"kspace_consistency_tta", "g_total_loss"}
    expected = KspaceConsistencyTTALoss(weight=1.0)(strat.env.generator(x), meas, mask=mask)
    torch.testing.assert_close(losses["g_total_loss"], expected)


def test_spectra_adapts_only_parameters_whose_name_hints_match() -> None:
    gen = _Backbone()
    _spectra(gen)
    trainable = {n for n, p in gen.named_parameters() if p.requires_grad}
    assert trainable == {"norm.weight", "norm.bias", "adapter.weight", "adapter.bias"}


def test_spectra_name_hint_matches_sign_and_align_defect() -> None:
    # "gn" is a substring of "sign" and "align": the freeze leaks (SPEC-LIFECYCLE-001 F2 / C1).
    assert _is_adaptable_param("encoder.sign_proj.weight")
    assert _is_adaptable_param("align.weight")
    assert not _is_adaptable_param("conv.weight")


def test_spectra_validation_scores_fft2c_of_the_target_over_all_of_kspace_defect() -> None:
    strat = _spectra(_Backbone())
    strat._unpack_batch = lambda batch: batch
    x, tgt = torch.randn(1, 1, 8, 8), torch.randn(1, 1, 8, 8)
    other = torch.randn(1, 1, 8, 8)
    got = strat.validation_step((x, tgt))["val_kspace_consistency_tta"]
    with torch.no_grad():
        pred = strat.env.generator(x)
        want = KspaceConsistencyTTALoss(weight=1.0)(pred, fft2c(tgt.to(torch.complex64)))
    assert got == pytest.approx(float(want), rel=1e-5)
    # Supervised: the score follows the ground truth with the measurement and mask held fixed.
    assert strat.validation_step((x, other))["val_kspace_consistency_tta"] != pytest.approx(got)


def test_spectra_has_no_step_budget_early_stop_or_latency_of_its_own() -> None:
    _assert_no_latency_and_no_early_stop(spectra_mod)
    # Changed on purpose (F9): the ssdu_holdout objective reads the step budget; kspace_consistency does not.
    assert "require_step_budget" in inspect.getsource(spectra_mod)
    assert set(SpectraTTAConfig.model_fields) == {
        "lambda_consistency",
        "freeze_backbone",
        "objective",
        "theta_fraction",
        "holdout_fraction",
        "split_seed",
    }
    assert SpectraTTAConfig().objective == "kspace_consistency"


# --- ttt (test_time_adaptation_strategy.py) --------------------------------------------------


def test_ttt_trains_squared_l2_of_the_masked_fftnc_residual() -> None:
    from spectramr.infrastructure.physics.fft_ops import fftnc

    strat, env = _ttt()
    batch, x, tgt, mask, meas = _kspace_batch()
    losses = strat._compute_losses_impl(x, tgt, 0, batch=batch)
    pred = env.generator(x)
    want = torch.norm((fftnc(pred, dims=(-2, -1)) - meas) * mask) ** 2
    # ``dc_loss`` is the registered per-entry mean; the objective stays the summed energy.
    entries = 2 * mask.expand_as(meas).sum()
    torch.testing.assert_close(losses["dc_loss"], want / entries)
    torch.testing.assert_close(losses["g_total_loss"], strat.consistency_weight * want)


def test_ttt_adapts_every_generator_parameter_through_the_shared_optimizer() -> None:
    strat, env = _ttt()
    # No freeze anywhere in the class: the docstring's "freeze encoder" is not implemented.
    assert "requires_grad" not in inspect.getsource(ttt_mod)
    batch, x, tgt, *_ = _kspace_batch()
    closure = strat.train_step(batch, 0, input_batch=x, target_batch=tgt)[0]
    assert closure["optimizer"] is env.opt_g and closure["model"] is env.generator


def test_ttt_step_budget_is_adaptation_steps_with_n_minus_1_inner_steps() -> None:
    strat, env = _ttt(steps=4)
    batch, x, tgt, *_ = _kspace_batch()
    strat.amp_helper, strat.amp_policy, strat.context = MagicMock(), MagicMock(), MagicMock()
    strat.train_step(batch, 0, input_batch=x, target_batch=tgt)[0]["closure"]()
    assert strat.num_adaptation_steps == 4
    assert env.opt_g.step.call_count == 3


def test_ttt_reads_adaptation_lr_and_never_applies_it_defect() -> None:
    uses = re.findall(r"self\.adaptation_lr\b\s*(\S)", inspect.getsource(ttt_mod))
    assert uses and set(uses) == {"="}


def test_ttt_has_no_latency_or_early_stop() -> None:
    _assert_no_latency_and_no_early_stop(ttt_mod)


# --- ulf_redegrad_tta (ulf_redegrad_tta_strategy.py) -----------------------------------------


class _Translator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x, field_strength=None, contrast_id=None):
        return self.conv(x)


class _CountingAdam(torch.optim.Adam):
    steps = 0

    def step(self, *args, **kwargs):
        type(self).steps += 1
        return super().step(*args, **kwargs)


def test_ulf_trains_supervised_l1_and_adapts_with_the_redegradation_mse() -> None:
    model = _Translator()
    batch = {
        "input": torch.rand(2, 1, 8, 8),
        "target": torch.rand(2, 1, 8, 8),
        "field_strength_target": torch.tensor([1.5, 3.0]),
    }
    strat = inline_strategy(ulf_mod.UlfReDegradationTTAStrategy, model, {"l1": 1.0})
    out = inline_step(strat, batch)
    torch.testing.assert_close(out["loss_l1"], F.l1_loss(model(batch["input"]), batch["target"]))
    # The adaptation proxy is the MSE of the re-degraded prediction against the source (no target).
    assert 'shared_loss("l2")(op.apply(pred, contrast_id), source)' in inspect.getsource(ulf_mod)


def test_ulf_runs_every_budgeted_step_with_no_early_stop_and_restores_the_weights() -> None:
    model = _Translator()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    _CountingAdam.steps = 0
    with patch.object(torch.optim, "Adam", _CountingAdam):
        redegrad_tta_render(
            model,
            torch.rand(1, 1, 8, 8),
            torch.tensor([1.5]),
            adaptation_steps=6,
            adaptation_lr=1e-9,
            consistency_weight=1.0,
            forward_op=UlfLowpassOperator.constant_cutoff(0.5),
        )
    assert _CountingAdam.steps == 6
    assert all(torch.equal(v, base[k]) for k, v in model.state_dict().items())
    _assert_no_latency_and_no_early_stop(ulf_mod)


def test_ulf_adapts_every_requires_grad_parameter_without_a_host_sync() -> None:
    source = inspect.getsource(redegrad_tta_render)
    assert "if p.requires_grad" in source
    assert "float(r" not in source and ".item()" not in source


# --- TestTimeOptimizer and the tto objective registry ---------------------------------------


def test_tto_optimizer_runs_exactly_num_steps_and_does_not_read_ttoconfig() -> None:
    from spectramr.config.schemas.training.tto import TTOConfig

    opt = tto_optimizer.TestTimeOptimizer(projector=MagicMock(), num_steps=5, lambda_sparsity=0.0)
    leaf = torch.zeros(4, 3, requires_grad=True)
    params = MagicMock()
    params.is_valid.return_value = True
    params.to_list.return_value = [leaf]
    params.means, params.opacity, params.features = torch.zeros(4, 3), None, None
    opt.param_extractor = MagicMock(extract=MagicMock(return_value=params))
    opt.renderer = MagicMock()
    opt.renderer.render.return_value = torch.zeros(1, 1, 8, 8, requires_grad=True)
    opt.renderer.match_target_shape.side_effect = lambda pred, _t: pred
    opt.renderer._prepare_kspace_coords.return_value = torch.zeros(64, 3)
    with patch.object(tto_optimizer.GaussianUpdater, "update", return_value="refined"):
        _, history = opt.refine(MagicMock(), torch.zeros(1, 1, 8, 8))
    assert len(history) == 5  # no early stop; only the NaN break leaves the loop
    assert "TTOConfig" not in inspect.getsource(tto_optimizer)
    assert TTOConfig().num_steps == 50 == tto_optimizer.TestTimeOptimizer.__init__.__defaults__[0]
    assert "early" not in inspect.getsource(tto_optimizer).lower()
    assert "cuda.Event" not in inspect.getsource(tto_optimizer)


def test_tto_objective_registry_holds_tissue_map_objectives_not_weight_objectives() -> None:
    assert tuple(tto_objectives.TTO_OBJECTIVES) == ("bloch_signal",)
    bloch = tto_objectives.TTO_OBJECTIVES["bloch_signal"]
    assert bloch.required_keys == ("rho", "t1", "t2")
    assert set(inspect.signature(bloch.data_term).parameters) == {"self", "fields"}
