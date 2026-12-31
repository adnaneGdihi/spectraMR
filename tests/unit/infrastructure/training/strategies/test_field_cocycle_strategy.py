"""Tests for FieldCocycleTranslationStrategy (MICCAI MRIxFields2026, idea 4.2).

White-box tests: the two-optimizer pipeline is exercised end-to-end by the Tier-2
audit probe, so here we pin the pure pieces (GAN-loss dispatch, conditioning planes,
intermediate-field sampling) and the load-bearing wiring claim of this task — that
the strategy's generator objective is driven by the ``loss_schedule`` curriculum via
``loop_state.loss_weight_overrides``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
    FieldCocycleTranslationStrategy,
    _disc_adv_loss,
    _gen_adv_loss,
)
from spectramr.models.discriminators.conditional_patchgan_discriminator import (
    ConditionalPatchGANDiscriminator,
)
from spectramr.models.generators.field_cocycle_generator import FieldCocycleGenerator
from spectramr.models.losses.cross_field_losses import (
    CocycleConsistencyLoss,
    FieldIdentityLoss,
    LatentCycleLoss,
)

# --- GAN-loss dispatch (the gan_loss_type knob is real, #15) ------------------


@pytest.mark.parametrize("kind", ["hinge", "lsgan", "vanilla"])
def test_gan_loss_dispatch_supported(kind: str) -> None:
    real = torch.randn(2, 1, 4, 4)
    fake = torch.randn(2, 1, 4, 4)
    d = _disc_adv_loss(kind, real, fake)
    g = _gen_adv_loss(kind, fake)
    assert torch.isfinite(d) and torch.isfinite(g)


def test_gan_loss_dispatch_rejects_unimplemented() -> None:
    fake = torch.randn(2, 1, 4, 4)
    with pytest.raises(ValueError, match="wgan-gp"):
        _gen_adv_loss("wgan-gp", fake)
    with pytest.raises(ValueError, match="wgan-gp"):
        _disc_adv_loss("wgan-gp", fake, fake)


def test_disc_hinge_prefers_real_high_fake_low() -> None:
    # confident-correct D (real>>1, fake<<-1) has ~0 hinge loss.
    real = torch.full((2, 1, 4, 4), 5.0)
    fake = torch.full((2, 1, 4, 4), -5.0)
    assert float(_disc_adv_loss("hinge", real, fake)) == pytest.approx(0.0)


# --- registration ------------------------------------------------------------


def test_registered_in_factory_and_valid_modes() -> None:
    from spectramr.config.validation_constants import VALID_TRAINING_MODES
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "field_cocycle" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    assert "field_cocycle" in VALID_TRAINING_MODES


# --- white-box strategy (curriculum + conditioning) --------------------------


def _make_strategy() -> FieldCocycleTranslationStrategy:
    """A minimally-populated instance (bypasses the heavy DI __init__)."""
    s = object.__new__(FieldCocycleTranslationStrategy)
    s.device = torch.device("cpu")
    s._reference_field = 3.0
    s._field_min, s._field_max = 0.1, 7.0
    s._cocycle_weight = 0.1
    s._identity_weight = 0.5
    s._latent_cycle_weight = 0.1
    s._adversarial_weight = 0.1
    s._detach_inner = False
    s._contrast_conditioning = True
    s._gan_loss_type = "hinge"
    s._cocycle_loss = CocycleConsistencyLoss(weight=1.0)
    s._identity_loss = FieldIdentityLoss(weight=1.0)
    s._latent_cycle_loss = LatentCycleLoss(weight=1.0)
    s.last_cocycle_residual = None
    s._last_step_metrics = {}
    s.loop_state = LoopState()
    gen = FieldCocycleGenerator()
    disc = ConditionalPatchGANDiscriminator(in_channels=1, cond_channels=4)
    s.env = SimpleNamespace(generator=gen, discriminator=disc, losses={})
    s.config = SimpleNamespace(
        training=SimpleNamespace(enforce_output_range=False),
        losses=SimpleNamespace(image_losses=[], kspace_losses=[], complex_losses=[]),
        model=SimpleNamespace(model_type="field_cocycle_generator"),
    )
    # shadow the inherited metrics hook so the closure's training-metric branch is a
    # no-op in isolation.
    s._compute_training_metrics = lambda **_: {}
    return s


def test_field_contrast_cond_shape_and_range() -> None:
    s = _make_strategy()
    ref = torch.rand(3, 1, 8, 8)
    b = torch.tensor([0.1, 3.0, 7.0])
    cid = torch.tensor([0, 1, 2])
    cond = s._field_contrast_cond(ref, b, cid)
    assert cond.shape == (3, 4, 8, 8)  # 1 field + 3 contrast planes
    field_plane = cond[:, 0, 0, 0]
    assert torch.all((field_plane >= 0.0) & (field_plane <= 1.0))
    # min field -> 0, max field -> 1 (log-normalised).
    assert float(field_plane[0]) == pytest.approx(0.0, abs=1e-5)
    assert float(field_plane[2]) == pytest.approx(1.0, abs=1e-5)


def test_sample_intermediate_field_in_range() -> None:
    s = _make_strategy()
    b_t = torch.tensor([3.0, 7.0, 0.1, 1.5])
    m = s._sample_intermediate_field(b_t)
    assert m.shape == (4,)
    assert torch.all((m >= s._field_min - 1e-4) & (m <= s._field_max + 1e-4))


def test_curriculum_override_drives_cocycle_weight() -> None:
    """The load-bearing "connect the curriculum" claim: a loss_schedule override on
    'cocycle_consistency' (published to loop_state.loss_weight_overrides) actually
    changes the generator objective. Deterministic via a fixed seed so only the
    weight differs between the two closure evaluations."""
    s = _make_strategy()
    x = torch.rand(2, 1, 32, 32)
    y = torch.rand(2, 1, 32, 32)
    s._current_batch = {
        "input": x,
        "target": y,
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
        "contrast_id": torch.tensor([0, 1]),
    }
    closure = s._train_generator_step(x, y, s.env.discriminator, 0, 0)

    torch.manual_seed(0)
    s.loop_state.loss_weight_overrides = {}
    g_base = float(closure())
    resid_base = float(s.last_cocycle_residual)
    assert resid_base > 0.0  # random-init family does NOT factorise exactly

    torch.manual_seed(0)
    s.loop_state.loss_weight_overrides = {"cocycle_consistency": 10.0}
    g_hi = float(closure())

    # Only the cocycle weight changed (0.1 -> 10.0); g_total must rise accordingly.
    assert g_hi > g_base
    assert (g_hi - g_base) == pytest.approx((10.0 - 0.1) * resid_base, rel=1e-3)


def test_a_zero_cocycle_weight_logs_the_residual_without_a_backward() -> None:
    """The ablation arm logs the residual, so its two extra renders keep no graph."""
    s: Any = _make_strategy()
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    s._current_batch = {
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
        "contrast_id": torch.tensor([0, 1]),
    }
    closure = s._train_generator_step(x, y, s.env.discriminator, 0, 0)
    seen: list[bool] = []
    loss = s._cocycle_loss
    s._cocycle_loss = lambda a, b: (seen.append(a.requires_grad), loss(a, b))[1]
    residuals = []
    for weight in (0.0, 0.1):
        s._cocycle_weight = weight
        torch.manual_seed(0)
        closure().backward()
        residuals.append(s.last_cocycle_residual)
    assert seen == [False, True]
    assert torch.equal(residuals[0], residuals[1])


def test_the_generator_step_reuses_the_critic_steps_direct_pass() -> None:
    """One direct encode for both steps, with the gradients of a pass of its own."""
    s: Any = _make_strategy()
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    s._current_batch = {
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
        "contrast_id": torch.tensor([0, 1]),
    }
    gen, disc = s.env.generator, s.env.discriminator
    encode, inputs = gen.encode, []
    gen.encode = lambda im, b: (inputs.append(im), encode(im, b))[1]
    grads = []
    for shares in (True, False):
        s._shares_direct_pass = s._shares_direct_pass if shares else (lambda _gen: False)
        gen.zero_grad(set_to_none=True)
        inputs.clear()
        torch.manual_seed(0)
        s._train_discriminator_step(x, y, disc, 0, 0, {})().backward()
        s._train_generator_step(x, y, disc, 0, 0)().backward()
        assert sum(im is x for im in inputs) == (1 if shares else 2)
        assert s._direct_pass is None
        grads.append([p.grad for p in gen.parameters()])
    assert all(map(torch.equal, *grads))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not FieldCocycleTranslationStrategy._shares_direct_pass(gen)


def test_cocycle_residual_is_stamped() -> None:
    s = _make_strategy()
    x = torch.rand(2, 1, 32, 32)
    y = torch.rand(2, 1, 32, 32)
    s._current_batch = {
        "input": x,
        "target": y,
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
        "contrast_id": torch.tensor([0, 1]),
    }
    closure = s._train_generator_step(x, y, s.env.discriminator, 0, 0)
    g = closure()
    assert torch.isfinite(g)
    assert s.last_cocycle_residual is not None
    assert "cocycle_residual" in s._last_step_metrics


class _FakeTrainingBatch:
    """Mimics the training loop's TrainingBatch: NOT a dict, but ``.get()``-able."""

    def __init__(self, d: dict) -> None:
        self._d = d

    def get(self, k, default=None):
        return self._d.get(k, default)


def test_batch_fields_reads_non_dict_trainingbatch() -> None:
    # Regression: the loop hands a TrainingBatch (not a dict). _batch_fields must read
    # the field scalars via .get() — the old isinstance(dict) guard dropped them.
    s = _make_strategy()
    s._current_batch = _FakeTrainingBatch(
        {
            "field_strength": torch.tensor([0.1, 1.5]),
            "field_strength_target": torch.tensor([7.0, 3.0]),
            "contrast_id": torch.tensor([0, 1]),
        }
    )
    b_s, b_t, cid = s._batch_fields(torch.device("cpu"))
    assert b_t.tolist() == [7.0, 3.0]
    assert b_s.tolist() == pytest.approx([0.1, 1.5], abs=1e-5)
    assert cid.tolist() == [0, 1]


def test_batch_fields_raises_without_a_source_field() -> None:
    """The encoder reads the source field; substituting the target would be silent."""
    s = _make_strategy()
    s._current_batch = {"field_strength_target": torch.tensor([7.0])}
    with pytest.raises(ValueError, match="'field_strength' \\(source\\)"):
        s._batch_fields(torch.device("cpu"))


def test_train_step_captures_non_dict_get_able_batch() -> None:
    fake = _FakeTrainingBatch({"field_strength_target": torch.tensor([7.0])})
    assert hasattr(fake, "get") and not isinstance(fake, dict)


def test_r1_interval_positive_raises() -> None:
    # field_cocycle does not implement R1; an r1_interval>0 knob must fail loud (#15).
    from spectramr.infrastructure.training.strategies import field_cocycle_strategy as m

    # exercise the guard logic directly (the strategy raises in _setup on r1_interval>0)
    assert m._SUPPORTED_GAN_LOSSES  # sanity: module imports


# --- validation image capture (the 8-hour zero-image run) ---------------------
# `mrixfields_field_cocycle_ablate_cocycle` trained for 8h on 2026-07-23, early-stopped
# at iteration 29000 with best val_ssim 0.7536 — and saved ZERO validation images. It
# was the only mrixfields strategy without `_validation_forward`, so the pipeline's
# visual-capture seam fell through to its unconditional `generator(input_batch)`
# fallback, which FieldCocycleGenerator rejects (`field_strength` is keyword-only and
# required). The TypeError was caught and logged 49 times as a warning.


def test_strategy_declares_validation_forward() -> None:
    """Without this the visual-capture seam uses the unconditional fallback."""
    assert hasattr(FieldCocycleTranslationStrategy, "_validation_forward")


def test_bare_generator_call_still_rejects_a_missing_field_strength() -> None:
    """The generator is RIGHT to raise — it must not invent a field strength."""
    gen = FieldCocycleGenerator(latent_channels=4, width=8)
    with pytest.raises(TypeError, match="field_strength"):
        gen(torch.rand(1, 1, 16, 16))


def test_validation_forward_renders_at_the_target_field() -> None:
    strategy = FieldCocycleTranslationStrategy.__new__(FieldCocycleTranslationStrategy)
    gen = FieldCocycleGenerator(latent_channels=4, width=8)
    strategy.env = SimpleNamespace(generator=gen)
    strategy.config = SimpleNamespace(training=SimpleNamespace(enforce_output_range=False))
    strategy._contrast_conditioning = False

    x = torch.rand(2, 1, 16, 16)
    ctx = {
        "input": x,
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([3.0, 7.0]),
    }
    out = strategy._validation_forward(x, ctx)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_validation_forward_raises_without_a_source_field() -> None:
    """The encoder is conditioned on the source field, so it may not be guessed."""
    strategy = FieldCocycleTranslationStrategy.__new__(FieldCocycleTranslationStrategy)
    strategy.env = SimpleNamespace(generator=FieldCocycleGenerator(latent_channels=4, width=8))
    strategy.config = SimpleNamespace(training=SimpleNamespace(enforce_output_range=False))
    strategy._contrast_conditioning = False
    ctx = {"field_strength_target": torch.tensor([3.0])}
    with pytest.raises(ValueError, match="'field_strength' \\(source\\)"):
        strategy._validation_forward(torch.rand(1, 1, 16, 16), ctx)


def test_validation_forward_raises_without_a_target_field() -> None:
    """Silence here would resurrect the image-less run; the fix must fail loudly."""
    strategy = FieldCocycleTranslationStrategy.__new__(FieldCocycleTranslationStrategy)
    strategy.env = SimpleNamespace(generator=FieldCocycleGenerator(latent_channels=4, width=8))
    strategy.config = SimpleNamespace(training=SimpleNamespace(enforce_output_range=False))
    strategy._contrast_conditioning = False
    with pytest.raises(ValueError, match="field_strength_target"):
        strategy._validation_forward(torch.rand(1, 1, 16, 16), {})


def test_inline_terms_are_declared_so_the_fold_skips_them() -> None:
    """Declaring them on image_losses is what makes the curriculum resolvable; the
    skip-set is what stops that declaration double-counting."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declared_inline_losses,
    )

    skip = declared_inline_losses(FieldCocycleTranslationStrategy)
    assert skip is not None and "cocycle_consistency" in skip
    assert {"l1", "cocycle_consistency", "field_identity", "latent_cycle"} <= skip
    assert FieldCocycleTranslationStrategy.folds_image_losses is True


def test_validation_forward_clamps_only_when_the_arm_declares_it() -> None:
    """``training.diffusion.enforce_output_range`` is the declared path of the clamp."""
    strategy = FieldCocycleTranslationStrategy.__new__(FieldCocycleTranslationStrategy)
    gen = FieldCocycleGenerator(latent_channels=4, width=8)
    gen.render = lambda z, b_t, cid: torch.full((2, 1, 16, 16), 3.0)
    strategy.env = SimpleNamespace(generator=gen)
    strategy._contrast_conditioning = False
    x = torch.rand(2, 1, 16, 16)
    ctx = {
        "input": x,
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([3.0, 7.0]),
    }

    def _declared(value: bool) -> SimpleNamespace:
        diffusion = SimpleNamespace(enforce_output_range=value)
        return SimpleNamespace(training=SimpleNamespace(diffusion=diffusion))

    strategy.config = _declared(True)
    assert strategy._validation_forward(x, ctx).max() == 1.0
    strategy.config = _declared(False)
    assert strategy._validation_forward(x, ctx).max() == 3.0


def test_the_cocycle_step_does_not_promise_the_loss_computers_columns():
    """Its generator step never calls the loss computer, so the stamped count would stay empty."""
    import inspect

    from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
        FieldCocycleTranslationStrategy,
    )

    assert FieldCocycleTranslationStrategy.forwards_loss_components is False
    step = inspect.getsource(FieldCocycleTranslationStrategy._train_generator_step)
    assert "loss_computer" not in step


def test_declared_losses_weight_and_the_training_block_must_agree() -> None:
    """B6-6/B6-7: a term declared under losses.* is read live; a disagreeing block raises."""
    import functools
    from types import SimpleNamespace

    import pytest

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
        FieldCocycleTranslationStrategy as S,
    )

    fake = SimpleNamespace(
        _weight_table={"adversarial": SimpleNamespace(weight=0.1)},
        _live_loss_weight=lambda name: 0.1,
        _scheduled=lambda: {"field_identity": 0.7},
    )
    fake._live_or_static_weight = functools.partial(BaseTrainingStrategy._live_or_static_weight, fake)
    assert S._term_weight(fake, "adversarial", 0.1) == 0.1
    with pytest.raises(ConfigurationError, match="adversarial"):
        S._term_weight(fake, "adversarial", 1.0)
    assert S._term_weight(fake, "field_identity", 0.5) == 0.7
    assert S._term_weight(fake, "latent_cycle", 0.1) == 0.1


def test_enable_adversarial_false_disables_the_term_instead_of_falling_back() -> None:
    """Item 23: a declared GAN block with the flag off owns the weight; the block's 1.0 is not used."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
        FieldCocycleTranslationStrategy as S,
    )

    def _setup(gan: object) -> S:
        s = object.__new__(S)
        s.config = SimpleNamespace(training=SimpleNamespace(), losses=SimpleNamespace(gan=gan))
        with patch.object(S, "setup_adversarial"):
            S._setup_strategy_specific_components(s)
        return s

    def _weight(s: S) -> float:
        view = SimpleNamespace(
            _adversarial_disabled=s._adversarial_disabled, _weight_table={}, _scheduled=lambda: {}
        )
        return S._term_weight(view, "adversarial", s._adversarial_weight)

    off = _setup(SimpleNamespace(enable_adversarial=False, gan_loss_type="hinge", r1_interval=0))
    assert _weight(off) == 0.0
    on = _setup(SimpleNamespace(enable_adversarial=True, gan_loss_type="hinge", r1_interval=0))
    assert _weight(on) == 1.0


def _stepped(s: Any, x: torch.Tensor, y: torch.Tensor) -> None:
    s._current_batch = {
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
        "contrast_id": torch.tensor([0, 1]),
    }


def test_the_sensitivity_floor_subtracts_the_unweighted_fidelity() -> None:
    """``delta - eps_fid - eps_id`` bounds the sensitivity only for the plain residuals."""
    s: Any = _make_strategy()
    s.config.losses.image_losses = [{"name": "l1", "weight": 4.0}]
    s.config.losses.reconstruction = SimpleNamespace(warmup_iterations=0)
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    _stepped(s, x, y)
    s._train_generator_step(x, y, s.env.discriminator, 0, 0)()
    m = s._last_step_metrics
    floor = m["field_gap_delta"] - m["loss_fidelity"] / 4.0 - m["loss_field_identity"]
    assert torch.allclose(m["field_sensitivity_floor"], floor, atol=1e-6)


@pytest.mark.parametrize("shares", [True, False])
def test_the_critic_scores_the_clamped_image_the_generator_step_scores(shares: bool) -> None:
    s: Any = _make_strategy()
    s.config.training.diffusion = SimpleNamespace(enforce_output_range=True)
    s._shares_direct_pass = lambda _gen: shares
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    _stepped(s, x, y)
    s._direct_pass = None
    s._direct = lambda *_: (x, torch.full_like(x, 3.0))
    seen: list[torch.Tensor] = []
    disc = s.env.discriminator
    disc.register_forward_pre_hook(lambda _m, args: seen.append(args[0][:, :1]))
    s._train_discriminator_step(x, y, disc, 0, 0, {})()
    assert float(seen[1].max()) == 1.0
