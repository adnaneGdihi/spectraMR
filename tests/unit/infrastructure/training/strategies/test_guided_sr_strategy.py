"""Unit tests for GuidedSuperResolutionStrategy reference extraction and input building."""

import pytest
import torch


def _strategy(slab: int = 3):
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    st = object.__new__(GuidedSuperResolutionStrategy)
    st._ref_slab_size = slab
    return st


@pytest.mark.parametrize(
    ("mode", "size", "first"),
    [("center_slice", 1, 4), ("center_slab", 3, 3), ("random_slice", 1, None), ("random_slab", 3, None)],
)
def test_the_reference_is_slices_of_the_depth_axis(mode, size, first):
    volume = torch.randn(2, 1, 16, 12, 8)  # [B, C, H, W, D], D != H != W
    ref, start = _strategy()._extract_reference(volume, mode=mode)
    assert torch.equal(ref, volume[..., start : start + size])
    assert 0 <= start <= 8 - size
    assert first is None or start == first


def test_a_2d_batch_is_refused_rather_than_referenced_with_the_target():
    with pytest.raises(ValueError, match="the target itself"):
        _strategy()._extract_reference(torch.randn(2, 1, 64, 64), mode="random_slab")


@pytest.mark.parametrize(("mode", "depth"), [("random_slab", 3), ("center_slice", 1)])
def test_a_reference_as_deep_as_the_volume_is_refused(mode, depth):
    with pytest.raises(ValueError, match="whole target"):
        _strategy()._extract_reference(torch.randn(1, 1, 8, 8, depth), mode=mode)


def test_an_unknown_reference_mode_raises():
    with pytest.raises(ValueError, match="Unknown reference mode"):
        _strategy()._extract_reference(torch.randn(1, 1, 8, 8, 4), mode="invalid")


def test_the_reference_is_placed_where_it_was_taken_from():
    ulf = torch.zeros(1, 1, 8, 8, 6)
    ref = torch.full((1, 1, 8, 8, 2), 42.0)
    padded = _strategy()._build_reference_input(ulf, ref, start=4)[:, 1:]
    assert torch.equal(padded[..., 4:6], ref)
    assert torch.count_nonzero(padded[..., :4]) == 0


def _guided_sr_step(discriminator=None, scale=float("nan")):
    """GuidedSR's real step closures; the reconstruction term is ``scale`` times the mean."""
    import types
    from unittest.mock import MagicMock

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )
    from spectramr.models.losses.computers.base import LossOutput

    gen = torch.nn.Conv3d(2, 1, 3, padding=1)
    st = object.__new__(GuidedSuperResolutionStrategy)
    st.loop_state = types.SimpleNamespace(iteration=0, epoch=0)
    st.device = torch.device("cpu")
    st.env = types.SimpleNamespace(
        generator=gen, losses={}, discriminator=discriminator, opt_g=torch.optim.SGD(gen.parameters(), 0.1)
    )
    if discriminator is not None:
        vars(st.env)["opt_d"] = torch.optim.SGD(discriminator.parameters(), 0.1)
        st._lambda_adv, st._bce_loss = 1.0, torch.nn.BCEWithLogitsLoss()
    st._ref_mode, st._ref_slab_size = "center_slice", 1
    st._lambda_recon = 1.0
    st._lambda_content_preservation = 0.0
    st._lambda_ref_consistency = 0.0
    l1 = torch.nn.L1Loss()
    st._ssim_loss = st._hfen_loss = st._content_criterion = st._ref_criterion = l1

    def _recon(pred, target, **_):
        return LossOutput(total=pred.mean() * scale, components={}, metrics={})

    st.loss_computer = MagicMock()
    st.loss_computer.compute.side_effect = _recon
    x = torch.rand(1, 1, 16, 16, 3)
    return st.train_step({"input": x, "target": x.clone()}, epoch=0), gen


def test_a_non_finite_generator_loss_reaches_the_executor_guard_and_raises():
    """#1471: the executor's pre-backward guard owns the non-finite rule. Without a
    GradScaler it must raise on GuidedSR's real closure before any weight moves."""
    from unittest.mock import MagicMock

    from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
    from spectramr.infrastructure.training.step_executor import StepExecutor

    steps, gen = _guided_sr_step()
    before = [p.detach().clone() for p in gen.parameters()]
    helper = MagicMock(device_type="cpu", enabled=False, scaler=None)
    executor = StepExecutor(amp_helper=helper, amp_policy=AMPPolicy())
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        executor.execute_step(steps, epoch=0, global_step=0)
    for p, b in zip(gen.parameters(), before, strict=True):
        assert torch.equal(p.detach(), b)


def test_the_closure_returns_the_non_finite_loss_instead_of_raising_itself():
    """Under AMP the scaler, not the closure, decides; so the closure hands the
    real value back and never raises on it."""
    steps, _ = _guided_sr_step()
    loss = steps[0]["closure"]()
    assert not torch.isfinite(loss)
    assert loss.grad_fn is not None


def test_the_generator_step_leaves_no_gradient_in_the_critic():
    """Accumulated generator gradients must not reach the critic's update."""
    disc = torch.nn.Conv2d(1, 1, 3, padding=1)
    steps, gen = _guided_sr_step(disc, scale=1.0)
    steps[0]["closure"]().backward()
    assert gen.weight.grad is not None and disc.weight.grad is None
    steps[1]["closure"]().backward()
    assert disc.weight.grad is not None


def test_validation_input_carries_no_ground_truth_reference():
    """Regression for ULF-12: the val reference must not be built from the HF target."""
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    seen = {}

    def generator(x):
        seen["input"] = x.detach().clone()
        return torch.zeros(x.shape[0], 1, *x.shape[2:])

    loss_out = SimpleNamespace(total=torch.tensor(0.5))
    loss_computer = SimpleNamespace(compute=lambda **kwargs: loss_out)
    strategy = object.__new__(GuidedSuperResolutionStrategy)
    strategy.loop_state = SimpleNamespace(iteration=0, epoch=0)
    strategy.env = SimpleNamespace(generator=SimpleNamespace(eval=lambda: None), losses={})
    strategy.loss_computer = loss_computer
    strategy._ref_slab_size = 2
    strategy._ref_mode = "random_slab"
    strategy.device = torch.device("cpu")
    strategy.env.generator = lambda x: generator(x)
    strategy.env.generator.eval = lambda: None

    ulf = torch.zeros(1, 1, 8, 16, 16)
    hf = torch.full((1, 1, 8, 16, 16), 0.7)
    strategy.validation_step({"input": ulf, "target": hf})

    reference_part = seen["input"][:, 1:]
    assert torch.count_nonzero(reference_part) == 0


def test_val_psnr_is_the_image_psnr_not_a_function_of_the_total_loss():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    strategy = object.__new__(GuidedSuperResolutionStrategy)
    strategy.loop_state = SimpleNamespace(iteration=0, epoch=0)
    gen = lambda x: torch.zeros(x.shape[0], 1, *x.shape[2:])  # noqa: E731
    gen.eval = lambda: None
    strategy.env = SimpleNamespace(generator=gen, losses={})
    strategy.loss_computer = SimpleNamespace(
        compute=lambda **kw: SimpleNamespace(total=torch.tensor(123.0))
    )
    strategy._ref_slab_size, strategy._ref_mode = 2, "random_slab"
    strategy.device = torch.device("cpu")
    hf = torch.zeros(1, 1, 8, 16, 16)
    hf[..., 0, 0, :] = 1.0
    out = strategy.validation_step({"input": torch.zeros_like(hf), "target": hf})
    mse = hf.pow(2).mean()
    assert out["val_psnr"] == pytest.approx(float(10 * torch.log10(1.0 / mse)), rel=1e-4)
    assert out["val_loss"] == 123.0


def test_validation_scores_the_loss_at_the_live_iteration_not_zero():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    seen = {}
    strategy = object.__new__(GuidedSuperResolutionStrategy)
    gen = lambda x: torch.zeros(x.shape[0], 1, *x.shape[2:])  # noqa: E731
    gen.eval = lambda: None
    strategy.env = SimpleNamespace(generator=gen, losses={})
    strategy.loop_state = SimpleNamespace(iteration=137, epoch=3)
    strategy.loss_computer = SimpleNamespace(
        compute=lambda **kw: seen.update(kw) or SimpleNamespace(total=torch.tensor(1.0))
    )
    strategy._ref_slab_size, strategy._ref_mode = 2, "random_slab"
    strategy.device = torch.device("cpu")
    hf = torch.zeros(1, 1, 8, 16, 16)
    strategy.validation_step({"input": torch.zeros_like(hf), "target": hf})
    assert seen["iteration"] == 137


def test_to_4d_folds_a_depth_last_batch_slice_by_slice():
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    vol = torch.randn(2, 1, 6, 4, 3)  # [B, C, H, W, D], D != H != W
    rows = GuidedSuperResolutionStrategy._to_4d(vol)
    assert rows.shape == (6, 1, 6, 4)
    for b in range(2):
        for d in range(3):
            assert torch.equal(rows[b * 3 + d], vol[b, :, :, :, d])
