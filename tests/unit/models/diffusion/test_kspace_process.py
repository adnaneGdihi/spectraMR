from itertools import pairwise
from typing import ClassVar

"""Tests for KSpaceUndersamplingProcess.

Validates physics-informed cold diffusion degradation operator.
"""

import pytest
import torch

from spectramr.models.diffusion.kspace_process import (
    DEFAULT_SAMPLING_STEPS,
    VALID_REVERSE_MODES,
    KSpaceUndersamplingProcess,
    PhysicsInformedColdDiffusion,
    measured_write_ceiling,
    member_generator,
    paired_magnitude,
    resolve_sampling_steps,
)
from tests.unit.models.diffusion._sampler_over_process import sampler_over  # noqa: E402 -- the file's imports follow its docstring


class TestKSpaceUndersamplingProcess:
    """Unit tests for KSpaceUndersamplingProcess."""

    @pytest.fixture
    def process(self) -> KSpaceUndersamplingProcess:
        return KSpaceUndersamplingProcess(
            num_timesteps=100,
            max_acceleration=8.0,
            center_fraction=0.08,
            mask_type="variable_density",
            seed=42,
        )

    def test_init(self, process: KSpaceUndersamplingProcess) -> None:
        """Test process initialization."""
        assert process.num_timesteps == 100
        assert process.max_accel == 8.0
        assert process.center_fraction == 0.08

    def test_q_sample_shape(self, process: KSpaceUndersamplingProcess) -> None:
        """Test q_sample returns correct shapes."""
        x_start = torch.randn(2, 2, 64, 64)  # [B, C, H, W]
        t = torch.tensor([50, 75])

        x_t, masks = process.q_sample(x_start, t)

        assert x_t.shape == x_start.shape
        assert masks.shape == (2, 1, 64, 64)

    def test_q_sample_full_sampling_at_t0(
        self, process: KSpaceUndersamplingProcess
    ) -> None:
        """At t=0, should have full sampling (R=1)."""
        x_start = torch.randn(1, 2, 64, 64)
        t = torch.tensor([0])

        x_t, masks = process.q_sample(x_start, t)

        # At t=0, mask should be all 1s (full sampling)
        assert masks.sum() == masks.numel(), "t=0 should have full sampling"
        assert torch.allclose(x_t, x_start), "t=0 output should equal input"

    def test_q_sample_max_undersampling_at_tmax(
        self, process: KSpaceUndersamplingProcess
    ) -> None:
        """At t=T-1, should have maximum undersampling."""
        x_start = torch.randn(1, 2, 64, 64)
        t = torch.tensor([99])  # T-1 for 100 timesteps

        x_t, masks = process.q_sample(x_start, t)

        # At t=T-1, mask should be sparse (R=max_accel)
        expected_fraction = 1.0 / process.max_accel
        actual_fraction = masks.sum() / masks.numel()

        # Allow some tolerance due to center fraction
        assert (
            actual_fraction < 0.3
        ), f"t=T-1 should have sparse sampling, got {actual_fraction}"

    def test_q_sample_monotonic_degradation(
        self, process: KSpaceUndersamplingProcess
    ) -> None:
        """Higher t should have sparser masks (more degradation)."""
        x_start = torch.randn(1, 2, 64, 64)

        fractions = []
        for t_val in [0, 25, 50, 75, 99]:
            t = torch.tensor([t_val])
            _, masks = process.q_sample(x_start, t)
            fractions.append((masks.sum() / masks.numel()).item())

        # Fractions should decrease with t
        for i in range(len(fractions) - 1):
            assert (
                fractions[i] >= fractions[i + 1]
            ), f"Sampling fraction should decrease: {fractions}"

    def test_center_always_sampled(self, process: KSpaceUndersamplingProcess) -> None:
        """Center frequencies (ACS) should always be sampled."""
        x_start = torch.randn(1, 2, 64, 64)
        t = torch.tensor([99])  # Maximum undersampling

        _, masks = process.q_sample(x_start, t)

        # Check center region
        # masks is shape [B, 1, H, W]
        # VariableDensityKSpaceAccelerator samples a 2D center patch in 2D sampling mode
        H, W = 64, 64
        num_rows = H
        num_cols = W

        # Calculate exactly the way `_apply_center_patch` calculates the center bounds
        center_h_size = max(1, int(num_rows * process.center_fraction))
        center_w_size = max(1, int(num_cols * process.center_fraction))
        start_h = (num_rows - center_h_size) // 2
        start_w = (num_cols - center_w_size) // 2
        end_h = start_h + center_h_size
        end_w = start_w + center_w_size

        # Extract the exact center square
        center_region = masks[0, 0, start_h:end_h, start_w:end_w]
        assert (
            center_region.float().min() == 1.0
        ), f"Center frequencies must always be sampled, got min {center_region.float().min()}"

    def test_mask_determinism_with_seed(self) -> None:
        """Test that same seed produces same masks."""
        process1 = KSpaceUndersamplingProcess(
            num_timesteps=100, max_acceleration=4.0, seed=42
        )
        process2 = KSpaceUndersamplingProcess(
            num_timesteps=100, max_acceleration=4.0, seed=42
        )

        x = torch.randn(1, 2, 32, 32)
        t = torch.tensor([50])

        _, mask1 = process1.q_sample(x, t)
        _, mask2 = process2.q_sample(x, t)

        assert torch.equal(mask1, mask2), "Same seed should produce same masks"

    def test_base_acceleration_stored(self) -> None:
        """Test that base_acceleration is stored when provided."""
        process = KSpaceUndersamplingProcess(
            num_timesteps=100,
            max_acceleration=8.0,
            base_acceleration=2.0,
            seed=42,
        )
        assert process.base_acceleration == 2.0

    def test_base_acceleration_default(self) -> None:
        """Test that base_acceleration defaults to 1.0."""
        process = KSpaceUndersamplingProcess(
            num_timesteps=100,
            max_acceleration=8.0,
            seed=42,
        )
        assert process.base_acceleration == 1.0

    def test_base_acceleration_causes_undersampling_at_t0(self) -> None:
        """Regression: base_acceleration>1 should degrade even at t=0.

        This test guards against the identity collapse bug where
        base_acceleration was not forwarded, defaulting to 1.0 and
        producing full sampling at low timesteps.
        """
        process = KSpaceUndersamplingProcess(
            num_timesteps=100,
            max_acceleration=8.0,
            base_acceleration=2.0,
            center_fraction=0.08,
            mask_type="uniform_cartesian",
            seed=42,
        )

        x_start = torch.randn(1, 2, 64, 64)
        t = torch.tensor([0])  # t=0 with base_acceleration=2.0

        x_t, masks = process.q_sample(x_start, t)

        # With base_acceleration=2.0, even t=0 should have ~50% sampling
        actual_fraction = (masks.sum() / masks.numel()).item()
        assert actual_fraction < 0.75, (
            f"base_acceleration=2.0 at t=0 should produce ~50% sampling, "
            f"got {actual_fraction * 100:.1f}%"
        )


class TestPhysicsInformedColdDiffusion:
    """Unit tests for PhysicsInformedColdDiffusion."""

    @pytest.fixture
    def mock_model(self):
        """Simple identity model for testing."""

        class MockModel(torch.nn.Module):
            def forward(self, x, t, **_kw):
                return x  # Identity

        return MockModel()

    @pytest.fixture
    def diffusion(self, mock_model) -> PhysicsInformedColdDiffusion:
        return sampler_over(
            model=mock_model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="hard",
            kspace_log_scaled=False,
        )

    def test_p_sample_hard_dc(self, diffusion: PhysicsInformedColdDiffusion) -> None:
        """Test hard data consistency is enforced."""
        B, C, H, W = 2, 2, 32, 32
        measurement = torch.randn(B, C, H, W)
        mask = torch.zeros(B, 1, H, W)
        mask[:, :, :, 10:20] = 1.0  # Some sampled columns

        x_t = torch.randn(B, C, H, W)
        # Use t=0 so we get final output without q_sample degradation
        t = torch.tensor([0, 0])

        x_out = diffusion.p_sample(x_t, t, measurement, mask)

        # Where mask=1, output should equal measurement (hard DC at t=0)
        mask_expanded = mask.expand_as(x_out)
        assert torch.allclose(
            x_out * mask_expanded, measurement * mask_expanded
        ), "Hard DC should preserve measured values"

    def test_p_sample_is_final_flag_matches_the_tensor_check(
        self, diffusion: PhysicsInformedColdDiffusion
    ) -> None:
        """``is_final`` from the caller's int equals reading ``t.min() <= 0`` off the tensor."""
        B, C, H, W = 2, 2, 32, 32
        torch.manual_seed(0)
        measurement = torch.randn(B, C, H, W)
        mask = torch.zeros(B, 1, H, W)
        mask[:, :, :, 10:20] = 1.0
        x_t = torch.randn(B, C, H, W)
        t = torch.tensor([0, 0])
        inferred = diffusion.p_sample(x_t, t, measurement, mask)
        declared = diffusion.p_sample(x_t, t, measurement, mask, is_final=True)
        assert torch.equal(inferred, declared)

    def test_sample_loop(self, diffusion: PhysicsInformedColdDiffusion) -> None:
        """Test full sampling loop completes."""
        measurement = torch.randn(1, 2, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        mask[:, :, :, ::4] = 0  # 4x undersampling

        x_out = diffusion.sample(measurement, mask)

        assert x_out.shape == measurement.shape
        # With hard DC and identity model, output should equal measurement
        # (since model returns input and DC replaces with measurement)

    def test_unknown_dc_method_raises_at_construction(self, mock_model) -> None:
        """An unimplemented dc_method must fail at BUILD, not mid-validation.

        Validated against the physics SSOT ``VALID_DC_METHODS`` in ``__init__``
        so a bad value fails loud at load (pitfall #9/#15), never silently mid
        reverse-diffusion.
        """
        with pytest.raises(ValueError, match="dc_method"):
            sampler_over(
                model=mock_model,
                num_timesteps=10,
                max_acceleration=4.0,
                center_fraction=0.08,
                dc_method="bogus",
                kspace_log_scaled=False,
            )

    def test_no_dc_builds_under_an_unconstrained_reverse_loop(self, mock_model) -> None:
        """The nc-control arm (dc_method none, reverse_dc unconstrained) builds and samples.

        Regression for experiment_43_nc_control_gridded: the generator accepted
        ``none`` and forwarded it, and this constructor raised at every validation.
        """
        diff = sampler_over(
            model=mock_model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="none",
            reverse_mode="replace_freeze_dc",
            reverse_dc="unconstrained",
            kspace_log_scaled=False,
        )
        measurement = torch.randn(1, 2, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        mask[:, :, :, ::4] = 0
        assert diff.sample(measurement, mask).shape == measurement.shape

    def test_no_dc_is_refused_where_the_loop_writes_dc(self, mock_model) -> None:
        """``none`` under a per-step DC loop has no operator to run, so it raises at build."""
        with pytest.raises(ValueError, match="unconstrained"):
            sampler_over(
                model=mock_model,
                num_timesteps=10,
                max_acceleration=4.0,
                center_fraction=0.08,
                dc_method="none",
                reverse_mode="replace_freeze_dc",
                kspace_log_scaled=False,
            )

    def test_p_sample_adaptive_delegates_to_model_dc_layer(self, mock_model) -> None:
        """dc_method='adaptive' must delegate to the model's learned dc_layer
        (the same operator it trained with), not raise.

        Regression for the kspace_filling kan_ablation_cnn_adc /
        legacy_dual_domain validation crash: the generator built
        ``AdaptiveDataConsistency`` but the sampler only knew hard/soft and
        raised ``Unknown dc_method 'adaptive'`` on the first validation sample.
        """
        from spectramr.infrastructure.physics.data_consistency import (
            AdaptiveDataConsistency,
        )

        mock_model.dc_layer = AdaptiveDataConsistency()
        diff = sampler_over(
            model=mock_model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="adaptive",
            kspace_log_scaled=False,
        )
        B, C, H, W = 2, 2, 32, 32
        x_t = torch.randn(B, C, H, W)
        t = torch.tensor([0, 0])
        measurement = torch.randn(B, C, H, W)
        mask = torch.zeros(B, 1, H, W)
        mask[:, :, :, 10:20] = 1.0

        x_out = diff.p_sample(x_t, t, measurement, mask)  # must not raise
        assert x_out.shape == x_t.shape
        assert torch.isfinite(x_out).all()

    def test_p_sample_learned_dc_method_without_dc_layer_raises(
        self, mock_model
    ) -> None:
        """A learned dc_method with no ``model.dc_layer`` to delegate to must
        fail loudly (pitfall #9), never silently skip DC."""
        diff = sampler_over(
            model=mock_model,  # bare identity model, no dc_layer attribute
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="adaptive",
            kspace_log_scaled=False,
        )
        x_t = torch.randn(2, 2, 32, 32)
        t = torch.tensor([0, 0])
        measurement = torch.randn(2, 2, 32, 32)
        mask = torch.zeros(2, 1, 32, 32)
        mask[:, :, :, 10:20] = 1.0
        with pytest.raises(ValueError, match="dc_layer"):
            diff.p_sample(x_t, t, measurement, mask)


class TestSamplerScheduleReuse:
    """Regression: the reverse-process degradation MUST use the same schedule
    the model was trained on.

    ``PhysicsInformedColdDiffusion`` previously built a *fresh*
    ``KSpaceUndersamplingProcess`` from the handful of scalars passed to it,
    falling back to library defaults for everything else: ``schedule_type
    ="linear"``, ``base_acceleration=1.0``, ``mask_type="variable_density"``.
    But the generator trains with a YAML-configured process (e.g. the
    experiment_11 step schedule, ``base_acceleration=2.0``, equispaced masks,
    7-bucket ``acceleration_range``). So the iterative sampler restored the
    model from masks it never saw at each timestep — a silent train/sample
    degradation-manifold desync that made multi-step ("true") cold diffusion
    operate on the wrong manifold (experiment_11 fix, 2026-06-09).

    The generator already exposes the correctly-configured ``kspace_process``;
    the sampler must reuse it as the SSOT.
    """

    def _model_with_process(self) -> torch.nn.Module:
        class GenLike(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # Distinctive NON-default schedule (mirrors the exp_11 YAML).
                self.kspace_process = KSpaceUndersamplingProcess(
                    num_timesteps=28,
                    max_acceleration=32.0,
                    base_acceleration=2.0,
                    center_fraction=0.08,
                    mask_type="uniform_cartesian",
                    schedule_type="step",
                    schedule_kwargs={
                        "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]
                    },
                    seed=42,
                )

            def forward(self, x, t, **_kw):
                return x

        return GenLike()

    def test_reuses_model_kspace_process_as_ssot(self) -> None:
        """The sampler reuses the model's configured process, not a fresh default."""
        model = self._model_with_process()
        diffusion = sampler_over(
            model=model,
            num_timesteps=28,
            max_acceleration=32.0,
            center_fraction=0.08,
            kspace_log_scaled=False,
        )
        # SSOT identity: same object, so the reverse trajectory degrades with
        # exactly the schedule the model trained against.
        assert diffusion.process is model.kspace_process
        # ...and therefore carries the training schedule, NOT the linear/base-1
        # variable-density default the bug produced.
        assert diffusion.process.base_acceleration == 2.0
        assert diffusion.process.mask_type == "uniform_cartesian"

    def test_reused_process_degrades_identically_to_training(self) -> None:
        """The sampler's per-timestep mask must match the model's training mask."""
        model = self._model_with_process()
        diffusion = sampler_over(
            model=model,
            num_timesteps=28,
            max_acceleration=32.0,
            center_fraction=0.08,
            kspace_log_scaled=False,
        )
        x = torch.randn(1, 2, 64, 64)
        for t_val in (2, 10, 25):
            t = torch.tensor([t_val])
            _, train_mask = model.kspace_process.q_sample(x, t)
            _, sampler_mask = diffusion.process.q_sample(x, t)
            assert torch.equal(
                train_mask, sampler_mask
            ), f"sampler mask at t={t_val} must match the training mask"

    def test_a_model_without_a_process_is_refused(self) -> None:
        """No library-default process is built: that was the train/sample desync."""

        class Bare(torch.nn.Module):
            def forward(self, x, t, **_kw):
                return x

        with pytest.raises(TypeError, match="exposes no kspace_process"):
            PhysicsInformedColdDiffusion(model=Bare(), num_timesteps=10, kspace_log_scaled=False)

    def test_a_stated_acceleration_that_disagrees_with_the_process_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"max_acceleration=4\.0 disagrees"):
            PhysicsInformedColdDiffusion(
                model=self._model_with_process(),
                num_timesteps=28,
                max_acceleration=4.0,
                kspace_log_scaled=False,
            )


class TestDynamicMask:
    """``enable_dynamic_mask`` was a dead façade knob — declared in
    ``AccelerationConfigSchema`` and set in every kspace_filling YAML, but read
    *nowhere* in ``src/`` (pitfall #15). So the cold-diffusion model trained on a
    SINGLE undersampling pattern per acceleration level: at R=2 every sample and
    every call produced the byte-identical mask.

    Wired 2026-06-09: when ``enable_dynamic_mask`` is on AND the process is in
    training mode, ``q_sample`` draws a fresh accelerator seed per sample, so the
    model sees many distinct patterns per R. The acceleration FRACTION is
    unchanged (still ``R(t)``) — only WHICH lines are kept varies. Gated on
    ``self.training`` so validation keeps the fixed seed and stays reproducible.
    """

    def _proc(self, dynamic: bool) -> KSpaceUndersamplingProcess:
        return KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=2.0,
            center_fraction=0.08,
            mask_type="equispaced",
            schedule_type="step",
            schedule_kwargs={
                "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]
            },
            seed=42,
            enable_dynamic_mask=dynamic,
        )

    @staticmethod
    def _n_distinct(masks: torch.Tensor) -> int:
        return int(torch.unique(masks.reshape(masks.shape[0], -1), dim=0).shape[0])

    def test_off_is_one_mask_per_acceleration(self) -> None:
        """Default (knob off): all samples at R=2 get the identical mask (the bug)."""
        proc = self._proc(dynamic=False).train()
        x = torch.randn(8, 4, 256, 256)
        t = torch.full((8,), 2, dtype=torch.long)  # R=2 bucket centre
        _, masks = proc.q_sample(x, t)
        assert self._n_distinct(masks) == 1

    def test_on_varies_pattern_per_sample_in_training(self) -> None:
        """Knob on + training: samples at the same R get DIFFERENT patterns."""
        proc = self._proc(dynamic=True).train()
        x = torch.randn(8, 4, 256, 256)
        t = torch.full((8,), 2, dtype=torch.long)
        _, masks = proc.q_sample(x, t)
        assert self._n_distinct(masks) > 1

    def test_on_preserves_acceleration_fraction(self) -> None:
        """Randomising the pattern must NOT change how many lines are kept."""
        proc = self._proc(dynamic=True).train()
        x = torch.randn(8, 4, 256, 256)
        t = torch.full((8,), 10, dtype=torch.long)  # R=8 bucket
        _, masks = proc.q_sample(x, t)
        counts = masks.reshape(8, -1).sum(dim=1)
        assert (
            int(counts.unique().numel()) == 1
        ), f"all samples at the same R must keep the same #lines, got {counts.tolist()}"

    def test_on_is_deterministic_in_eval(self) -> None:
        """Eval mode keeps the fixed seed → reproducible masks (validation-safe)."""
        proc = self._proc(dynamic=True).eval()
        x = torch.randn(8, 4, 256, 256)
        t = torch.full((8,), 2, dtype=torch.long)
        _, masks = proc.q_sample(x, t)
        assert self._n_distinct(masks) == 1


class TestReverseModeReplaceFreeze:
    """The corrected ``replace_freeze`` reverse process vs legacy ``additive``.

    Root cause (2026-07-11): the ``additive`` loop ``x += x0*(M_{t-1}-M_t)`` with
    an unbounded head, fed its own growing partial sum, blows the k-space
    magnitude up at inference (never at single-step training). ``replace_freeze``
    writes each revealed coefficient once (hard-DC'd, magnitude-bounded) and
    reveals from the NEXT SCHEDULED level, which provably bounds the output.
    """

    @pytest.fixture
    def huge_model(self):
        """A head that emits large constants regardless of input.

        Stands in for the unbounded ``complex_unet`` head drifting off-range on
        out-of-distribution multi-step states.
        """

        class HugeModel(torch.nn.Module):
            def forward(self, x, t, **_kw):
                return torch.full_like(x, 100.0)

        return HugeModel()

    @staticmethod
    def _make(model, reverse_mode: str, reverse_clip_ratio: float = 4.0):
        return sampler_over(
            model=model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="hard",
            reverse_mode=reverse_mode,
            reverse_clip_ratio=reverse_clip_ratio,
            kspace_log_scaled=False,
        )

    def test_default_reverse_mode_is_additive(self, huge_model) -> None:
        diff = sampler_over(model=huge_model, num_timesteps=10, kspace_log_scaled=False)
        assert diff.reverse_mode == "additive"

    def test_unknown_reverse_mode_raises_at_construction(self, huge_model) -> None:
        with pytest.raises(ValueError, match="reverse_mode"):
            self._make(huge_model, reverse_mode="bogus")

    def test_nonpositive_clip_ratio_raises(self, huge_model) -> None:
        with pytest.raises(ValueError, match="reverse_clip_ratio"):
            self._make(
                huge_model, reverse_mode="replace_freeze", reverse_clip_ratio=0.0
            )

    def test_replace_freeze_bounds_output_but_additive_blows_up(
        self, huge_model
    ) -> None:
        """The discriminating A/B: same unbounded head, same inputs.

        ``additive`` lets the output exceed the physical measured scale;
        ``replace_freeze`` caps every written magnitude at ``ratio·max|observed|``.
        """
        torch.manual_seed(0)
        b, c, h, w = 1, 2, 32, 32
        measurement = torch.randn(b, c, h, w)
        mask = torch.zeros(b, 1, h, w)
        mask[:, :, :, 12:20] = 1.0  # a measured band

        ratio = 4.0
        obs = (mask > 0).float()
        ceil = ratio * float((measurement.abs() * obs).amax())

        add_out = self._make(huge_model, "additive").sample(measurement, mask)
        rf_out = self._make(huge_model, "replace_freeze", ratio).sample(
            measurement, mask
        )

        # additive: unbounded head reaches ~100 >> the measured scale.
        assert float(add_out.abs().max()) > ceil
        # replace_freeze: never exceeds the fixed per-sample ceiling.
        assert float(rf_out.abs().max()) <= ceil + 1e-4

    def test_replace_freeze_preserves_observed_support(self, huge_model) -> None:
        """Observed coefficients stay pinned to the measurement (exact, idempotent)."""
        torch.manual_seed(1)
        measurement = torch.randn(1, 2, 32, 32)
        mask = torch.zeros(1, 1, 32, 32)
        mask[:, :, :, 8:16] = 1.0

        out = self._make(huge_model, "replace_freeze").sample(measurement, mask)
        m = mask.expand_as(out)
        assert torch.allclose(out * m, measurement * m, atol=1e-5)

    def test_replace_freeze_full_coverage_no_holes(self) -> None:
        """Every coefficient ends committed (observed or infilled) — no zero holes.

        Guards the strided-schedule ``t-1`` skip that would otherwise leave
        interior bands unrevealed.
        """
        torch.manual_seed(2)

        class ConstModel(torch.nn.Module):
            def forward(self, x, t, **_kw):
                return torch.full_like(x, 3.0)

        diff = self._make(ConstModel(), "replace_freeze")
        measurement = torch.randn(1, 2, 24, 24)
        mask = torch.zeros(1, 1, 24, 24)
        mask[:, :, :, 10:14] = 1.0

        out = diff.sample(measurement, mask)
        # Non-observed entries were all filled from the (nonzero) prediction, so
        # essentially no coefficient remains exactly zero.
        frac_zero = float((out.abs() < 1e-8).float().mean())
        assert frac_zero < 0.01, f"coverage holes: {frac_zero:.3f} of entries are zero"

    class _NestedCenterProcess(KSpaceUndersamplingProcess):
        """Deterministic nested center-block masks that CAP at 50% at t=0.

        Reproduces ``base_acceleration=2.0``: the least-degraded (t=0) mask keeps
        only the central half of k-space, and every higher-t mask is a strict
        subset (nested). Overriding ``q_sample`` sidesteps the stochastic mask
        generator so the terminal-reveal coverage bug is deterministic.
        """

        def q_sample(self, x_start, t, noise=None):  # type: ignore[override]
            t0 = int(t.reshape(-1)[0].item())
            w = x_start.shape[-1]
            frac = 0.5 * (1.0 - t0 / max(self.num_timesteps - 1, 1)) + 1.0 / w
            keep = max(1, min(w, round(frac * w)))
            lo = (w - keep) // 2
            mask = torch.zeros(
                x_start.shape[0], 1, *x_start.shape[2:], device=x_start.device
            )
            mask[..., lo : lo + keep] = 1.0
            return x_start * mask, mask

    @pytest.mark.parametrize("reverse_mode", ["replace_freeze", "replace_freeze_dc"])
    def test_terminal_reveal_fills_full_kspace_under_base_acceleration_gt1(
        self, reverse_mode: str
    ) -> None:
        """Regression (experiment_11 'DC blob', 2026-07-21): the FINAL reveal step
        must fill ALL of k-space even when the tail mask covers < full support.

        Pre-fix the terminal reveal used ``q_sample(x0, t=0)`` == the
        base-acceleration mask (support ``1/base_acceleration``). With
        ``base_acceleration=2.0`` that left ~50% of k-space permanently zero — a
        hard low-pass that capped even a perfect (oracle) denoiser at ~20 dB. The
        fix reveals every remaining line from the model's own prediction (never
        the measurement), so coverage is complete and no ground truth leaks.
        """
        torch.manual_seed(7)

        from spectramr.infrastructure.physics.data_consistency import (
            SoftDataConsistency,
        )

        class ModelBase2(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.kspace_process = TestReverseModeReplaceFreeze._NestedCenterProcess(
                    num_timesteps=10,
                    max_acceleration=8.0,
                    base_acceleration=2.0,
                    center_fraction=0.08,
                )
                # ``dc_method='soft'`` (the ``replace_freeze_dc`` leg below) now
                # delegates to the model's trained dc_layer, mirroring what
                # ``KSpaceColdDiffusionGenerator`` builds for that method.
                self.dc_layer = SoftDataConsistency(lambda_init=0.5)

            def forward(self, x, t, **_kw):
                return torch.full_like(x, 3.0)

        diff = sampler_over(
            model=ModelBase2(),
            num_timesteps=10,
            max_acceleration=8.0,
            center_fraction=0.08,
            dc_method="soft" if reverse_mode == "replace_freeze_dc" else "hard",
            dc_weight=0.5,
            reverse_mode=reverse_mode,
            reverse_clip_ratio=1.3,
            kspace_log_scaled=False,
        )
        # Anchor the bug condition: the least-degraded (t=0) mask keeps only ~half
        # of k-space, so a terminal reveal that stopped there leaves holes.
        _, base_mask = diff.process.q_sample(
            torch.randn(1, 2, 32, 32), torch.zeros(1, dtype=torch.long)
        )
        assert 0.4 < float(base_mask.float().mean()) < 0.6, "t=0 mask must cap ~50%"

        # A genuinely UNDERsampled measurement: exactly zero off the observed
        # band, so unrevealed k-space stays zero and ``frac_zero`` measures the
        # reveal's coverage (a dense measurement would mask the holes).
        measurement, mask = self._band(h=32, w=32, cols=(14, 18))
        measurement = measurement * mask
        out = diff.sample(measurement, mask)
        frac_zero = float((out.abs() < 1e-8).float().mean())
        assert frac_zero < 0.02, (
            f"{reverse_mode}: terminal reveal left {frac_zero:.3f} of k-space zero "
            "(base_acceleration=2.0 low-pass 'DC blob' not fixed)"
        )

    # ---- replace_freeze_dc: observed lines HONOR dc_method (denoise) ----------

    @staticmethod
    def _make_dc(
        model,
        reverse_mode: str,
        dc_method: str,
        dc_weight: float = 1.0,
        reverse_clip_ratio: float = 4.0,
    ):
        return sampler_over(
            model=model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method=dc_method,
            dc_weight=dc_weight,
            reverse_mode=reverse_mode,
            reverse_clip_ratio=reverse_clip_ratio,
            kspace_log_scaled=False,
        )

    @staticmethod
    def _band(b=1, c=2, h=32, w=32, cols=(12, 20)):
        measurement = torch.randn(b, c, h, w)
        mask = torch.zeros(b, 1, h, w)
        mask[:, :, :, cols[0] : cols[1]] = 1.0
        return measurement, mask

    @pytest.mark.parametrize(("observed_input", "restored"), [("measurement", True), ("state", False)])
    def test_the_denoiser_reads_the_measurement_on_observed_bins_when_declared(
        self, observed_input, restored
    ) -> None:
        """Under ``reverse_observed_input: measurement`` every call sees the measurement on the
        observed bins; the default hands it the state, which an unconstrained step has rewritten."""

        class Recording(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inputs: list[torch.Tensor] = []

            def forward(self, x, t, **_kw):
                self.inputs.append(x.detach().clone())
                return torch.full_like(x, 0.5)

        torch.manual_seed(5)
        measurement, mask = self._band()
        model = Recording()
        sampler_over(
            model=model,
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            dc_method="hard",
            reverse_mode="replace_freeze_dc",
            reverse_clip_ratio=4.0,
            kspace_log_scaled=False,
            reverse_dc="unconstrained",
            observed_input=observed_input,
        ).sample(measurement, mask)
        assert len(model.inputs) > 1
        m = mask.expand_as(measurement) > 0
        same = [torch.equal(x[m], measurement[m]) for x in model.inputs]
        assert all(same) is restored

    def test_replace_freeze_dc_is_a_valid_mode(self, huge_model) -> None:
        diff = self._make_dc(huge_model, "replace_freeze_dc", "hard")
        assert diff.reverse_mode == "replace_freeze_dc"

    def test_replace_freeze_dc_hard_matches_freeze(self, huge_model) -> None:
        """``dc_method='hard'`` under replace_freeze_dc pins observed == measurement."""
        torch.manual_seed(3)
        measurement, mask = self._band()
        out = self._make_dc(huge_model, "replace_freeze_dc", "hard").sample(
            measurement, mask
        )
        m = mask.expand_as(out)
        assert torch.allclose(out * m, measurement * m, atol=1e-5)

    @staticmethod
    def _const_model_with_soft_dc_layer(value: float = 3.0, lambda_init: float = 0.5):
        """A constant-output model carrying the trained ``SoftDataConsistency``
        layer the generator builds for ``dc_method in ('soft', 'noise_adjusted')``
        (``kspace_cold_diffusion_generator.py:2738-2739``). Reproduces that wiring
        so the sampler's delegation path has a real layer to reach.
        """
        from spectramr.infrastructure.physics.data_consistency import (
            SoftDataConsistency,
        )

        class ConstModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dc_layer = SoftDataConsistency(lambda_init=lambda_init)

            def forward(self, x, t, **_kw):
                return torch.full_like(x, value)

        return ConstModel()

    def test_replace_freeze_dc_soft_denoises_observed(self) -> None:
        """``soft`` blends the observed lines through the trained ``dc_layer``
        (the proximal blend ``(x0 + lam*y)/(1+lam)``), not a hand-rolled convex
        blend that discards the layer's ``lambda_param``.
        """
        torch.manual_seed(4)
        model = self._const_model_with_soft_dc_layer(value=3.0, lambda_init=0.5)
        measurement, mask = self._band()
        out = self._make_dc(model, "replace_freeze_dc", "soft", 0.5).sample(
            measurement, mask
        )
        m = mask.expand_as(out)
        # Observed lines are the proximal blend (3 + 0.5*y)/1.5, NOT the raw
        # measurement y and NOT the old convex blend 1.5 + 0.5*y.
        assert not torch.allclose(out * m, measurement * m, atol=1e-3)
        old_buggy_formula = (1.5 + 0.5 * measurement) * m
        assert not torch.allclose(out * m, old_buggy_formula, atol=1e-3)
        expected_obs = ((3.0 + 0.5 * measurement) / 1.5) * m
        assert torch.allclose(out * m, expected_obs, atol=1e-4)

    def test_replace_freeze_dc_soft_reads_trained_lambda(self) -> None:
        """Moving the trained ``lambda_param`` must change the sampled output.

        Before this fix ``dc_weight`` was read as a fixed convex-blend fraction
        and ``lambda_param`` was never consulted at sampling, so a live
        (optimizer-moved) lambda had zero effect on the reconstruction.
        """
        torch.manual_seed(9)
        measurement, mask = self._band()

        low = self._const_model_with_soft_dc_layer(value=3.0, lambda_init=0.5)
        out_low = self._make_dc(low, "replace_freeze_dc", "soft", 0.5).sample(
            measurement, mask
        )

        high = self._const_model_with_soft_dc_layer(value=3.0, lambda_init=0.5)
        with torch.no_grad():
            high.dc_layer.lambda_param.fill_(7.0)
        out_high = self._make_dc(high, "replace_freeze_dc", "soft", 0.5).sample(
            measurement, mask
        )

        m = mask.expand_as(out_low)
        assert not torch.allclose(out_low * m, out_high * m, atol=1e-4)

    def test_replace_freeze_dc_noise_adjusted_matches_soft(self) -> None:
        """``noise_adjusted`` is documented as an alias onto the SAME
        ``SoftDataConsistency`` branch (``dc_settings.py``), so it must produce
        the identical output given the identical trained layer.
        """
        torch.manual_seed(10)
        measurement, mask = self._band()

        soft_model = self._const_model_with_soft_dc_layer(value=3.0, lambda_init=0.5)
        soft_out = self._make_dc(soft_model, "replace_freeze_dc", "soft", 0.5).sample(
            measurement, mask
        )

        na_model = self._const_model_with_soft_dc_layer(value=3.0, lambda_init=0.5)
        na_out = self._make_dc(
            na_model, "replace_freeze_dc", "noise_adjusted", 0.5
        ).sample(measurement, mask)

        assert torch.allclose(soft_out, na_out, atol=1e-6)

    def test_replace_freeze_dc_soft_without_dc_layer_raises(self, huge_model) -> None:
        """``soft`` now delegates like every other non-hard method, so a model
        with no trained ``dc_layer`` must fail loudly rather than silently fall
        back to a hand-rolled blend (pitfall #9)."""
        diff = self._make_dc(huge_model, "replace_freeze_dc", "soft", 0.5)
        measurement, mask = self._band()
        with pytest.raises(ValueError, match="dc_layer"):
            diff.sample(measurement, mask)

    def test_replace_freeze_dc_bounds_output_with_huge_model(self) -> None:
        """The magnitude clamp still bounds output when the observed DC is soft."""
        torch.manual_seed(5)
        measurement, mask = self._band()
        ratio = 4.0
        obs = (mask > 0).float()
        ceil = ratio * float((measurement.abs() * obs).amax())
        model = self._const_model_with_soft_dc_layer(value=100.0, lambda_init=0.5)
        out = self._make_dc(model, "replace_freeze_dc", "soft", 0.5, ratio).sample(
            measurement, mask
        )
        assert float(out.abs().max()) <= ceil + 1e-4

    def test_replace_freeze_dc_learned_without_dc_layer_raises(
        self, huge_model
    ) -> None:
        """A learned dc_method needs the model's dc_layer to delegate to."""
        diff = self._make_dc(huge_model, "replace_freeze_dc", "noise_adaptive")
        measurement, mask = self._band()
        with pytest.raises(ValueError, match="dc_layer"):
            diff.sample(measurement, mask)

    def test_replace_freeze_dc_noise_adaptive_denoises(self) -> None:
        """``noise_adaptive`` routes to the model's dc_layer and denoises observed."""
        from spectramr.infrastructure.physics.data_consistency import (
            NoiseAdaptiveDataConsistency,
        )

        torch.manual_seed(6)

        class ModelWithDC(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dc_layer = NoiseAdaptiveDataConsistency(beta=1.0)

            def forward(self, x, t, **_kw):
                return torch.full_like(x, 3.0)

        measurement, mask = self._band()
        out = self._make_dc(
            ModelWithDC(), "replace_freeze_dc", "noise_adaptive"
        ).sample(measurement, mask)
        m = mask.expand_as(out)
        assert torch.isfinite(out).all()
        # Wiener trust blends observed lines away from the raw measurement.
        assert not torch.allclose(out * m, measurement * m, atol=1e-2)

    @staticmethod
    def _wiener_gains_per_step(monkeypatch=None, reverse_mode: str = "replace_freeze_dc") -> list[float]:
        """The Wiener gain each DC call of one trajectory applied."""
        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

        measurement, mask = TestReverseModeReplaceFreeze._band(cols=(10, 22))
        measurement = measurement + 4.0  # a centre with signal, so the gain fit is defined
        scales = iter([1 / 1.2, 1 / 1.5, 1 / 1.8, 1 / 1.3, 1 / 1.7] * 4)

        class ModelWithWiener(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dc_layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)

            def forward(self, x, t, **_kw):
                return measurement * next(scales)  # each step under-scales differently

        model = ModelWithWiener()
        if monkeypatch is not None:  # the per-step refit this replaced
            monkeypatch.setattr(model.dc_layer, "begin_trajectory", lambda: None)
        gains: list[float] = []
        model.dc_layer.register_forward_hook(lambda m, *_: gains.append(float(m._last_gain)))
        TestReverseModeReplaceFreeze._make_dc(model, reverse_mode, "wiener_gain").sample(
            measurement, mask
        )
        return gains

    def test_replace_freeze_dc_applies_one_wiener_gain_per_trajectory(self, monkeypatch) -> None:
        """PLANTED: re-fitting per step gave each step's reveals the gain of that step."""
        per_step = self._wiener_gains_per_step(monkeypatch)
        once = self._wiener_gains_per_step()
        assert len(once) > 1
        assert max(per_step) - min(per_step) > 0.2
        assert max(once) - min(once) < 1e-6

    def test_the_additive_loop_applies_one_wiener_gain_per_trajectory(self, monkeypatch) -> None:
        """The additive loop's DC goes through p_sample with a per-step mask; one gain still holds."""
        per_step = self._wiener_gains_per_step(monkeypatch, reverse_mode="additive")
        once = self._wiener_gains_per_step(reverse_mode="additive")
        assert len(once) > 1
        assert max(per_step) - min(per_step) > 0.2
        assert max(once) - min(once) < 1e-6


class TestSoftDCReachesTheGeneratorsOwnDCLayer:
    """Non-negotiable 16: the findings-3/6 fix is real only if the PRODUCTION
    call chain reaches the generator's own trained ``dc_layer`` -- not just the
    hand-built stand-ins ``TestReverseModeReplaceFreeze`` constructs directly.

    ``KSpaceColdDiffusionGenerator.sample()`` passes ``model=self`` to the
    sampler it builds (kspace_cold_diffusion_generator.py:4161), so
    ``self.model.dc_layer`` inside ``_apply_observed_dc`` IS the generator's
    own ``SoftDataConsistency`` — verified end to end here.
    """

    @staticmethod
    def _generator(**over):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_res_blocks=1,
            backbone={"type": "complex_unet"},
            attention_type="none",
            timesteps=8,
            sampling_steps=4,
            dc_method="soft",
            dc_weight=0.5,
            reverse_sampling_mode="replace_freeze_dc",
            kspace_log_scaled=False,
            force_pure_kspace=True,
            condition_with_smaps=False,
            acceleration_type="equispaced",
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
            **over,
        )

    @staticmethod
    def _measurement():
        measurement = torch.randn(1, 2, 32, 32)
        mask = torch.zeros(1, 1, 32, 32)
        mask[:, :, :, 10:20] = 1.0
        return measurement, mask

    def test_soft_dc_sample_does_not_raise(self):
        """Confirms the delegation lands on the generator's own constructed
        dc_layer (not None): a wrong wiring here raises inside sample()."""
        gen = self._generator()
        measurement, mask = self._measurement()
        out = gen.sample(measurement, mask=mask, inference_timesteps=4)
        assert torch.isfinite(out).all()

    def test_soft_dc_trained_lambda_changes_the_generators_own_sample_output(self):
        """Moving the SAME dc_layer the generator trains with must change what
        ``sample()`` returns."""
        torch.manual_seed(11)
        gen = self._generator()
        measurement, mask = self._measurement()

        out_low = gen.sample(measurement, mask=mask, inference_timesteps=4)
        with torch.no_grad():
            gen.dc_layer.lambda_param.fill_(7.0)
        out_high = gen.sample(measurement, mask=mask, inference_timesteps=4)

        assert not torch.allclose(out_low, out_high, atol=1e-4)


class TestReverseInputLabelPairing:
    """#2067 step 2 (finding 4): does an EXECUTED call's actual input support
    match the degradation its own ``t`` label declares?

    ``replace_freeze_dc`` is self-consistent by construction: the reveal at
    step ``i`` targets ``schedule[i+1]``, so step ``i``'s input -- written by
    step ``i-1``'s reveal, which targeted ``schedule[i]`` -- matches step
    ``i``'s own label. ``CURRENT_STEP_KEYED_REVERSE_MODES``
    (``replace_freeze_dc_t0``) keys the reveal off ``schedule[i]`` instead
    (kspace_process.py:2104), which lags EVERY executed call's input one
    schedule index behind its label -- worst at the terminal call, labelled
    ``0``, whose input is measurably not fully sampled.

    BLOCKED, not fixed here: the two candidate repairs both break a
    ``test_reverse_stats.py`` assertion outside this file's scope --
    (a) keying off ``schedule[i+1]`` unconditionally makes ``_t0`` byte-
    identical to the default mode, so the terminal call is skipped again
    (breaks ``test_t0_keying_calls_the_model_at_the_terminal_rung``); (b)
    keeping the default reveal and forcing the terminal call to run anyway
    adds one extra model call (breaks ``test_t0_keying_costs_no_extra_model_
    calls``) and, under ``dc_method='hard'``, that forced call is a
    structural no-op (empty reveal, ``own == obs``). Planted as a strict
    xfail so a real fix is provable and a regression that widens the lag is
    caught immediately.
    """

    @staticmethod
    def _ladder(**over):
        return KSpaceUndersamplingProcess(
            num_timesteps=29,
            max_acceleration=32.0,
            base_acceleration=1.0,
            mask_type="variable_density",
            seed=42,
            train_identity_rung=True,
            device="cpu",
            **over,
        )

    class _InputSupportRecorder(torch.nn.Module):
        """Records the OBSERVED support of ``x`` (this call's actual input),
        keyed by the ``t`` label the call was made with."""

        def __init__(self, process):
            super().__init__()
            self.kspace_process = process
            self.calls: list[tuple[int, torch.Tensor]] = []

        def forward(self, x, t, **_kw):
            from spectramr.models.diffusion.kspace_process import paired_magnitude

            support = (paired_magnitude(x) > 1e-8).float()
            self.calls.append((int(t[0]), support.clone()))
            return torch.ones_like(x)

    @pytest.mark.parametrize(
        "mode",
        [
            "replace_freeze_dc",
            "replace_freeze_dc_t0",
        ],
    )
    def test_executed_calls_input_support_matches_their_own_label(self, mode):
        process = self._ladder()
        model = self._InputSupportRecorder(process)
        sampler = sampler_over(
            model=model,
            num_timesteps=29,
            max_acceleration=32.0,
            dc_method="hard",
            reverse_mode=mode,
            sampling_steps=8,
            kspace_log_scaled=False,
        )
        x = torch.randn(1, 2, 64, 64)
        _, mask = process.q_sample(x, torch.full((1,), 6, dtype=torch.long))
        sampler.sample(x * mask, mask, start_timestep=6)

        assert model.calls, "no call was made"
        for label, support in model.calls:
            _, label_mask = process.q_sample(
                x, torch.full((1,), label, dtype=torch.long)
            )
            assert torch.equal(support, label_mask), (
                f"label={label}: input support does not equal mask(label)"
            )


class TestReverseCallsCarryTheCurrentSupport:
    """Training feeds the network the rung mask ``M_t`` beside ``x_t``; every reverse
    call must therefore pass the support its state actually has, not the head's
    observation mask (which the generator used to reuse from its stash)."""

    class _KwargRecorder(torch.nn.Module):
        def __init__(self, process):
            super().__init__()
            self.kspace_process = process
            self.calls: list[tuple[torch.Tensor, dict]] = []

        def forward(self, x, t, **kw):
            self.calls.append((x.clone(), kw))
            return torch.ones_like(x)

    @staticmethod
    def _run(mode: str):
        process = TestReverseInputLabelPairing._ladder()
        model = TestReverseCallsCarryTheCurrentSupport._KwargRecorder(process)
        knob = {"reveal_refine_dc": {"refine_alpha": 0.5}, "support_ordered_dc": {"support_radius": 2}}
        sampler = sampler_over(
            model=model,
            num_timesteps=29,
            max_acceleration=32.0,
            dc_method="hard",
            reverse_mode=mode,
            sampling_steps=8,
            kspace_log_scaled=False,
            **knob.get(mode, {}),
        )
        torch.manual_seed(0)
        x = torch.randn(1, 2, 64, 64)
        _, mask = process.q_sample(x, torch.full((1,), 6, dtype=torch.long))
        sampler.sample(x * mask, mask, start_timestep=6)
        return model.calls, mask

    @pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES))
    def test_every_call_passes_a_support_covering_its_input(self, mode):
        calls, obs = self._run(mode)
        assert calls, "no model call was made"
        for x, kw in calls:
            support = kw["mask"]
            assert support.shape == (1, 1, 64, 64)
            known = (paired_magnitude(x) > 1e-8).float()
            assert torch.all(support >= known), "a nonzero input bin lies outside the passed support"
            assert torch.all(support >= obs), "the observed support was dropped"
            assert "acquired" in kw and kw["acquired"] is None, "no measured_lines were declared"

    @pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES - {"single_call_dc"}))
    def test_the_support_grows_past_the_observation_mask(self, mode):
        """PLANTED: passing the stored observation mask on every call fails this."""
        calls, obs = self._run(mode)
        assert len(calls) > 1
        assert float(calls[-1][1]["mask"].sum()) > float(obs.sum())

    def test_the_acquired_plane_comes_from_the_measured_lines(self):
        from spectramr.models.diffusion.acquired_line_budget import lines_to_plane
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        process = phantom.process()
        assert process.line_dim is not None, "the phantom ladder is line-structured"
        model = self._KwargRecorder(process)
        sampler = sampler_over(
            model=model, num_timesteps=phantom.T, max_acceleration=8.0, kspace_log_scaled=False
        )
        lines = torch.zeros(1, 64, dtype=torch.bool)
        lines[:, 8:56] = True
        sampler.measured_lines = lines
        support = torch.zeros(1, 2, 64, 64)
        support[:, :, 30:34, :] = 1.0
        sampler.denoise(torch.randn(1, 2, 64, 64), torch.tensor([3]), support)
        kw = model.calls[0][1]
        expected = lines_to_plane(lines, (64, 64), process.line_dim)
        torch.testing.assert_close(kw["acquired"], expected)
        assert kw["mask"].shape == (1, 1, 64, 64), "a per-channel support is reduced to a plane"
        assert torch.equal(kw["mask"], support[:, :1])


class TestInternalDCBackbonesGetTheMeasurement:
    """An internal-DC backbone trains with ``kspace_measured`` = its input on its support;
    every reverse call must pass the same, and no other backbone gets the kwarg (audit F2)."""

    class _Recorder(TestReverseCallsCarryTheCurrentSupport._KwargRecorder):
        def __init__(self, process, consumes: bool):
            super().__init__(process)
            self.consumes_measurement = consumes

    @staticmethod
    def _run(mode: str, consumes: bool):
        process = TestReverseInputLabelPairing._ladder()
        model = TestInternalDCBackbonesGetTheMeasurement._Recorder(process, consumes)
        knob = {"reveal_refine_dc": {"refine_alpha": 0.5}, "support_ordered_dc": {"support_radius": 2}}
        sampler = sampler_over(
            model=model,
            num_timesteps=29,
            max_acceleration=32.0,
            dc_method="hard",
            reverse_mode=mode,
            sampling_steps=8,
            kspace_log_scaled=False,
            **knob.get(mode, {}),
        )
        torch.manual_seed(0)
        x = torch.randn(1, 2, 64, 64)
        _, mask = process.q_sample(x, torch.full((1,), 6, dtype=torch.long))
        sampler.sample(x * mask, mask, start_timestep=6)
        return model.calls

    @pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES))
    def test_every_call_carries_the_input_on_its_support(self, mode):
        calls = self._run(mode, consumes=True)
        assert calls
        for x, kw in calls:
            assert "kspace_measured" in kw, "PLANTED: the pre-fix call shape omits it"
            torch.testing.assert_close(kw["kspace_measured"], x * kw["mask"])

    @pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES))
    def test_other_backbones_are_called_exactly_as_before(self, mode):
        for _, kw in self._run(mode, consumes=False):
            assert set(kw) == {"mask", "acquired", "generator_dc"}
            assert kw["generator_dc"] is False

    @pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES))
    def test_the_generator_dc_stays_off_in_every_reverse_call(self, mode):
        """PLANTED: #3556 handed the state as ``kspace_measured`` with nothing turning off the
        generator's own DC, so it ran on committed model bins and the sampler applied DC again."""
        for _, kw in self._run(mode, consumes=True):
            assert kw.get("generator_dc") is False


def _exp11_process(min_center_fraction):
    """The exp_11 cohort's acceleration block, parameterised on the ACS floor."""
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    return KSpaceUndersamplingProcess(
        num_timesteps=28,
        max_acceleration=32.0,
        base_acceleration=2.0,
        center_fraction=0.08,
        min_center_fraction=min_center_fraction,
        mask_type="equispaced",
        seed=42,
        schedule_type="step",
        schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
    )


class TestMaskFollowsTheServedPatch:
    """The mask is drawn at the batch's matrix, so a fastMRI 320 patch gets a 320 mask."""

    @pytest.mark.parametrize("order", [(256, 320), (320, 256)])
    def test_one_process_serves_two_matrices_without_reusing_a_table(self, order):
        process = _exp11_process(0.02)
        t = torch.tensor([12, 24])
        for n in order:
            _x_t, masks = process.q_sample(torch.randn(2, 8, n, n), t)
            assert masks.shape == (2, 1, n, n)

    def test_the_ladder_is_realised_at_320_as_declared(self):
        """Phase-encode lines scale with the matrix; R is a fraction, not a line count."""
        at = {
            n: {t: (eff, kept) for t, _nom, eff, kept in _exp11_process(0.02).describe_ladder((n, n))}
            for n in (256, 320)
        }
        for t in (0, 12, 24):
            assert at[320][t][1] > at[256][t][1]
            assert at[320][t][0] == pytest.approx(at[256][t][0], rel=0.1)


class TestMinCenterFractionIsForwarded:
    """``min_center_fraction`` was stored on the process and never forwarded."""

    def test_forwarded_to_the_accelerator(self):
        process = _exp11_process(0.02)
        inner = process.mask_generator._get_accelerator("equispaced").accelerator
        assert inner.min_center_fraction == 0.02

    def test_static_acs_caps_the_ladder_at_12x(self):
        """No declared floor, so the ACS stays at center_fraction: the bug the cohort shipped with.

        An always-sampled 8% ACS IS the whole budget at R=12.5, so the declared
        32x rung realises ~12x and R=16/32 become the same mask.
        """
        ladder = {
            t: eff
            for t, _nom, eff, _kept in _exp11_process(None).describe_ladder((256, 256))
        }
        assert ladder[24] == pytest.approx(12.19, abs=0.1)
        assert ladder[20] == pytest.approx(ladder[24], abs=1e-6)

    def test_shrinking_acs_makes_every_rung_reachable(self):
        ladder = {
            t: eff
            for t, _nom, eff, _kept in _exp11_process(0.02).describe_ladder((256, 256))
        }
        assert ladder[20] == pytest.approx(16.0, rel=0.05)
        assert ladder[27] == pytest.approx(32.0, rel=0.05)


class TestDeclaredLadderDefects:
    def test_static_acs_is_reported(self):
        defects = _exp11_process(None).declared_ladder_defects((256, 256))
        assert defects
        assert any("R=32" in d for d in defects)
        assert any("same" in d for d in defects)

    def test_shrinking_acs_is_clean(self):
        assert _exp11_process(0.02).declared_ladder_defects((256, 256)) == []

    def test_assert_raises_only_when_defective(self):
        _exp11_process(0.02).assert_ladder_realisable((256, 256))  # no raise
        with pytest.raises(ValueError, match="not realisable"):
            _exp11_process(None).assert_ladder_realisable((256, 256))

    def test_continuous_schedule_is_out_of_scope(self):
        """A continuous schedule MUST have duplicate masks by pigeonhole.

        T timesteps cannot map to more than (num_bins) distinct masks, so
        duplicates there are not a defect and must not be reported.
        """
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        process = KSpaceUndersamplingProcess(
            num_timesteps=100,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            mask_type="equispaced",
            seed=42,
            schedule_type="linear",
        )
        assert process.declared_ladder_defects((256, 256)) == []

    def test_acceleration_is_measured_as_sampled_fraction(self):
        """Not as a line count: a line count reads ~R=1 on a 2-D mask."""
        ladder = _exp11_process(0.02).describe_ladder((256, 256))
        _t, _nom, eff, kept = ladder[0]
        assert kept == 256 * 256 / eff


# ---------------------------------------------------------------------------
# Reverse-loop inert steps and the timestep floor (issue #535)
# ---------------------------------------------------------------------------


class _CountingStub(torch.nn.Module):
    """Deterministic, input- and t-dependent stand-in that records its calls."""

    def __init__(self, process):
        super().__init__()
        self.kspace_process = process
        self.calls: list[int] = []

    def forward(self, x, t, **_kw):
        self.calls.append(int(t[0]))
        return x * (1.0 + 0.01 * int(t[0])) + 0.001 * int(t[0])


def _sampler(min_center_fraction, reverse_mode="replace_freeze_dc"):
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
    )

    process = KSpaceUndersamplingProcess(
        num_timesteps=28,
        max_acceleration=32.0,
        base_acceleration=2.0,
        center_fraction=0.08,
        min_center_fraction=min_center_fraction,
        mask_type="equispaced",
        seed=42,
        schedule_type="step",
        schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
    )
    process.eval()
    model = _CountingStub(process)
    model.eval()
    sampler = sampler_over(
        model,
        num_timesteps=28,
        dc_method="hard",
        dc_weight=0.5,
        sampling_steps=20,
        reverse_mode=reverse_mode,
        reverse_clip_ratio=1.3,
        kspace_log_scaled=False,
    )
    return sampler, model, process


def _r2_measurement(process):
    torch.manual_seed(0)
    full = torch.randn(1, 8, 64, 64)
    _, mask = process.q_sample(full, torch.tensor([2]))
    mask = process.mask_generator.expand_mask_to_channels(mask, 8)
    return full * mask, mask


class TestInertStepSkipping:
    @pytest.mark.parametrize("mode", ["replace_freeze_dc", "replace_freeze"])
    def test_skipping_does_not_change_the_output(self, mode, monkeypatch):
        """The load-bearing property: a skipped step must be a PURE no-op."""
        import dataclasses

        from spectramr.models.diffusion import reveal_plan
        from spectramr.models.diffusion.kspace_process import (
            reverse_replace_freeze,
            reverse_replace_freeze_dc,
        )

        sampler, model, process = _sampler(0.02, mode)
        measurement, mask = _r2_measurement(process)
        with_skip = sampler.sample(measurement, mask)
        calls_with_skip = len(model.calls)

        planned = reveal_plan.plan_reveals
        patched = []

        def never_inert(*args, **kwargs):
            patched.append(1)
            plan = planned(*args, **kwargs)
            return dataclasses.replace(plan, active=(True,) * len(plan.active))

        for loop in (reverse_replace_freeze, reverse_replace_freeze_dc):
            monkeypatch.setattr(loop, "plan_reveals", never_inert)
        full_sampler, full_model, _ = _sampler(0.02, mode)
        without_skip = full_sampler.sample(measurement, mask)
        assert patched, "the patched plan_reveals was never reached"

        assert torch.equal(with_skip, without_skip)
        assert calls_with_skip < len(full_model.calls)

    def test_static_acs_made_almost_every_step_inert(self):
        """Reproduces the pre-#534 pathology: 2 of 21 steps do anything at R=2.

        The reconstruction was a single-shot fill wearing a 20-step trajectory's
        clothes.
        """
        sampler, model, process = _sampler(None)
        measurement, mask = _r2_measurement(process)
        sampler.sample(measurement, mask)
        assert len(model.calls) == 2
        assert sampler.last_skipped_steps == 19

    def test_shrinking_acs_makes_most_steps_meaningful(self):
        sampler, model, process = _sampler(0.02)
        measurement, mask = _r2_measurement(process)
        sampler.sample(measurement, mask)
        assert len(model.calls) > 2
        assert sampler.last_effective_steps == len(model.calls)

    def test_effective_and_skipped_sum_to_the_schedule(self):
        sampler, _model, process = _sampler(0.02)
        measurement, mask = _r2_measurement(process)
        sampler.sample(measurement, mask)
        assert sampler.last_effective_steps + sampler.last_skipped_steps == 21


class TestTimestepFloor:
    def test_floor_is_zero_when_t0_still_undersamples(self):
        process = _sampler(0.02)[2]
        # step schedule with an explicit range: R(0) = range[0] = 2.0 > 1
        assert process.min_meaningful_timestep() == 0

    def test_floor_is_one_when_t0_is_the_identity(self):
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        process = KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            mask_type="equispaced",
            seed=42,
            schedule_type="linear",
        )
        assert process.min_meaningful_timestep() == 1

    def test_identity_rung_knob_lowers_the_floor_to_zero(self):
        """The opt-in overrides the ``R(0) == 1 -> 1`` exclusion.

        Same construction as ``test_floor_is_one_when_t0_is_the_identity``
        above, differing ONLY in the knob -- so a green result here that came
        from something other than the knob would redden that test too.
        """
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        process = KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            mask_type="equispaced",
            seed=42,
            schedule_type="linear",
            train_identity_rung=True,
        )
        assert process.min_meaningful_timestep() == 0

    def test_identity_rung_knob_defaults_off(self):
        """Absent the knob the floor is unchanged, on both branches.

        The three pins above are the real regression guard; this states the
        default explicitly so a future default flip cannot be read as an
        unrelated failure.
        """
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        process = KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            mask_type="equispaced",
            seed=42,
            schedule_type="linear",
        )
        assert process.train_identity_rung is False
        assert process.min_meaningful_timestep() == 1

    def test_identity_rung_is_a_noop_where_the_floor_is_already_zero(self):
        """``R(0) > 1`` already trains t=0; the knob must not change it."""
        process = _sampler(0.02)[2]
        assert process.min_meaningful_timestep() == 0
        process.train_identity_rung = True
        assert process.min_meaningful_timestep() == 0

    def test_reverse_range_guard_admits_t0_only_under_the_knob(self):
        """The floor is the SSOT for training AND the reverse range (#535).

        ``sample`` REJECTS a ``start_timestep`` below the floor rather than
        clamping it, so the guard is a direct, observable read of the resolved
        floor on the reverse path -- and it is the assertion that would go red
        if someone lowered the training floor without the reverse half moving
        with it. Asserted by running the sampler, not by re-deriving the bound.

        The evaluated-timestep list is deliberately NOT the assertion here: the
        loop skips inert steps, which on a static-ACS ladder collapses the very
        low rungs under test and would make this pass for the wrong reason.
        """
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
        )

        kwargs = {
            "num_timesteps": 28,
            "max_acceleration": 32.0,
            "base_acceleration": 1.0,
            "center_fraction": 0.08,
            "min_center_fraction": 0.02,
            "mask_type": "equispaced",
            "seed": 42,
            "schedule_type": "linear",
        }

        def sample_from_t0(identity_rung: bool):
            process = KSpaceUndersamplingProcess(**kwargs, train_identity_rung=identity_rung)
            process.eval()
            model = _CountingStub(process)
            model.eval()
            sampler = sampler_over(
                model,
                num_timesteps=28,
                dc_method="hard",
                sampling_steps=20,
                reverse_mode="replace_freeze_dc",
                reverse_clip_ratio=1.3,
                kspace_log_scaled=False,
            )
            measurement, mask = _r2_measurement(process)
            sampler.sample(measurement, mask, start_timestep=0)

        with pytest.raises(ValueError, match="outside the meaningful reverse range"):
            sample_from_t0(False)
        sample_from_t0(True)  # must not raise

    def test_reverse_schedule_never_goes_below_the_floor(self):
        """Every timestep the loop evaluates must be one training can draw."""
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
        )

        process = KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            mask_type="equispaced",
            seed=42,
            schedule_type="linear",
        )
        process.eval()
        model = _CountingStub(process)
        model.eval()
        sampler = sampler_over(
            model,
            num_timesteps=28,
            dc_method="hard",
            sampling_steps=20,
            reverse_mode="replace_freeze_dc",
            reverse_clip_ratio=1.3,
            kspace_log_scaled=False,
        )
        measurement, mask = _r2_measurement(process)
        sampler.sample(measurement, mask)
        floor = process.min_meaningful_timestep()
        assert model.calls, "sampler made no model calls"
        assert min(model.calls) >= floor


# ---------------------------------------------------------------------------
# Band-local magnitude ceiling (issue #536)
# ---------------------------------------------------------------------------


def _decaying_kspace(h=64, w=64, channels=8):
    """Synthetic k-space with a realistic steep radial magnitude decay."""
    yy = torch.arange(h) - h // 2
    xx = torch.arange(w) - w // 2
    radius = torch.sqrt((yy[:, None] ** 2 + xx[None, :] ** 2).float())
    radius = radius / radius.max()
    torch.manual_seed(0)
    return torch.randn(1, channels, h, w) * torch.exp(-6 * radius)


def _r2_mask(h=64, w=64):
    mask = torch.zeros(1, 1, h, w)
    mask[:, :, ::2, :] = 1
    mask[:, :, h // 2 - 4 : h // 2 + 4, :] = 1  # ACS
    return mask


class TestBandLocalMagnitudeCeiling:
    def test_periphery_is_far_tighter_than_the_global_bound(self):
        """The point of the change: a global ratio bounds nothing in the periphery."""
        from spectramr.models.diffusion.kspace_process import (
            band_local_magnitude_ceiling,
            paired_magnitude,
        )

        measured = _decaying_kspace() * _r2_mask()
        # The global reference must use the SAME modulus the ceiling now uses.
        # ``measured.abs().amax()`` is the elementwise max over interleaved
        # Re/Im channels, which under-reads the true complex modulus by up to
        # sqrt(2) -- correcting exactly that is the point of issue #1281, so
        # pinning against it would re-assert the defect.
        global_ceiling = 1.3 * paired_magnitude(measured).amax()
        band = band_local_magnitude_ceiling(measured, 1.3, log_scaled=False)
        assert band[0, 0, 32, 32] == pytest.approx(float(global_ceiling), rel=1e-5)
        assert band[0, 0, 1, 1] < global_ceiling / 20

    def test_ceiling_is_monotone_non_increasing_with_radius(self):
        from spectramr.models.diffusion.kspace_process import (
            band_local_magnitude_ceiling,
        )

        band = band_local_magnitude_ceiling(_decaying_kspace() * _r2_mask(), 1.3, log_scaled=False)
        profile = [float(band[0, 0, 32, 32 + d]) for d in range(0, 32, 2)]
        assert all(b <= a + 1e-9 for a, b in pairwise(profile))

    def test_never_zero_so_prediction_is_never_forbidden(self):
        """A zero ceiling would hard low-pass the output instead of bounding it."""
        from spectramr.models.diffusion.kspace_process import (
            band_local_magnitude_ceiling,
        )

        # ACS-only measurement: every outer band is unsampled.
        measured = _decaying_kspace()
        acs = torch.zeros_like(measured)
        acs[:, :, 30:34, :] = measured[:, :, 30:34, :]
        band = band_local_magnitude_ceiling(acs, 1.3, log_scaled=False)
        assert bool((band > 0).all())

    def test_rejects_a_too_small_tensor(self):
        from spectramr.models.diffusion.kspace_process import (
            band_local_magnitude_ceiling,
        )

        with pytest.raises(ValueError, match="at least"):
            band_local_magnitude_ceiling(torch.zeros(4, 4), 1.3, log_scaled=False)

    def test_no_host_sync_per_call(self):
        """The old per-band loop's ``bool(sel.any())`` forced 16 device->host
        syncs per call on a partition that is a compile-time constant
        (non-negotiable 9). The ``scatter_reduce`` rewrite must introduce none.
        """
        from spectramr.models.diffusion.kspace_process import (
            band_local_magnitude_ceiling,
        )

        measured = _decaying_kspace() * _r2_mask()
        calls = {"bool": 0}
        orig_bool = torch.Tensor.__bool__

        def counting_bool(self):
            calls["bool"] += 1
            return orig_bool(self)

        torch.Tensor.__bool__ = counting_bool
        try:
            band_local_magnitude_ceiling(measured, 1.3, log_scaled=False)
        finally:
            torch.Tensor.__bool__ = orig_bool
        assert calls["bool"] == 0, f"{calls['bool']} host sync(s) via bool(); expected 0"

    def test_radial_band_partition_is_cached_across_calls(self):
        """The partition is a function of ``(h, w, num_bands, device)`` alone,
        so repeated calls at the SAME shape must reuse it rather than rebuild
        it. Verified through the cache's own hit/miss accounting (not
        ``len(cache)``/the number of stored keys): a cache that is written but
        never READ keeps exactly one entry while still rebuilding on every
        call, and that shape passed a previous version of this check.
        """
        from spectramr.models.diffusion.kspace_process import band_local_magnitude_ceiling
        from spectramr.models.diffusion.kspace_process.magnitude_ceiling import (
            _radial_band_partition,
        )

        _radial_band_partition.cache_clear()
        measured = _decaying_kspace() * _r2_mask()
        for _ in range(3):
            band_local_magnitude_ceiling(measured, 1.3, log_scaled=False)
        info = _radial_band_partition.cache_info()
        assert info.misses == 1, f"expected exactly one build, got {info.misses} misses"
        assert info.hits == 2, f"expected the other two calls to hit cache, got {info.hits}"


class TestClipReferenceWiring:
    def test_default_is_the_owners_band_local(self):
        from spectramr.models.diffusion.kspace_process import DEFAULT_CLIP_REFERENCE

        sampler, _model, _process = _sampler(0.02)
        assert DEFAULT_CLIP_REFERENCE == "band_local"
        assert sampler.clip_reference == DEFAULT_CLIP_REFERENCE

    def test_unknown_reference_raises_at_build(self):
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
        )

        process = KSpaceUndersamplingProcess(num_timesteps=8, mask_type="equispaced")
        with pytest.raises(ValueError, match="clip_reference"):
            sampler_over(
                _CountingStub(process),
                num_timesteps=8,
                dc_method="hard",
                clip_reference="nonsense",
                kspace_log_scaled=False,
            )

    def test_band_local_bounds_the_output_more_tightly(self):
        """An over-energetic model must be clamped harder under band_local."""
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
        )

        class Loud(torch.nn.Module):
            def __init__(self, process):
                super().__init__()
                self.kspace_process = process

            def forward(self, x, t, **_kw):
                # DC-peak-magnitude junk everywhere, the divergence signature
                return torch.full_like(x, float(x.abs().max()))

        outs = {}
        for reference in ("global_max", "band_local"):
            process = KSpaceUndersamplingProcess(
                num_timesteps=28,
                max_acceleration=32.0,
                base_acceleration=2.0,
                center_fraction=0.08,
                min_center_fraction=0.02,
                mask_type="equispaced",
                seed=42,
                schedule_type="step",
                schedule_kwargs={
                    "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]
                },
            )
            process.eval()
            model = Loud(process)
            model.eval()
            sampler = sampler_over(
                model,
                num_timesteps=28,
                dc_method="hard",
                sampling_steps=20,
                reverse_mode="replace_freeze_dc",
                reverse_clip_ratio=1.3,
                clip_reference=reference,
                kspace_log_scaled=False,
            )
            measured = _decaying_kspace() * _r2_mask()
            outs[reference] = sampler.sample(measured, _r2_mask().expand(1, 8, 64, 64))

        # Total energy written into the unobserved support must be far lower.
        unobserved = 1.0 - _r2_mask()
        energy = {
            k: float(((v * unobserved) ** 2).sum()) for k, v in outs.items()
        }
        assert energy["band_local"] < energy["global_max"] / 10, energy


# ---------------------------------------------------------------------------
# resolve_undersampling_kwargs (issue #550)
# ---------------------------------------------------------------------------


class TestResolveUndersamplingKwargs:
    """The generator and the CI ladder gate must resolve the SAME kwargs.

    They used to derive them independently, with different defaults, and the
    gate read raw YAML while the runtime read a schema that silently dropped
    keys. So the gate could certify a ladder the runtime never built: it
    reported ``defects: none`` for the whole exp_11 cohort while every arm ran
    a collapsed one.
    """

    def _accel_block(self, **overrides):
        block = {
            "acceleration_type": "equispaced",
            "schedule_type": "step",
            "base_acceleration": 2.0,
            "max_acceleration": 32.0,
            "center_fraction": 0.08,
            "min_center_fraction": 0.02,
            "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0],
        }
        block.update(overrides)
        return block

    def test_str_enum_is_unwrapped_to_its_value(self):
        """``AccelerationSchedule`` is a ``(str, Enum)``.

        ``str(AccelerationSchedule.STEP)`` is ``'AccelerationSchedule.STEP'``,
        not ``'step'``. The gate compared with ``str(...)``, so routing it
        through the schema without unwrapping would have made every arm look
        like a non-step schedule and skip the check entirely.
        """
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block())
        assert resolve_undersampling_kwargs(cfg)["schedule_type"] == "step"

    def test_pydantic_object_dict_and_dump_agree(self):
        """Three call sites pass three different shapes of the same config.

        ``model_builder`` passes the live schema object, ``ModelFactory`` passes
        its ``model_dump()``, tests and scripts pass raw dicts. A pydantic model
        has no ``.get``, so the object path was an AttributeError waiting on any
        caller that skipped the factory.
        """
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block())
        from_object = resolve_undersampling_kwargs(cfg)
        from_dump = resolve_undersampling_kwargs(cfg.model_dump())
        from_raw = resolve_undersampling_kwargs(self._accel_block())
        assert from_object == from_dump == from_raw

    def test_none_config_falls_back_to_overrides(self):
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        resolved = resolve_undersampling_kwargs(None, {"max_acceleration": 12.0})
        assert resolved["max_acceleration"] == 12.0

    @pytest.mark.parametrize(
        ("field", "over_key", "mine", "theirs"),
        [
            ("max_acceleration", "max_acceleration", 32.0, 8.0),
            ("mask_seed", "seed", 1, 2),
            ("center_fraction", "center_fraction", 0.08, 0.04),
            ("schedule_type", "schedule_type", "step", "linear"),
            ("enforce_nested", "enforce_nested", False, True),
        ],
    )
    def test_a_disagreement_between_the_surfaces_raises(self, field, over_key, mine, theirs):
        """Plant: the block used to win silently; one fact stated twice now raises (NN17)."""
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        with pytest.raises(ValueError, match=f"undersampling.{field}=.*{over_key}="):
            resolve_undersampling_kwargs({field: mine}, {over_key: theirs})

    def test_agreeing_surfaces_build_the_value(self):
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        resolved = resolve_undersampling_kwargs({"mask_seed": 7}, {"seed": 7})
        assert resolved["seed"] == 7

    def test_an_undeclared_schema_default_neither_wins_nor_conflicts(self):
        """``model_fields_set``, not the dump: a schema default is not a declaration."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(max_acceleration=16.0))
        assert "mask_seed" not in cfg.model_fields_set
        assert resolve_undersampling_kwargs(cfg, {"seed": 3})["seed"] == 3
        # Declared nowhere: the block's schema default, as before.
        bare = AccelerationConfigSchema(acceleration_range=[2.0, 4.0])
        assert resolve_undersampling_kwargs(bare)["max_acceleration"] == bare.max_acceleration

    def test_acceleration_range_reaches_schedule_kwargs(self):
        """Without it the step schedule spans [1, max], so t=0 is the identity."""
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        resolved = resolve_undersampling_kwargs(self._accel_block())
        assert resolved["schedule_kwargs"]["acceleration_range"] == [
            2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0
        ]

    def test_caller_schedule_kwargs_is_not_mutated(self):
        """The old inline code mutated the caller's dict in place."""
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        caller = {"density_power": 1.6}
        resolve_undersampling_kwargs(self._accel_block(), {"schedule_kwargs": caller})
        assert caller == {"density_power": 1.6}

    def test_schema_to_process_realises_every_declared_rung(self):
        """End-to-end: the path that was broken, asserted at the seam.

        The process-level tests above already passed while the cohort ran a
        collapsed ladder, because they constructed the process directly and
        never went through the schema. This one starts where the YAML does.
        """
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block())
        process = KSpaceUndersamplingProcess(
            num_timesteps=28, **resolve_undersampling_kwargs(cfg)
        )
        assert process.min_center_fraction == 0.02
        assert process.declared_ladder_defects((256, 256)) == []

    def test_density_power_undeclared_keeps_the_stated_default(self):
        """0 of the cohort's arms declare this knob today; the fix must not
        silently move their runtime value off the literal they compute now."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block())
        assert "density_power" not in cfg.model_fields_set
        resolved = resolve_undersampling_kwargs(cfg)
        assert resolved["schedule_kwargs"]["density_power"] == 1.6

    def test_declared_density_power_reaches_schedule_kwargs(self):
        """The schema field (audit-advertised, schema default 2.0) was read
        nowhere before this fix: every declared value fell through to 1.6."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(density_power=4.0))
        assert "density_power" in cfg.model_fields_set
        resolved = resolve_undersampling_kwargs(cfg)
        assert resolved["schedule_kwargs"]["density_power"] == 4.0

    def test_density_power_dump_cannot_be_told_apart_from_default(self):
        """A ``model_dump()`` carries no field-set info, so a caller on that
        path (``ModelFactory``) cannot distinguish "declared 2.0" from "schema
        default 2.0" -- falls to the stated literal rather than guessing."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(density_power=4.0))
        resolved = resolve_undersampling_kwargs(cfg.model_dump())
        assert resolved["schedule_kwargs"]["density_power"] == 1.6

    def test_density_power_declared_twice_with_different_values_raises(self):
        """The schema field and the live undocumented ``schedule_kwargs``
        spelling (``model.model_kwargs.schedule_kwargs.density_power``) are two
        owners of the same fact; a disagreement must raise, not pick one
        silently (NN17)."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(density_power=4.0))
        with pytest.raises(ValueError, match="density_power"):
            resolve_undersampling_kwargs(
                cfg, {"schedule_kwargs": {"density_power": 6.0}}
            )

    def test_density_power_declared_twice_with_same_value_resolves(self):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(density_power=4.0))
        resolved = resolve_undersampling_kwargs(
            cfg, {"schedule_kwargs": {"density_power": 4.0}}
        )
        assert resolved["schedule_kwargs"]["density_power"] == 4.0

    def test_declared_schedule_power_reaches_the_built_ramp(self):
        """``undersampling.schedule_power`` was read nowhere: a declared 0.5 ran
        the accelerator's own 2.0, so the ramp was convex while the YAML said
        concave. Asserted on the BUILT accelerator, where the curve is computed."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(
            **self._accel_block(schedule_type="power_law", base_acceleration=1.0, schedule_power=0.5)
        )
        process = KSpaceUndersamplingProcess(num_timesteps=29, **resolve_undersampling_kwargs(cfg))
        accel = process.mask_generator._get_accelerator(process.mask_type)
        accel = getattr(accel, "accelerator", accel)
        assert accel.schedule_power == 0.5
        # t=1 of 28 under R = 1 + 31 * (1/28) ** 0.5; the dropped knob gave 1.04.
        assert accel.get_acceleration_factor(1) == pytest.approx(1.0 + 31.0 * (1 / 28) ** 0.5)

    def test_undeclared_schedule_power_is_not_forwarded(self):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(**self._accel_block(schedule_type="power_law"))
        assert "schedule_power" not in resolve_undersampling_kwargs(cfg)["schedule_kwargs"]

    def test_schedule_power_declared_twice_with_different_values_raises(self):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        cfg = AccelerationConfigSchema(
            **self._accel_block(schedule_type="power_law", schedule_power=0.5)
        )
        with pytest.raises(ValueError, match="schedule_power"):
            resolve_undersampling_kwargs(cfg, {"schedule_kwargs": {"schedule_power": 3.0}})

    def test_dropping_the_key_collapses_the_ladder(self):
        """Pin the cost, so a future ``extra="ignore"`` drop fails loudly here."""
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
            resolve_undersampling_kwargs,
        )

        block = self._accel_block()
        del block["min_center_fraction"]
        process = KSpaceUndersamplingProcess(
            num_timesteps=28, **resolve_undersampling_kwargs(block)
        )
        defects = process.declared_ladder_defects((256, 256))
        assert any("R=32" in d for d in defects)
        assert any("same" in d for d in defects)


class TestDynamicMaskBypassesNestingEnforcement:
    """``enable_dynamic_mask`` + ``enforce_nested`` was a 30x training slowdown.

    ``_generate_batch_masks_dynamic`` mutates the inner accelerator's seed per
    sample, and ``ColdDiffusionAccelerator`` caches its first-drop map on
    ``(shape, device, seed)``. So every sample missed the cache, rebuilt the whole
    cascade at ``num_timesteps`` mask evaluations, and left a permanent entry
    behind. Measured at 256x256 batch 2: 11 ms/step -> 334 ms/step, with the cache
    growing one entry per sample for the life of the run.

    ``get_acceleration_mask`` already documented that enforcement is meant to
    apply to the fixed-seed cascade only; nothing implemented it.
    """

    @staticmethod
    def _process(enforce: bool):
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        return KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=2.0,
            center_fraction=0.08,
            min_center_fraction=0.02,
            mask_type="random",
            seed=42,
            schedule_type="step",
            schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
            mask_direction="phase",
            phase_encode_axis=-1,
            enable_dynamic_mask=True,
            enforce_nested=enforce,
        )

    def test_dynamic_path_leaves_no_cache_entries(self):
        """The leak is the observable signature of the cliff: one cache entry per
        SAMPLE, never evicted. Asserting on entries rather than wall-clock keeps
        this deterministic on a shared runner."""
        import torch

        p = self._process(enforce=True)
        for _ in range(4):
            p._generate_batch_masks_dynamic(
                2, torch.randint(0, 28, (2,)), (64, 64), torch.device("cpu")
            )
        acc = p.mask_generator._get_accelerator("random")
        assert len(acc._nested_cache) == 0, (
            f"{len(acc._nested_cache)} first-drop maps cached from the dynamic "
            "path; enforcement must be bypassed there"
        )

    def test_enforce_flag_is_restored(self):
        """The bypass must be invisible outside the loop — otherwise validation
        silently loses the nesting guarantee it depends on."""
        import torch

        p = self._process(enforce=True)
        acc = p.mask_generator._get_accelerator("random")
        p._generate_batch_masks_dynamic(
            2, torch.randint(0, 28, (2,)), (64, 64), torch.device("cpu")
        )
        assert acc.enforce_nested is True

    def test_fixed_seed_cascade_still_nests(self):
        """The whole point of the flag. Bypassing it for dynamic masks must not
        weaken the path the reverse trajectory and validation actually walk."""
        import torch

        p = self._process(enforce=True)
        acc = p.mask_generator._get_accelerator("random")
        p._generate_batch_masks_dynamic(
            2, torch.randint(0, 28, (2,)), (64, 64), torch.device("cpu")
        )
        masks = [
            acc.get_acceleration_mask((1, 64, 64), t)[0].bool() for t in range(28)
        ]
        violations = sum(1 for t in range(27) if (masks[t + 1] & ~masks[t]).any())
        assert violations == 0, f"{violations}/27 nesting violations after the bypass"


# ---------------------------------------------------------------------------
# Schedule certification audits (papers' C1 leak-freeness, inert levels, C4)
# ---------------------------------------------------------------------------


def _exp11_cascade(*, enforce_nested):
    """The exp_11 arm parameterised on nesting enforcement (equispaced/step)."""
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    return KSpaceUndersamplingProcess(
        num_timesteps=28,
        max_acceleration=32.0,
        base_acceleration=2.0,
        center_fraction=0.08,
        min_center_fraction=0.02,
        mask_type="equispaced",
        seed=42,
        schedule_type="step",
        schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
        enforce_nested=enforce_nested,
    )


def _planted(masks):
    """A process whose audits walk a hand-built cascade instead of the generator's."""
    process = _exp11_cascade(enforce_nested=False)
    # ``**_`` so the stub keeps accepting keyword extensions to the real signature
    # (``raw=`` arrived with the enforced-vs-family leak distinction); a planted
    # cascade is enforcement-free by definition, so the flag has nothing to change.
    process._cascade_masks = lambda image_shape, **_: iter(enumerate(masks))
    return process


def _mask4(*removed):
    """4x4 all-kept mask with the given (row, col) bins removed."""
    m = torch.ones(4, 4, dtype=torch.bool)
    for r, c in removed:
        m[r, c] = False
    return m


class TestNestingLeakReport:
    A, B = (0, 0), (1, 1)

    def test_enforced_cascade_is_leak_free(self):
        assert _exp11_cascade(enforce_nested=True).nesting_leak_report((64, 64)) == []

    def test_unenforced_step_schedule_leaks(self):
        """The defect the audit exists for: equispaced stride sets do not nest."""
        report = _exp11_cascade(enforce_nested=False).nesting_leak_report((64, 64))
        assert report, "equispaced/step without enforcement is known to leak"
        for entry in report:
            assert 0 < entry["leak_fraction"] <= 1
            # Adjacency violations are a subset of the running-union count.
            assert entry["consecutive_bins"] <= entry["reintroduced_bins"]

    def test_planted_reintroduction_fields_are_exact(self):
        """Bin A removed at level 0, back at level 2, still held at level 3.

        Level 3 keeps the same mask as level 2, so A is no adjacency violation
        there -- only the running union still knows it was ever removed. A
        consecutive-pair check would call level 3 clean.
        """
        masks = [
            _mask4(self.A),
            _mask4(self.A, self.B),
            _mask4(self.B),
            _mask4(self.B),
        ]
        assert _planted(masks).nesting_leak_report((4, 4)) == [
            {"t": 2, "reintroduced_bins": 1, "consecutive_bins": 1,
             "leak_fraction": 1 / 15},
            {"t": 3, "reintroduced_bins": 1, "consecutive_bins": 0,
             "leak_fraction": 1 / 15},
        ]

    def test_nested_planted_cascade_is_clean(self):
        masks = [_mask4(), _mask4(self.A), _mask4(self.A, self.B)]
        assert _planted(masks).nesting_leak_report((4, 4)) == []


class TestInertStepReport:
    A = (0, 0)

    def test_planted_inert_levels_are_indexed(self):
        masks = [_mask4(), _mask4(), _mask4(self.A), _mask4(self.A)]
        assert _planted(masks).inert_step_report((4, 4)) == [1, 3]

    def test_strictly_shrinking_cascade_has_none(self):
        masks = [_mask4(), _mask4(self.A), _mask4(self.A, (1, 1))]
        assert _planted(masks).inert_step_report((4, 4)) == []

    def test_step_schedule_pigeonhole_is_visible(self):
        """28 levels over 7 rungs leave at most 28 - 7 levels with nothing to do.

        The native enforce_nested splits one rung into two realised masks, so one fewer.

        This is the forward-side twin of issue #535: the nested cascade is fine
        (leak-free), but the timestep axis is degenerate inside each rung.
        """
        inert = _exp11_cascade(enforce_nested=True).inert_step_report((64, 64))
        assert 28 - 8 <= len(inert) <= 28 - 7


class TestRemovedLineEnergyStats:
    A, B, C = (0, 0), (1, 1), (2, 2)

    def _flat_kspace(self):
        return torch.ones(1, 1, 4, 4, dtype=torch.complex64)

    def test_flat_spectrum_fractions_count_bins(self):
        """Uniform energy: per-level fraction is bins_removed / total bins."""
        masks = [_mask4(), _mask4(self.A, self.B), _mask4(self.A, self.B, self.C)]
        stats = _planted(masks).removed_line_energy_stats(
            (4, 4), self._flat_kspace(), domain="kspace"
        )
        assert [(s["t"], s["bins_removed"]) for s in stats] == [(1, 2), (2, 1)]
        assert stats[0]["energy_fraction"] == pytest.approx(2 / 16)
        assert stats[1]["energy_fraction"] == pytest.approx(1 / 16)
        assert stats[0]["share"] == pytest.approx(2 / 3)
        assert sum(s["share"] for s in stats) == pytest.approx(1.0)

    def test_nested_fractions_sum_to_total_removed_energy(self):
        """delta_t bookkeeping: on a nested cascade nothing is double-counted."""
        masks = [_mask4(), _mask4(self.A, self.B), _mask4(self.A, self.B, self.C)]
        stats = _planted(masks).removed_line_energy_stats(
            (4, 4), self._flat_kspace(), domain="kspace"
        )
        kept_first, kept_last = int(masks[0].sum()), int(masks[-1].sum())
        assert sum(s["energy_fraction"] for s in stats) == pytest.approx(
            (kept_first - kept_last) / 16
        )

    def test_image_domain_routes_through_centred_fft(self):
        """A constant image is a DC spike at (H//2, W//2) under fft2c.

        Removing the centre bin must therefore carry ~all the energy, and
        removing a corner bin ~none -- this pins the shifted convention; a raw
        (unshifted) FFT would score the two levels the other way around.
        """
        dc, corner = (2, 2), (0, 0)
        masks = [_mask4(), _mask4(dc), _mask4(dc, corner)]
        stats = _planted(masks).removed_line_energy_stats(
            (4, 4), torch.ones(1, 1, 4, 4), domain="image"
        )
        assert stats[0]["energy_fraction"] == pytest.approx(1.0, abs=1e-6)
        assert stats[1]["energy_fraction"] == pytest.approx(0.0, abs=1e-6)

    def test_unknown_domain_raises(self):
        with pytest.raises(ValueError, match="domain"):
            _planted([_mask4()]).removed_line_energy_stats(
                (4, 4), self._flat_kspace(), domain="fourier"
            )

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            _exp11_cascade(enforce_nested=True).removed_line_energy_stats(
                (64, 64), torch.ones(1, 1, 32, 32)
            )

    def test_real_cascade_bookkeeping_is_consistent(self):
        process = _exp11_cascade(enforce_nested=True)
        stats = process.removed_line_energy_stats(
            (64, 64), torch.rand(2, 3, 64, 64)
        )
        masks = [kept for _t, kept in process._cascade_masks((64, 64))]
        removed_bins = int(masks[0].sum()) - int(masks[-1].sum())
        assert sum(s["bins_removed"] for s in stats) == removed_bins
        assert sum(s["share"] for s in stats) == pytest.approx(1.0)


class TestScheduleCertificationReport:
    A, B, C = (0, 0), (1, 1), (2, 2)

    def test_bundles_verdicts_without_batch(self):
        process = _exp11_cascade(enforce_nested=True)
        report = process.schedule_certification_report((64, 64))
        assert report["leak_free"] is True
        assert report["leaks"] == []
        assert report["inert_steps"] == process.inert_step_report((64, 64))
        assert report["allocation"] is None

    def test_allocation_verdict_tracks_the_threshold(self):
        masks = [_mask4(), _mask4(self.A, self.B), _mask4(self.A, self.B, self.C)]
        batch = torch.ones(1, 1, 4, 4, dtype=torch.complex64)
        report = _planted(masks).schedule_certification_report(
            (4, 4), batch, max_level_share=0.5, domain="kspace"
        )
        alloc = report["allocation"]
        assert alloc["argmax_level"] == 1
        assert alloc["max_level_share"] == pytest.approx(2 / 3)
        assert alloc["ok"] is False
        relaxed = _planted(masks).schedule_certification_report(
            (4, 4), batch, max_level_share=0.7, domain="kspace"
        )
        assert relaxed["allocation"]["ok"] is True


class TestDeclaredLadderDefectStringsAreStable:
    """The CI ratchet baselines 62 arms against these EXACT strings.

    ``scripts/ci/check_acceleration_ladder_realisable.py`` compares
    ``declared_ladder_defects`` output byte-for-byte against its stored
    baseline, so any rewording silently un-baselines every known-defective
    arm. The schedule-certification audits above were added as NEW methods for
    exactly this reason; this test makes a drive-by "improvement" of the old
    strings fail loudly instead.
    """

    def test_exp11_static_acs_defect_strings_are_byte_identical(self):
        assert _exp11_process(None).declared_ladder_defects((256, 256)) == [
            "declared rung R=32 realises R=12.19 at t=24 (off by 62% > 25%)",
            "declared rungs R=[16.0, 32.0] all realise the same 5376-bin mask "
            "(5376 of 65536 bins)",
        ]


class TestSamplerDeterminismValidation:
    """C6 knobs fail loud at BUILD (the dc_method/reverse_mode pattern):
    a bad sampler_sigma or selection_rule must never surface mid-sampling."""

    @staticmethod
    def _build(**kwargs):
        class _Identity(torch.nn.Module):
            def forward(self, x, t, **_kw):
                return x

        return sampler_over(
            model=_Identity(),
            num_timesteps=10,
            max_acceleration=4.0,
            center_fraction=0.08,
            **kwargs,
            kspace_log_scaled=False,
        )

    def test_defaults_are_deterministic(self):
        diffusion = self._build()
        assert diffusion.sampler_sigma == 0.0
        assert diffusion.sampler_seed is None
        assert diffusion.selection_rule == "fixed"

    def test_negative_sigma_raises(self):
        with pytest.raises(ValueError, match="sampler_sigma"):
            self._build(sampler_sigma=-0.1)

    def test_non_finite_sigma_raises(self):
        with pytest.raises(ValueError, match="sampler_sigma"):
            self._build(sampler_sigma=float("nan"))
        with pytest.raises(ValueError, match="sampler_sigma"):
            self._build(sampler_sigma=float("inf"))

    def test_unknown_selection_rule_raises(self):
        with pytest.raises(ValueError, match="selection_rule"):
            self._build(selection_rule="greedy")

    def test_valid_knobs_are_stored(self):
        diffusion = self._build(sampler_sigma=0.1, sampler_seed=7)
        assert diffusion.sampler_sigma == 0.1
        assert diffusion.sampler_seed == 7


class TestAcceleratorKwargsTranslation:
    """The config → ``create_kspace_accelerator`` mapping (issues #1059, #534).

    Three call sites build a ``KSpaceMaskGenerator`` from an
    ``AccelerationConfigSchema``. Two of them used to re-derive the kwargs by
    filtering ``model_dump()``, which forwards every schema field — defaults
    included — and never translates ``mask_seed`` to the accelerator's ``seed``.
    Once ``_reject_unknown_accelerator_kwargs`` landed that raised a TypeError
    the first time validation asked for a mask; before it existed the same
    kwargs were discarded silently, leaving ``seed=None`` and a cascade that is
    no longer nested. These tests pin the shared allowlist that replaced them.
    """

    ARM: ClassVar[dict[str, object]] = {
        "acceleration_type": "density_nested",
        "base_acceleration": 2.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0],
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": True,
        "enable_dynamic_mask": True,
    }

    def test_config_kwargs_construct_an_accelerator(self) -> None:
        """The kwargs must survive the gate that rejects unread names."""
        from spectramr.infrastructure.physics.sampling import create_kspace_accelerator
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        pattern, kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        assert pattern == "density_nested"
        accelerator = create_kspace_accelerator(
            acceleration_type=pattern, num_timesteps=28, **kwargs
        )
        assert accelerator is not None

    def test_mask_seed_is_translated_to_seed(self) -> None:
        """YAML says ``mask_seed``; the accelerator only knows ``seed``.

        Dropping it is not cosmetic: ``seed=None`` sends mask generation to the
        global RNG, so each call draws a fresh permutation instead of truncating
        one fixed ranking, and the cascade stops being nested (issue #1059).
        """
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        _, kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        assert kwargs["seed"] == 42
        assert "mask_seed" not in kwargs

    def test_schema_defaults_do_not_ride_along(self) -> None:
        """A dump-and-filter forwards every field; an allowlist forwards ten."""
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        _, kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        # Names the accelerator does not read, present in every ``model_dump()``.
        for junk in (
            "mixed_precision",
            "use_compile",
            "use_distributed",
            "gradient_accumulation_steps",
            "ground_truth_folder",
            "sampling_pattern",
            "schedule_steps",
            "enable_dynamic_mask",
            "acceleration_type",
        ):
            assert junk not in kwargs, f"{junk} would reach the accelerator"

    def test_schedule_type_becomes_acceleration_schedule(self) -> None:
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        _, kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        assert kwargs["acceleration_schedule"] == "step"
        assert "schedule_type" not in kwargs

    def test_schedule_kwargs_are_flattened(self) -> None:
        """``density_power`` is a top-level accelerator kwarg, not a nested dict."""
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        _, kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        assert kwargs["density_power"] == 1.6
        assert kwargs["acceleration_range"] == [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]
        assert "schedule_kwargs" not in kwargs

    def test_absent_mask_direction_is_omitted_not_none(self) -> None:
        """``line_axis=None`` is rejected downstream; absent means "keep default"."""
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
        )

        arm = {k: v for k, v in self.ARM.items() if k != "mask_direction"}
        _, kwargs = accelerator_kwargs_from_config(arm)
        assert "mask_direction" not in kwargs

    def test_an_undeclared_floor_is_forwarded_as_none(self) -> None:
        """The accelerator owns the "core is ``center_fraction``" default, not this map.

        Substituting ``center_fraction`` here turned every undeclared floor into a
        declared one, so the accelerators' build-time floor check refused the
        library default (0.0325) at 32x on every family (#2516).
        """
        from spectramr.infrastructure.physics.sampling import create_kspace_accelerator
        from spectramr.models.diffusion.kspace_process import build_accelerator_kwargs

        kwargs = build_accelerator_kwargs(
            max_acceleration=32.0,
            base_acceleration=2.0,
            center_fraction=0.0325,
            min_center_fraction=None,
        )
        assert kwargs["min_center_fraction"] is None
        for pattern in ("variable_density", "density_nested", "nested", "random_cartesian"):
            create_kspace_accelerator(pattern, num_timesteps=28, **kwargs)

    def test_planted_mirrored_floor_refuses_the_default(self) -> None:
        """What the forwarding used to do: the same default becomes an unreachable floor."""
        from spectramr.infrastructure.physics.sampling import create_kspace_accelerator
        from spectramr.models.diffusion.kspace_process import build_accelerator_kwargs

        kwargs = build_accelerator_kwargs(
            max_acceleration=32.0,
            base_acceleration=2.0,
            center_fraction=0.0325,
            min_center_fraction=None,
        )
        kwargs["min_center_fraction"] = kwargs["center_fraction"]
        with pytest.raises(ValueError, match="exceeds the sampling budget"):
            create_kspace_accelerator("variable_density", num_timesteps=28, **kwargs)

    def test_process_and_strategy_paths_agree(self) -> None:
        """The regression that stops the two paths drifting apart again.

        ``KSpaceUndersamplingProcess`` (the generator side) and
        ``accelerator_kwargs_from_config`` (the strategy/builder side) must build
        the same accelerator from the same YAML block — otherwise training and
        validation undersample differently and the metric is meaningless.
        """
        from spectramr.models.diffusion.kspace_process import (
            accelerator_kwargs_from_config,
            resolve_undersampling_kwargs,
        )

        _, strategy_kwargs = accelerator_kwargs_from_config(self.ARM, phase_encode_axis=-1)
        process = KSpaceUndersamplingProcess(
            num_timesteps=28, **resolve_undersampling_kwargs(self.ARM, phase_encode_axis=-1)
        )
        assert process.mask_generator._accelerator_kwargs == strategy_kwargs


class TestRungsRealisedAtNoTimestepAreReported:
    """Issue #1171: ``per_rung`` is built from timesteps, so a skipped rung vanishes.

    ``declared_ladder_defects`` collects one representative timestep per declared
    rung and then checks realised-vs-nominal and duplicate-mask collisions over
    that mapping. A rung that no timestep reaches never enters the mapping at all,
    so both checks skipped it and the gate reported "defects: none" for a ladder
    that silently drops rungs.

    The step index is ``min(int(t/(T-1) * K), K - 1)`` and takes at most ``T``
    distinct values, so ``K > T`` guarantees unreachable entries. This is the
    config-time counterpart of the raise in
    ``KSpaceAccelerator.timestep_for_acceleration``.
    """

    def _process(self, ladder, timesteps):
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        return KSpaceUndersamplingProcess(
            num_timesteps=timesteps,
            max_acceleration=float(max(ladder)),
            base_acceleration=float(min(ladder)),
            center_fraction=0.08,
            min_center_fraction=0.02,
            mask_type="equispaced",
            seed=42,
            schedule_type="step",
            schedule_kwargs={"acceleration_range": [float(r) for r in ladder]},
        )

    def test_more_rungs_than_timesteps_is_reported(self):
        """8 rungs over 4 timesteps: half of them are unreachable."""
        process = self._process([2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0], 4)

        realised = {nom for _t, nom, _eff, _kept in process.describe_ladder((256, 256))}
        skipped = [r for r in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0) if r not in realised]
        assert skipped, "premise: 8 rungs over 4 timesteps must skip some"

        defects = process.declared_ladder_defects((256, 256))
        assert any("realised at NO timestep" in d for d in defects), (
            f"a ladder skipping {skipped} must be reported, got {defects}"
        )

    def test_the_message_names_the_counts_that_have_to_change(self):
        """A defect a reader cannot act on is barely better than silence."""
        process = self._process([2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0], 4)
        message = " | ".join(process.declared_ladder_defects((256, 256)))
        assert "8 entries" in message
        assert "4 timesteps" in message

    def test_one_rung_per_timestep_is_clean(self):
        """The shape #1155 moved the kspace_filling cohort to; must stay silent."""
        ladder = [2.0, 4.0, 8.0, 16.0]
        assert self._process(ladder, 4).declared_ladder_defects((256, 256)) == []

    def test_fewer_rungs_than_timesteps_is_clean(self):
        """7 rungs over 28 timesteps — the shape all 7 mismatched corpus arms have.

        Measured 2026-08-17: every arm under ``experiments/inprogress/`` whose
        ``len(acceleration_range) != timesteps`` has FEWER rungs than timesteps, so
        this new defect class must not move the ratchet baseline for any of them.
        """
        ladder = [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]
        assert self._process(ladder, 28).declared_ladder_defects((256, 256)) == []

    def test_assert_ladder_realisable_also_raises_on_a_skipped_rung(self):
        """The hard assertion must cover the new defect class, not just #534's."""
        process = self._process([2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0], 4)
        with pytest.raises(ValueError, match="not realisable"):
            process.assert_ladder_realisable((256, 256))


class TestReverseTrajectoryStartTimestep:
    """The reverse schedule starts where the measurement actually is (#535/#1388).

    ``sample()`` used to build every trajectory from ``num_timesteps - 1``, which is
    only the correct head when the input sits at MAX acceleration. Cascading
    validation evaluates several rungs against one sampler, so every rung below the
    top replayed the fully-degraded schedule. Those extra steps cannot write
    anything -- with a nested mask family the ``mask_next`` of any step above the
    measurement's own timestep is already inside the observed support, so the reveal
    is empty -- but each one still pays a ``q_sample`` plus a device sync in the
    inert-step guard.

    The suite pins both halves: the schedule SHAPE (via ``dc_method="soft"``, which
    disables the inert-step skip so every scheduled step calls the model and the
    call trace IS the schedule) and the RESULT (via ``dc_method="hard"``, where the
    surviving trajectory must be bit-identical to the old one).
    """

    TIMESTEPS = 8

    @pytest.fixture
    def nested_process(self) -> KSpaceUndersamplingProcess:
        """A certified-nested cascade -- the precondition the equivalence needs."""
        process = KSpaceUndersamplingProcess(
            num_timesteps=self.TIMESTEPS,
            max_acceleration=8.0,
            base_acceleration=1.0,
            center_fraction=0.1,
            mask_type="density_nested",
            enforce_nested=True,
            nested_tolerance=1.0,
            seed=42,
            schedule_type="linear",
        )
        # Guard the premise rather than assume it: without nesting the steps above
        # the head DO reveal coefficients and the equivalence below is false.
        assert process.nesting_leak_report((32, 32)) == []
        return process

    class _SpyModel(torch.nn.Module):
        """Records the timestep of every model call; output depends on ``t``.

        The ``t``-dependence matters: it makes the bit-identity assertion sensitive
        to ANY divergence in the trajectory, not just to a different step count.

        Carries a ``dc_layer`` because the ``dc_method="soft"`` cases below use
        'soft' only as a means to disable the hard-DC inert-step skip (so the
        call trace IS the schedule); soft now delegates to the trained layer
        like every other non-hard method.
        """

        def __init__(self, process: KSpaceUndersamplingProcess) -> None:
            super().__init__()
            from spectramr.infrastructure.physics.data_consistency import (
                SoftDataConsistency,
            )

            self.kspace_process = process
            self.dc_layer = SoftDataConsistency(lambda_init=1.0)
            self.seen: list[int] = []

        def forward(self, x: torch.Tensor, t: torch.Tensor, **_kw: object) -> torch.Tensor:
            self.seen.append(int(t[0]))
            return x * 0.5 + float(t[0]) * 0.01

    def _sampler(
        self, process: KSpaceUndersamplingProcess, dc_method: str
    ) -> tuple["TestReverseTrajectoryStartTimestep._SpyModel", PhysicsInformedColdDiffusion]:
        model = self._SpyModel(process)
        sampler = sampler_over(
            model=model,
            num_timesteps=self.TIMESTEPS,
            sampling_steps=self.TIMESTEPS,
            dc_method=dc_method,
            reverse_mode="replace_freeze_dc",
            kspace_log_scaled=False,
        )
        return model, sampler

    @staticmethod
    def _measurement(
        process: KSpaceUndersamplingProcess, t_used: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """k-space degraded at ``t_used`` -- what a cascade rung actually hands in."""
        torch.manual_seed(0)
        clean = torch.randn(1, 2, 32, 32)
        _, mask = process.q_sample(clean, torch.tensor([t_used]))
        return clean * mask, mask

    def test_none_preserves_the_legacy_fully_degraded_head(self, nested_process):
        """Default is unchanged: head at ``num_timesteps - 1``, floor at the minimum."""
        model, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, 3)

        sampler.sample(measurement, mask)

        floor = nested_process.min_meaningful_timestep()
        assert model.seen == list(range(self.TIMESTEPS - 1, floor - 1, -1))

    def test_start_timestep_becomes_the_trajectory_head(self, nested_process):
        """The schedule starts at the rung's own timestep and still lands on the floor."""
        model, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, 3)

        sampler.sample(measurement, mask, start_timestep=3)

        assert model.seen == [3, 2, 1]

    def test_steps_above_the_head_were_provably_inert(self, nested_process):
        """Old behaviour SCHEDULED 7 steps but only 3 could write: the wasted 4."""
        model, sampler = self._sampler(nested_process, "hard")
        measurement, mask = self._measurement(nested_process, 3)

        sampler.sample(measurement, mask)

        # The inert-step guard already skipped everything above t=3 -- at a cost.
        assert model.seen == [3, 2, 1]

    def test_result_is_bit_identical_to_the_legacy_trajectory(self, nested_process):
        """The decisive property: this removes only steps that never wrote anything.

        Under ``dc_method="hard"`` on a nested cascade the old schedule's surviving
        steps ARE the new schedule, so the reconstruction must match exactly -- not
        approximately. A tolerance here would hide precisely the regression the test
        exists to catch.
        """
        measurement, mask = self._measurement(nested_process, 3)

        _, legacy = self._sampler(nested_process, "hard")
        _, scoped = self._sampler(nested_process, "hard")

        assert torch.equal(
            legacy.sample(measurement, mask),
            scoped.sample(measurement, mask, start_timestep=3),
        )

    def test_head_at_the_horizon_reproduces_the_default(self, nested_process):
        """``start_timestep=num_timesteps-1`` is the boundary, and it is legal."""
        model, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, self.TIMESTEPS - 1)

        sampler.sample(measurement, mask, start_timestep=self.TIMESTEPS - 1)

        floor = nested_process.min_meaningful_timestep()
        assert model.seen == list(range(self.TIMESTEPS - 1, floor - 1, -1))

    def test_head_above_the_horizon_raises(self, nested_process):
        """No silent clamp to the horizon (non-negotiable 3)."""
        _, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, 3)

        with pytest.raises(ValueError, match="outside the meaningful reverse range"):
            sampler.sample(measurement, mask, start_timestep=self.TIMESTEPS)

    def test_head_below_the_floor_raises(self, nested_process):
        """The inverted-range trap: ``linspace`` ASCENDS below the floor.

        ``torch.linspace(0, 1, n)`` counts UP, and the ``sorted(..., reverse=True)``
        normalisation would then hand the loop a schedule whose head is ABOVE the
        requested one -- silently restoring the trajectory the caller asked to skip.
        Rejected rather than clamped for exactly that reason.
        """
        assert nested_process.min_meaningful_timestep() == 1
        _, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, 3)

        with pytest.raises(ValueError, match="outside the meaningful reverse range"):
            sampler.sample(measurement, mask, start_timestep=0)

    def test_negative_head_raises(self, nested_process):
        """Guards the lower bound independently of where the floor happens to sit."""
        _, sampler = self._sampler(nested_process, "soft")
        measurement, mask = self._measurement(nested_process, 3)

        with pytest.raises(ValueError, match="outside the meaningful reverse range"):
            sampler.sample(measurement, mask, start_timestep=-1)


class TestMaskDeviceInheritance:
    """The process inherits its mask device from the run configuration (#1508).

    ``KSpaceMaskGenerator`` serves masks from a device-resident ``[T, 1, H, W]``
    table only when BOTH its own device and the incoming ``timesteps`` are
    non-CPU. Built device-less, this process pinned the generator to CPU, so the
    table was never reached and every ``q_sample`` paid the
    ``timesteps.to("cpu").tolist()`` host sync the table exists to remove --
    while the strategy-side generator, constructed with ``device=self.device``,
    did take the fast path. The device is threaded in from the configuration
    rather than sniffed off a tensor, which non-negotiable 9b forbids.
    """

    @staticmethod
    def _process(**kwargs) -> KSpaceUndersamplingProcess:
        return KSpaceUndersamplingProcess(
            num_timesteps=8,
            max_acceleration=8.0,
            center_fraction=0.08,
            mask_type="variable_density",
            seed=42,
            **kwargs,
        )

    def test_default_is_cpu_unchanged(self) -> None:
        """``None`` keeps the historical behaviour; it never resolves a device.

        Resolving here would raise on every legitimately CPU-only construction
        (the witness schedule certification, unit tests, CI wiring), because the
        accelerated-run contract makes resolution fail without an accelerator.
        """
        process = self._process()
        assert process.mask_device is None
        assert process.mask_generator.device.type == "cpu"

    def test_declared_device_reaches_the_mask_generator(self) -> None:
        """The wire itself, checkable without an accelerator present.

        ``torch.device("cuda")`` is constructible on a CPU-only host, and the
        generator only stores it -- so dropping ``device=`` from the
        ``create_kspace_mask_generator`` call turns this red everywhere, not just
        on a GPU runner.
        """
        process = self._process(device="cuda")
        assert process.mask_device == torch.device("cuda")
        assert process.mask_generator.device.type == "cuda"

    def test_accepts_a_torch_device_object(self) -> None:
        process = self._process(device=torch.device("cpu"))
        assert process.mask_device == torch.device("cpu")
        assert process.mask_generator.device.type == "cpu"

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_q_sample_populates_the_mask_table(self) -> None:
        """The observation from #1508, inverted: the table is now reached.

        Before the fix this asserted ``len(...) == 0`` after a CUDA ``q_sample``
        -- the generator was CPU-pinned, so the fast-path gate never opened.
        """
        process = self._process(device="cuda").eval()
        cache = process.mask_generator._mask_tables
        assert len(cache) == 0

        x_start = torch.randn(2, 2, 64, 64, device="cuda")
        t = torch.full((2,), 5, device="cuda", dtype=torch.long)
        with torch.no_grad():
            _, masks = process.q_sample(x_start, t)

        assert masks.device.type == "cuda"
        assert len(cache) == 1

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_device_less_process_still_takes_the_slow_path(self) -> None:
        """The defect shape itself, pinned: no declared device, no table.

        Keeps the two halves of the gate distinguishable -- a future change that
        made the generator sniff the tensor device would turn this red, which is
        the behaviour non-negotiable 9b rules out.
        """
        process = self._process().eval()
        x_start = torch.randn(2, 2, 64, 64, device="cuda")
        t = torch.full((2,), 5, device="cuda", dtype=torch.long)
        with torch.no_grad():
            process.q_sample(x_start, t)
        assert len(process.mask_generator._mask_tables) == 0


# ---------------------------------------------------------------------------
# train_identity_rung threading (issue #535)
# ---------------------------------------------------------------------------


class TestIdentityRungResolution:
    """The knob must survive the config -> process translation, both ways.

    ``resolve_undersampling_kwargs`` is the SSOT the generator, the CI ladder
    gate and the witness checks all call, so a knob that stops here is declared
    and dead -- the non-negotiable 8 shape. These pin the translation itself
    rather than the floor, which its own tests cover.
    """

    def test_resolver_forwards_the_declared_knob(self) -> None:
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        cfg = AccelerationConfigSchema(base_acceleration=1.0, train_identity_rung=True)
        assert resolve_undersampling_kwargs(cfg)["train_identity_rung"] is True

    def test_resolver_defaults_the_knob_off(self) -> None:
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        cfg = AccelerationConfigSchema(base_acceleration=1.0)
        assert resolve_undersampling_kwargs(cfg)["train_identity_rung"] is False

    def test_resolved_kwargs_construct_a_process_with_the_lowered_floor(self) -> None:
        """The end-to-end translation, not the dict key in isolation.

        ``**resolve_undersampling_kwargs(...)`` is exactly how the generator
        builds the process, so this is the path a run takes.
        """
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
            resolve_undersampling_kwargs,
        )

        base = {
            "base_acceleration": 1.0,
            "max_acceleration": 32.0,
            "center_fraction": 0.08,
            "acceleration_type": "equispaced",
            "schedule_type": "linear",
        }
        off = KSpaceUndersamplingProcess(
            num_timesteps=28,
            **resolve_undersampling_kwargs(AccelerationConfigSchema(**base)),
        )
        on = KSpaceUndersamplingProcess(
            num_timesteps=28,
            **resolve_undersampling_kwargs(
                AccelerationConfigSchema(**base, train_identity_rung=True)
            ),
        )
        assert off.min_meaningful_timestep() == 1
        assert on.min_meaningful_timestep() == 0

    def test_accelerator_kwargs_do_not_carry_the_knob(self) -> None:
        """It is a property of the diffusion process, not of a mask pattern.

        Forwarding it would reach an accelerator that has no notion of a
        timestep floor; the forwarded set is enumerated explicitly, so this
        pins that enumeration rather than an absence of a typo.
        """
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import accelerator_kwargs_from_config

        _pattern, kwargs = accelerator_kwargs_from_config(
            AccelerationConfigSchema(base_acceleration=1.0, train_identity_rung=True)
        )
        assert "train_identity_rung" not in kwargs

    def test_a_declared_false_against_an_override_saying_true_raises(self) -> None:
        """The falsy-``or`` reversion, pinned.

        ``False or True`` is ``True``, so reading this key with an ``or`` chain
        would silently switch the rung ON for an arm that turned it off; a
        declared ``False`` is a declaration, so the two surfaces disagree.

        The second half is what makes the first half discriminating: a resolver
        that ignored ``overrides`` altogether would never see the conflict.
        """
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        with pytest.raises(ValueError, match="train_identity_rung"):
            resolve_undersampling_kwargs({"train_identity_rung": False}, {"train_identity_rung": True})

        # Absent on the arm -> the override is the live source of the value.
        from_override = resolve_undersampling_kwargs({}, {"train_identity_rung": True})
        assert from_override["train_identity_rung"] is True


# Falsy-but-legal declarations survive resolution (issue #690). Each row is
# (config key, override key, resolved key, falsy value, fallback when absent).
_FALSY_LEGAL = [
    ("mask_seed", "seed", "seed", 0, 42),
    ("center_fraction", "center_fraction", "center_fraction", 0.0, 0.0325),
    ("min_center_fraction", "min_center_fraction", "min_center_fraction", 0.0, None),
]


def _legacy_or_resolve(accel: dict, over: dict, key: str, over_key: str, default):
    """The pre-#690 ``or`` chain, kept only to show the test discriminates."""
    return accel.get(key) or over.get(over_key, default)


class TestFalsyDeclarationsSurviveResolution:
    @pytest.mark.parametrize(("key", "over_key", "out_key", "value", "fallback"), _FALSY_LEGAL)
    def test_declared_on_the_config(self, key, over_key, out_key, value, fallback) -> None:
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        assert resolve_undersampling_kwargs({key: value})[out_key] == value
        assert resolve_undersampling_kwargs({key: value})[out_key] is not None

    @pytest.mark.parametrize(("key", "over_key", "out_key", "value", "fallback"), _FALSY_LEGAL)
    def test_declared_on_the_overrides(self, key, over_key, out_key, value, fallback) -> None:
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        assert resolve_undersampling_kwargs({}, {over_key: value})[out_key] == value

    @pytest.mark.parametrize(("key", "over_key", "out_key", "value", "fallback"), _FALSY_LEGAL)
    def test_absent_still_falls_back(self, key, over_key, out_key, value, fallback) -> None:
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        assert resolve_undersampling_kwargs({})[out_key] == fallback

    @pytest.mark.parametrize(("key", "over_key", "out_key", "value", "fallback"), _FALSY_LEGAL)
    def test_planted_or_chain_discards_the_declaration(
        self, key, over_key, out_key, value, fallback
    ) -> None:
        legacy = _legacy_or_resolve({key: value}, {}, key, over_key, fallback)
        assert legacy == fallback
        assert legacy != value

    def test_seed_zero_reaches_the_accelerator(self) -> None:
        """Through the schema, so a model_dump carrying every default is exercised."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        resolved = resolve_undersampling_kwargs(
            AccelerationConfigSchema(mask_seed=0, center_fraction=0.0, min_center_fraction=0.0)
        )
        assert (resolved["seed"], resolved["center_fraction"], resolved["min_center_fraction"]) == (
            0,
            0.0,
            0.0,
        )


def _stochastic_sampler(sigma: float, seed: int | None = 7):
    """``_sampler`` with the C6 knobs on, so two calls can be compared stream for stream."""
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
    )

    process = KSpaceUndersamplingProcess(
        num_timesteps=28,
        max_acceleration=32.0,
        base_acceleration=2.0,
        center_fraction=0.08,
        min_center_fraction=0.02,
        mask_type="equispaced",
        seed=42,
        schedule_type="step",
        schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
    )
    process.eval()
    model = _CountingStub(process)
    model.eval()
    sampler = sampler_over(
        model,
        num_timesteps=28,
        dc_method="hard",
        dc_weight=0.5,
        sampling_steps=20,
        reverse_mode="replace_freeze",
        reverse_clip_ratio=1.3,
        sampler_sigma=sigma,
        sampler_seed=seed,
        kspace_log_scaled=False,
    )
    return sampler, process


class TestEnsembleSeedOffset:
    """``sample(seed_offset=i)`` -- one noise stream per ensemble member (2026-09).

    The C6 contract reseeds at every ``sample()`` entry, so N calls at the same
    seed were N identical reconstructions; a validation ensemble needs member
    ``i`` to be a deterministic function of (measurement, mask, seed, i).
    """

    def test_offset_zero_is_the_legacy_stream(self) -> None:
        sampler, process = _stochastic_sampler(0.1)
        measurement, mask = _r2_measurement(process)
        legacy = sampler.sample(measurement, mask)
        member_zero = sampler.sample(measurement, mask, seed_offset=0)
        assert torch.equal(legacy, member_zero)

    def test_distinct_offsets_draw_distinct_reproducible_noise(self) -> None:
        sampler, process = _stochastic_sampler(0.1)
        measurement, mask = _r2_measurement(process)
        member_zero = sampler.sample(measurement, mask, seed_offset=0)
        member_one = sampler.sample(measurement, mask, seed_offset=1)
        assert not torch.equal(member_zero, member_one)
        assert torch.equal(member_one, sampler.sample(measurement, mask, seed_offset=1))

    def test_the_offset_has_nothing_to_shift_at_sigma_zero(self) -> None:
        """The deterministic path stays bit-for-bit what it was."""
        sampler, process = _stochastic_sampler(0.0)
        measurement, mask = _r2_measurement(process)
        assert torch.equal(
            sampler.sample(measurement, mask, seed_offset=0),
            sampler.sample(measurement, mask, seed_offset=3),
        )

    def test_the_stream_is_seed_plus_offset(self) -> None:
        diffusion = TestSamplerDeterminismValidation._build(sampler_sigma=0.1, sampler_seed=7)
        diffusion._reseed_sampler_generator(2)
        drawn = torch.randn(4, generator=diffusion._active_sampler_generator())
        expected = torch.randn(4, generator=torch.Generator().manual_seed(9))
        assert torch.equal(drawn, expected)

    @pytest.mark.parametrize("bad", [-1, True, 1.5])
    def test_an_illegal_offset_is_refused(self, bad) -> None:
        diffusion = TestSamplerDeterminismValidation._build(sampler_sigma=0.1, sampler_seed=7)
        with pytest.raises(ValueError, match="seed_offset"):
            diffusion._reseed_sampler_generator(bad)


class TestMemberGenerator:
    """``member_generator`` is the one owner of ``seed + offset`` (Stage A shares it)."""

    def test_member_stream_is_seed_plus_offset(self) -> None:
        drawn = torch.randn(6, generator=member_generator(11, 3))
        assert torch.equal(drawn, torch.randn(6, generator=torch.Generator().manual_seed(14)))

    def test_the_sampler_stream_is_the_member_stream(self) -> None:
        diffusion = TestSamplerDeterminismValidation._build(sampler_sigma=0.1, sampler_seed=7)
        diffusion._reseed_sampler_generator(0)
        legacy = torch.randn(5, generator=torch.Generator().manual_seed(7))
        assert torch.equal(torch.randn(5, generator=diffusion._active_sampler_generator()), legacy)

    def test_no_seed_is_entropy_not_the_default_state(self) -> None:
        default = torch.randn(8, generator=torch.Generator())
        assert not torch.equal(torch.randn(8, generator=member_generator(None, 0)), default)

    @pytest.mark.parametrize("bad", [-1, True, 1.5])
    def test_an_illegal_offset_is_refused(self, bad) -> None:
        with pytest.raises(ValueError, match="seed_offset"):
            member_generator(7, bad)


# ---------------------------------------------------------------------------
# `mask_at` must be able to hit the memoised mask table.
#
# The fast path in `generate_batch_masks` is gated on BOTH the timestep tensor
# and the generator being off-CPU -- "a host-side table would need the index
# moved back, reintroducing this very sync". A bare `torch.tensor([t])` is
# always CPU, so every call missed the table and rebuilt the mask. The
# attribution path calls this once per scheduled step, per rung, per batch, and
# the cache's own note records a Scalene profile charging 24.24% of a run to
# the host copy it exists to avoid.
#
# Asserted as AGREEMENT with the generator's device rather than as "is cuda",
# so the test says the same thing on a CPU box and on an accelerator.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_mask_at_builds_its_timestep_on_the_generators_device():
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    process = KSpaceUndersamplingProcess(
        num_timesteps=8,
        base_acceleration=1.0,
        max_acceleration=4.0,
        center_fraction=0.08,
        mask_type="equispaced",
        train_identity_rung=True,
    )
    seen: dict[str, torch.Tensor] = {}
    real = process.mask_generator.generate_batch_masks

    def spy(*args, **kwargs):
        seen["timesteps"] = kwargs["timesteps"]
        return real(*args, **kwargs)

    process.mask_generator.generate_batch_masks = spy
    process.mask_at(3, (16, 16))

    assert seen["timesteps"].device == process.mask_generator.device, (
        "the timestep index is on a different device from the mask generator, "
        "so the memoised table is skipped and the mask is rebuilt every call"
    )


@pytest.mark.unit
def test_mask_at_names_the_device_explicitly_not_by_accident():
    """The agreement test above is VACUOUS on a CPU box.

    `torch.tensor([t])` and a default-constructed generator are both CPU, so the
    devices match whether or not `mask_at` asks for one -- and this box cannot
    run CUDA kernels (sm_110 against a cu126 build), so the accelerator case is
    unreachable here. Assert the request itself, which is what carries to a GPU
    node (non-negotiable 15: a gate that cannot fail is not a gate).
    """
    import ast
    import inspect
    import textwrap

    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    tree = ast.parse(textwrap.dedent(inspect.getsource(KSpaceUndersamplingProcess.mask_at)))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and "generate_batch_masks" in ast.unparse(n.func)
    ]
    assert len(calls) == 1, "expected exactly one mask build in mask_at"

    timesteps = next(k.value for k in calls[0].keywords if k.arg == "timesteps")
    rendered = ast.unparse(timesteps)
    assert "device=" in rendered, (
        f"mask_at builds its timestep index as `{rendered}` with no device, so it "
        "lands on CPU and misses the memoised mask table on every call"
    )


@pytest.mark.unit
def test_every_reverse_mode_has_exactly_one_loop():
    """``VALID_REVERSE_MODES`` is what the build validates against and
    ``_REVERSE_LOOPS`` is what ``sample`` dispatches on; a mode in one and not the
    other passes the build and raises at the first validation."""
    from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES
    from spectramr.models.diffusion.kspace_process.reverse_dispatch import _REVERSE_LOOPS

    assert set(_REVERSE_LOOPS) == set(VALID_REVERSE_MODES)


@pytest.mark.unit
def test_sample_refuses_a_mode_with_no_loop():
    """PLANTED: a mode that slipped past the constructor must raise, not fall
    through to a default loop (non-negotiable 3)."""
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
    )

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kspace_process = KSpaceUndersamplingProcess(
                num_timesteps=4, max_acceleration=4.0, center_fraction=0.08
            )

        def forward(self, x, t, **_kw):
            return x

    sampler = sampler_over(
        model=_Model(),
        num_timesteps=4,
        reverse_mode="replace_freeze_dc",
        kspace_log_scaled=False,
    )
    sampler.reverse_mode = "unregistered"
    with pytest.raises(ValueError, match="has no reverse loop"):
        sampler.sample(torch.zeros(1, 2, 16, 16), torch.ones(1, 1, 16, 16))


def test_prior_channel_range_is_no_longer_a_process_knob() -> None:
    """The source contrast left the diffusion state (#2452); the knob went with it."""
    with pytest.raises(TypeError):
        KSpaceUndersamplingProcess(num_timesteps=4, prior_channel_range=(0, 2))


class TestResolveSamplingSteps:
    """One step-count rule for the generator, the sampler and predict (#566, #1176)."""

    @pytest.mark.parametrize(("horizon", "expected"), [(29, 29), (1000, DEFAULT_SAMPLING_STEPS)])
    def test_an_undeclared_count_is_the_capped_default_and_is_logged(self, horizon, expected, caplog):
        """PLANTED (#1176): ``None or num_timesteps`` ran all 1000 steps and said nothing."""
        with caplog.at_level("WARNING"):
            assert resolve_sampling_steps(None, horizon) == expected
        assert "No sampling_steps declared" in caplog.text

    @pytest.mark.parametrize("declared", [0, -3, True, 2.5])
    def test_an_unusable_count_raises_rather_than_falling_back(self, declared):
        """PLANTED (#1176): ``or`` turned an explicit 0 into the full horizon."""
        with pytest.raises(ValueError, match="sampling_steps must be an integer >= 1"):
            resolve_sampling_steps(declared, 29)

    def test_a_declared_count_is_kept(self):
        assert resolve_sampling_steps(20, 29) == 20


class TestMeasuredWriteCeiling:
    """No clamp after data consistency rewrites an acquired coefficient (#2310)."""

    def _inputs(self):
        measurement = torch.zeros(1, 2, 2, 2)
        measurement[0, 0, 0, 0] = 5.0  # measured, above the ceiling
        measured = torch.tensor([[[[True, False], [False, False]]]])
        return torch.full((1, 1, 2, 2), 1.0), measurement, measured

    def test_hard_dc_leaves_measured_bins_unbounded(self):
        ceil, measurement, measured = self._inputs()
        write = measured_write_ceiling(ceil, measurement, measured, "hard")
        assert torch.isinf(write[measured]).all()
        assert torch.equal(write[~measured], ceil[~measured])

    def test_a_blend_admits_the_measurement_itself(self):
        ceil, measurement, measured = self._inputs()
        write = measured_write_ceiling(ceil, measurement, measured, "soft")
        assert float(write[measured].min()) == float(paired_magnitude(measurement)[measured].min())

    def test_a_guard_excursion_on_a_measured_bin_passes_unchanged(self):
        """PLANTED: ``max(1.3 env, |y|)`` cut a whitened-guard bin written at ``y + 2 sigma``."""
        from spectramr.models.diffusion.kspace_process import clamp_to_magnitude_ceiling

        sigma = 0.1
        ceil = torch.full((1, 1, 1, 2), 1.3)  # 1.3x a unit envelope
        measurement = torch.tensor([[[[1.3, 0.0]], [[0.0, 0.0]]]])  # bin 0 measured at |y| = 1.3
        measured = torch.tensor([[[[True, False]]]])
        x = torch.tensor([[[[1.3 + 2 * sigma, 2.0]], [[0.0, 0.0]]]])  # guard bin, 2x proposal
        write = measured_write_ceiling(ceil, measurement, measured, "whitened_guard")
        out = clamp_to_magnitude_ceiling(x, write)
        assert float(out[0, 0, 0, 0]) == float(x[0, 0, 0, 0])
        assert float(out[0, 0, 0, 1]) == pytest.approx(1.3)

    def test_the_legacy_freeze_loop_keeps_an_outer_band_pinned(self):
        """PLANTED: ``replace_freeze`` hard-pins, then clamped the whole plane."""
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        out, meas, acquired = phantom.band_local_outlier_run("replace_freeze")
        assert torch.equal(out * acquired, meas)

    def test_the_freeze_dc_loop_keeps_an_outer_band_pinned(self):
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        out, meas, acquired = phantom.band_local_outlier_run("replace_freeze_dc")
        assert torch.equal(out * acquired, meas)


class TestAnUnboundedCeilingTrains:
    """The training-forward clamp under hard DC: ``+inf`` on the measured rows."""

    def _arm(self):
        """Two interleaved coils, whole phase-encode rows measured, a ``[B, 1, H, W]`` ceiling."""
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(2, 4, 16, 16, generator=gen)
        measurement = torch.randn(2, 4, 16, 16, generator=gen)
        measured = torch.zeros(2, 1, 16, 16, dtype=torch.bool)
        measured[..., ::3, :] = True
        ceil = torch.rand(2, 1, 16, 16, generator=gen) + 0.2
        return x, measurement, measured, ceil

    def test_hard_dc_bins_backpropagate_finite_gradients(self):
        """PLANTED: ``inf / modulus`` put NaN on every measured coefficient's gradient,
        and every hard-DC arm with ``output_kspace_clip_ratio`` diverged at the first
        optimizer step (dispatch 8718242)."""
        from spectramr.models.diffusion.kspace_process import clamp_to_magnitude_ceiling

        x, measurement, measured, ceil = self._arm()
        x.requires_grad_(True)
        write = measured_write_ceiling(ceil, measurement, measured, "hard")
        clamp_to_magnitude_ceiling(x, write).square().sum().backward()
        assert bool(torch.isfinite(x.grad).all())

    def test_an_unbounded_coefficient_passes_through_with_its_own_gradient(self):
        from spectramr.models.diffusion.kspace_process import clamp_to_magnitude_ceiling

        x, *_ = self._arm()
        x.requires_grad_(True)
        out = clamp_to_magnitude_ceiling(x, torch.full((2, 1, 16, 16), float("inf")))
        out.square().sum().backward()
        assert torch.equal(out, x)
        assert torch.equal(x.grad, 2 * x.detach())

    def test_a_nan_ceiling_is_not_read_as_unbounded(self):
        """Only ``+inf`` exempts a coefficient; a corrupted ceiling stays visible."""
        from spectramr.models.diffusion.kspace_process import clamp_to_magnitude_ceiling

        x, *_ = self._arm()
        out = clamp_to_magnitude_ceiling(x, torch.full((2, 1, 16, 16), float("nan")))
        assert bool(torch.isnan(out).all())

    def test_a_finite_ceiling_keeps_the_unguarded_clamp_exactly(self):
        """Forward and backward match ``(ceiling / modulus).clamp(max=1)`` bit for bit."""
        from spectramr.models.diffusion.kspace_process import (
            clamp_to_magnitude_ceiling,
            paired_squared_magnitude,
        )

        x, _, _, ceil = self._arm()
        guarded = x.clone().requires_grad_(True)
        reference = x.clone().requires_grad_(True)
        out = clamp_to_magnitude_ceiling(guarded, ceil)
        modulus = torch.sqrt(paired_squared_magnitude(reference).clamp_min(1e-16))
        expected = reference * (ceil / modulus).clamp(max=1.0).repeat_interleave(2, dim=-3)
        out.square().sum().backward()
        expected.square().sum().backward()
        assert torch.equal(out, expected)
        assert torch.equal(guarded.grad, reference.grad)


class TestAdditiveStepsToTheNextScheduledLevel:
    """Bansal's update restores to the NEXT scheduled level, not ``t - 1``."""

    T = 32

    def _run(self, steps, mask_arg=True):
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        proc = KSpaceUndersamplingProcess(
            num_timesteps=self.T, base_acceleration=1.0, max_acceleration=8.0,
            center_fraction=0.08, mask_type="density_nested", mask_direction="phase",
            phase_encode_axis=-2, enforce_nested=True, train_identity_rung=False, seed=42,
        )
        target = phantom.kspace()
        mask = proc.mask_at(self.T - 1, (phantom.H, phantom.W)).reshape(1, 1, phantom.H, phantom.W)
        mask = mask.float().expand(2, 1, phantom.H, phantom.W)
        sampler = phantom.sampler(
            phantom.Oracle(target, proc), "additive", num_timesteps=self.T, sampling_steps=steps
        )
        out = sampler.sample(target * mask, mask if mask_arg else None)
        return out, target, sampler

    @pytest.mark.parametrize("steps", [4, 8])
    def test_a_strided_schedule_writes_every_coefficient(self, steps):
        """PLANTED: at floor 1, ``t - 1`` left 53 % (8 steps) to 62 % (4 steps) of k-space
        unwritten even under an oracle model."""
        out, target, sampler = self._run(steps)
        assert sampler.last_schedule[-1] == 1
        assert torch.allclose(out, target)

    def test_the_unstrided_schedule_is_unchanged(self):
        out, target, sampler = self._run(self.T)
        assert sampler.last_schedule == list(range(self.T - 1, 0, -1))
        assert torch.allclose(out, target)

    def test_no_mask_falls_back_to_the_measured_support(self):
        """PLANTED: ``x * (1.0 - None)`` raised TypeError; the freeze loops already fell back."""
        out, target, _ = self._run(8, mask_arg=False)
        assert torch.allclose(out, target)


class TestReverseLoopsReadTheFixedCascade:
    """PLANTED (#2471): every reverse loop took its reveals from ``q_sample``, whose train-mode branch
    draws the dynamic training masks, so the reconstruction changed with the module's mode."""

    @pytest.mark.parametrize(
        "mode",
        ["additive", "replace_freeze", "replace_freeze_dc", "replace_freeze_dc_t0", "reveal_refine_dc"],
    )
    def test_train_mode_reconstructs_what_eval_mode_does(self, mode):
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        outs, _ = phantom.module_mode_runs(mode)
        assert all(torch.equal(out, outs[0]) for out in outs[1:])

    def test_cascade_batch_masks_are_the_eval_draw_and_not_the_training_draw(self):
        from tests.unit.models.diffusion import _reverse_phantom as phantom

        proc = phantom.process(dynamic=True)
        x = phantom.kspace(batch=4)
        t = torch.full((4,), 4, dtype=torch.long)
        cascade = proc.cascade_batch_masks(t, (phantom.H, phantom.W), x.device)
        assert torch.equal(proc.eval().q_sample(x, t)[1], cascade)
        # Training keeps its augmentation: the dynamic draw is not the cascade.
        assert not torch.equal(proc.train().q_sample(x, t)[1], cascade)


def test_ceiling_binding_stats_counts_only_bounded_coefficients_over_the_ceiling():
    from spectramr.models.diffusion.kspace_process import ceiling_binding_stats

    x = torch.zeros(1, 2, 2, 2)  # one complex coil, 4 coefficients, real part only
    x[0, 0] = torch.tensor([[3.0, 0.5], [2.0, 0.1]])
    ceiling = torch.tensor([[[[1.0, 1.0], [float("inf"), 1.0]]]])
    frac, over = ceiling_binding_stats(x, ceiling)
    # Bounded: three coefficients; over the ceiling among them: only |3|.
    assert float(frac) == pytest.approx(1 / 3)
    assert float(over) == pytest.approx(3.0)


def test_ceiling_binding_stats_reports_no_binding_as_overshoot_one():
    from spectramr.models.diffusion.kspace_process import ceiling_binding_stats

    x = torch.full((1, 2, 4, 4), 0.1)
    frac, over = ceiling_binding_stats(x, torch.ones(1, 1, 1, 1))
    assert float(frac) == 0.0 and float(over) == 1.0
    assert frac.dim() == 0 and not frac.requires_grad


def test_the_generator_records_the_clamp_statistics_in_training_only():
    """Wiring pin: the stats are taken from the tensor about to be clamped, in training."""
    import inspect

    from spectramr.models.generators.kspace_cold_diffusion.forward_clip import clip_and_return

    src = inspect.getsource(clip_and_return)
    stats = src.index("self.last_clip_stats = ceiling_binding_stats(x_out, _ceil)")
    clamp = src.index("x_out = clamp_to_magnitude_ceiling(x_out, _ceil, 1e-8)")
    assert stats < clamp
    assert "if self.training:" in src[stats - 80 : stats]


@pytest.mark.parametrize("mode", ["replace_freeze_dc", "additive_normalized", "support_ordered_dc"])
def test_a_noise_only_slice_runs_the_decay_bounded_loop_to_the_end(mode):
    """A slice no envelope can be fitted to finishes its loop and is counted, so it
    no longer drops the validation batch it shares with a fitted slice."""
    from tests.unit.models.diffusion import _reverse_phantom as P

    proc = P.process(8.0)
    target = P.kspace()
    mask = P.mask(proc)
    noise = 1e-3 * torch.randn(target[1:].shape, generator=torch.Generator().manual_seed(5))
    target = torch.cat([target[:1], noise])
    extra = {"support_radius": 2} if mode == "support_ordered_dc" else {}
    sampler = P.sampler(P.Oracle(target, proc), mode, decay_envelope="per_sample", **extra)
    out = sampler.sample(target * mask, mask, start_timestep=P.HEAD)
    assert bool(torch.isfinite(out).all())
    assert sampler.reverse_stats["decay_unfitted"] == 1


class TestDynamicMaskHostReads:
    """The dynamic-mask loop must not read the batch back to the host per sample (#1241).

    Each ``.item()`` or scalar cast on a CUDA tensor drains the queue. The accelerators
    take host ints, so one transfer per call is the floor; the shape guarded here is a
    read inside this module that scales with the batch. Family internals in
    ``sampling.py`` are out of this test's scope.
    """

    _SCALAR_READS = ("item", "__int__", "__float__", "__bool__", "__index__")
    _OWN_FILES = ("kspace_process.py", "acquired_line_budget.py")

    @staticmethod
    def _process():
        return KSpaceUndersamplingProcess(
            num_timesteps=6,
            max_acceleration=32.0,
            base_acceleration=1.0,
            center_fraction=0.08,
            min_center_fraction=0.02,
            mask_type="density_nested",
            seed=42,
            schedule_type="step",
            schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]},
            mask_direction="phase",
            phase_encode_axis=-1,
            enable_dynamic_mask=True,
            enforce_nested=True,
        ).train()

    @staticmethod
    def _batch(b: int, partial: bool) -> torch.Tensor:
        x = torch.randn(b, 2, 16, 64)
        if partial:
            x[..., :4] = 0
            x[..., -4:] = 0
        return x

    def _patch(self, monkeypatch, record) -> None:
        """Route every scalar read and ``tolist`` through ``record(name, caller_file)``."""
        import sys

        for name in (*self._SCALAR_READS, "tolist"):
            original = getattr(torch.Tensor, name)

            def read(tensor, *args, _name=name, _original=original, **kwargs):
                record(_name, sys._getframe(1).f_code.co_filename)
                return _original(tensor, *args, **kwargs)

            monkeypatch.setattr(torch.Tensor, name, read)

    @pytest.mark.parametrize("partial", [False, True])
    def test_no_scalar_read_in_the_loop(self, monkeypatch, partial) -> None:
        """Red on the per-sample loop: ``int(timesteps[i].item())`` raises here."""
        process = self._process()
        x = self._batch(4, partial)
        t = torch.tensor([1, 2, 3, 5])
        process.q_sample(x, t)  # the first-batch gates read the host once, outside the loop

        def record(name: str, caller: str) -> None:
            if name in self._SCALAR_READS and caller.endswith(self._OWN_FILES):
                raise AssertionError(f"per-sample host read {name} in {caller}")

        self._patch(monkeypatch, record)
        _, masks = process.q_sample(x, t)
        assert masks.shape == (4, 1, 16, 64)

    @pytest.mark.parametrize("partial", [False, True])
    def test_host_transfers_do_not_scale_with_the_batch(self, monkeypatch, partial) -> None:
        def transfers(b: int) -> int:
            process = self._process()
            x = self._batch(b, partial)
            t = torch.arange(1, b + 1) % 6
            process.q_sample(x, t)
            calls: list[str] = []

            def record(name: str, caller: str) -> None:
                if caller.endswith(self._OWN_FILES):
                    calls.append(name)

            with monkeypatch.context() as m:
                self._patch(m, record)
                process.q_sample(x, t)
            return len(calls)

        assert transfers(1) == transfers(4)


class _MixingStub(_CountingStub):
    """Like ``_CountingStub`` but every bin also sees the plane mean, so lines interact."""

    def forward(self, x, t, **_kw):
        return super().forward(x, t) + 0.05 * x.mean(dim=(-2, -1), keepdim=True)


class TestReverseDcUnconstrained:
    """``reverse_dc='unconstrained'`` stops the per-step measured-line DC of ``replace_freeze_dc``."""

    @staticmethod
    def _freeze_dc(reverse_dc: str, integrity_check: str = "off"):
        from spectramr.models.diffusion.kspace_process import (
            KSpaceUndersamplingProcess,
        )

        process = KSpaceUndersamplingProcess(
            num_timesteps=28,
            max_acceleration=32.0,
            base_acceleration=2.0,
            center_fraction=0.08,
            min_center_fraction=0.02,
            mask_type="equispaced",
            seed=42,
            schedule_type="step",
            schedule_kwargs={"acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]},
        )
        process.eval()
        sampler = sampler_over(
            _MixingStub(process).eval(),
            num_timesteps=28,
            dc_method="hard",
            sampling_steps=6,
            reverse_mode="replace_freeze_dc",
            reverse_clip_ratio=50.0,
            integrity_check=integrity_check,
            reverse_dc=reverse_dc,
            kspace_log_scaled=False,
        )
        return sampler, process

    def test_the_control_drifts_on_measured_lines_and_the_trajectory_follows(self):
        pinned, process = self._freeze_dc("per_step")
        free, _ = self._freeze_dc("unconstrained")
        measurement, mask = _r2_measurement(process)
        observed = mask > 0
        out_pinned = pinned.sample(measurement, mask)
        out_free = free.sample(measurement, mask)
        assert torch.equal(out_pinned[observed], measurement[observed])
        assert not torch.allclose(out_free[observed], measurement[observed])
        # The model's later inputs differ, so the lines it reveals differ too.
        assert not torch.allclose(out_pinned[~observed], out_free[~observed])
        assert free.last_skipped_steps == 0

    def test_the_integrity_check_does_not_demand_a_pin_the_control_dropped(self):
        sampler, process = self._freeze_dc("unconstrained", integrity_check="raise")
        measurement, mask = _r2_measurement(process)
        sampler.sample(measurement, mask)

    @pytest.mark.parametrize("mode", ["additive", "replace_freeze"])
    def test_loops_where_it_would_not_change_the_trajectory_refuse_it(self, mode):

        with pytest.raises(ValueError, match="reverse_dc='unconstrained'"):
            sampler_over(
                _CountingStub(None),
                num_timesteps=28,
                reverse_mode=mode,
                reverse_dc="unconstrained",
                kspace_log_scaled=False,
            )


class TestSamplerAppliesTheLayerOffSupportAsTrainingDoes:
    """The learned DC layer writes off the measured support under Wiener gain.

    Training applies the full layer output, so unmeasured bins hold ``alpha * k``
    (``WienerGainDataConsistency``). The sampler used to keep only the observed
    support of that output and the raw ``k`` elsewhere, so the trajectory was
    supervised on ``alpha * k`` but sampled ``k``. Under every other layer the
    off-support output equals its input bit-for-bit, so only Wiener moves.
    """

    class _FixedField(torch.nn.Module):
        def __init__(self, field):
            super().__init__()
            from spectramr.infrastructure.physics.wiener_gain_dc import (
                WienerGainDataConsistency,
            )

            self.field = field
            self.dc_layer = WienerGainDataConsistency(
                log_scaled=False, beta=0.5, learnable_beta=False
            )

        def forward(self, x, t, **_kw):
            return self.field.expand_as(x).clone()

    @staticmethod
    def _sample(dc_method: str):
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        torch.manual_seed(0)
        process = KSpaceUndersamplingProcess(
            num_timesteps=8,
            max_acceleration=4.0,
            base_acceleration=1.0,
            mask_type="variable_density",
            seed=42,
            train_identity_rung=True,
            device="cpu",
        )
        field = torch.randn(1, 2, 32, 32)
        model = TestSamplerAppliesTheLayerOffSupportAsTrainingDoes._FixedField(field)
        sampler = sampler_over(
            model=model,
            num_timesteps=8,
            max_acceleration=4.0,
            dc_method=dc_method,
            reverse_mode="replace_freeze_dc",
            reverse_clip_ratio=1e6,
            sampling_steps=4,
            kspace_log_scaled=False,
        )
        x = torch.randn(1, 2, 32, 32)
        _, mask = process.q_sample(x, torch.full((1,), 6, dtype=torch.long))
        measurement = 1.5 * field * mask
        out = sampler.sample(measurement, mask, start_timestep=6)
        return out, field, mask, model.dc_layer

    def test_wiener_unmeasured_bins_hold_alpha_times_the_prediction(self):
        out, field, mask, layer = self._sample("wiener_gain")
        unmeasured = mask.expand_as(out) == 0
        gain = float(layer._last_gain)
        assert gain != pytest.approx(1.0)
        torch.testing.assert_close(
            out[unmeasured], gain * field.expand_as(out)[unmeasured], rtol=1e-5, atol=1e-5
        )

    def test_hard_dc_unmeasured_bins_are_the_raw_prediction(self):
        out, field, mask, _ = self._sample("hard")
        unmeasured = mask.expand_as(out) == 0
        assert torch.equal(out[unmeasured], field.expand_as(out)[unmeasured])


class TestCommittedNoiseLevelReachesTheReverseDC:
    """``noise_sigma_source: committed`` end to end: generator.sample -> sampler -> Wiener dc_layer."""

    @staticmethod
    def _generator():
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_res_blocks=1,
            backbone={"type": "complex_unet"},
            attention_type="none",
            timesteps=8,
            sampling_steps=4,
            dc_method="wiener_gain",
            dc_noise_sigma_source="committed",
            reverse_sampling_mode="replace_freeze_dc",
            kspace_log_scaled=False,
            force_pure_kspace=True,
            condition_with_smaps=False,
            acceleration_type="equispaced",
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
        )

    @staticmethod
    def _measurement():
        torch.manual_seed(3)
        measurement = torch.randn(2, 2, 32, 32)
        mask = torch.zeros(2, 1, 32, 32)
        mask[:, :, :, 10:20] = 1.0
        return measurement, mask

    def test_the_layer_weighs_against_the_handed_sigma(self) -> None:
        gen = self._generator()
        measurement, mask = self._measurement()
        sigma = torch.tensor([0.2, 0.4])
        out = gen.sample(measurement, mask=mask, inference_timesteps=4, measurement_noise_sigma=sigma)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(gen.dc_layer._last_sigma2, (sigma**2).mean())

    def test_sampling_without_sigma_raises(self) -> None:
        """PLANTED: the reverse DC would otherwise use the rim estimate silently."""
        gen = self._generator()
        measurement, mask = self._measurement()
        with pytest.raises(ValueError, match="no measurement_noise_sigma"):
            gen.sample(measurement, mask=mask, inference_timesteps=4)


def test_band_local_ceiling_running_min_matches_band_loop() -> None:
    """The cummin running minimum must equal the per-band loop it replaced, including empty bands."""
    from spectramr.models.diffusion import kspace_process as kp

    gen = torch.Generator().manual_seed(0)
    measurement = torch.randn(2, 8, 32, 32, generator=gen) * torch.rand(2, 8, 32, 32, generator=gen)
    measurement = measurement * (torch.rand(2, 8, 32, 32, generator=gen) > 0.6)
    got = kp.band_local_magnitude_ceiling(measurement, 1.3, log_scaled=True)

    mag = kp.paired_magnitude(measurement * (measurement != 0))
    h, w = mag.shape[-2], mag.shape[-1]
    band = kp.magnitude_ceiling._radial_band_partition(h, w, 16, 1e-8, mag.device)
    per_pixel = mag.amax(dim=1, keepdim=True)
    flat = per_pixel.flatten(2)
    observed = flat * (flat > 1e-8)
    index = band.flatten().view(1, 1, -1).expand(flat.shape[0], 1, -1)
    ceilings = flat.new_zeros((flat.shape[0], 1, 16)).scatter_reduce(
        dim=-1, index=index, src=observed, reduce="amax", include_self=True
    )
    running = ceilings[..., 0].clone()
    for b in range(16):
        current = ceilings[..., b]
        running = torch.where(current > 1e-8, torch.minimum(running, current), running)
        ceilings[..., b] = running
    expected = kp.apply_ceiling_ratio(
        ceilings[..., band.flatten()].reshape(flat.shape[0], 1, h, w), 1.3, True
    ).clamp_min(1e-8)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_the_guaranteed_core_plane_is_the_accelerators_core_on_the_line_axis() -> None:
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    process = KSpaceUndersamplingProcess(
        num_timesteps=8,
        max_acceleration=4.0,
        mask_type="density_nested",
        center_fraction=0.25,
        mask_direction="phase",
        phase_encode_axis=-1,
    )
    plane = process.guaranteed_core_plane((16, 16), torch.device("cpu"))
    lines = process.mask_generator._get_accelerator("density_nested").accelerator.guaranteed_core_lines(
        16, 16, torch.device("cpu")
    )
    assert plane.shape == (1, 1, 16, 16)
    assert torch.equal(plane[0, 0, 0] > 0, lines)
    assert bool((plane[0, 0] == plane[0, 0, :1]).all())  # constant along the readout rows


def test_a_point_mask_has_no_guaranteed_core_plane() -> None:
    """PLANTED: density_nested without mask_direction builds a 2-D point mask."""
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    process = KSpaceUndersamplingProcess(num_timesteps=8, max_acceleration=4.0, mask_type="density_nested")
    with pytest.raises(ValueError, match="mask_direction"):
        process.guaranteed_core_plane((16, 16), torch.device("cpu"))


@pytest.mark.parametrize(
    ("family", "direction"), [("density_nested", "phase"), ("random", None)]
)
def test_the_guaranteed_core_plane_is_kept_by_every_rung_and_built_once(family, direction):
    """Line core for a line family, the declared 2-D disc for ``random``; cached per shape."""
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
        resolve_undersampling_kwargs,
    )

    ladder = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    arm = {
        "acceleration_type": family,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": ladder,
        "mask_direction": direction,
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": True,
    }
    kwargs = resolve_undersampling_kwargs(arm, phase_encode_axis=-1)
    process = KSpaceUndersamplingProcess(num_timesteps=len(ladder), **kwargs)
    core = process.guaranteed_core_plane((64, 64), torch.device("cpu"))
    assert core.shape == (1, 1, 64, 64) and core.sum() > 0
    for t in range(len(ladder)):
        assert bool((process.mask_at(t, (64, 64)).reshape(64, 64) > 0)[core[0, 0] > 0].all())
    assert process.guaranteed_core_plane((64, 64), torch.device("cpu")) is core


# ---------------------------------------------------------------------------
# Batched dynamic-mask budget: bit-identical to a per-sample loop over the same seeds
# ---------------------------------------------------------------------------

#: The C0/C5 ladder shape: 35 rungs, geometric from R=1 to R=32.
_LADDER_35 = [32.0 ** (i / 34) for i in range(35)]


def _process_35(axis: int = -1):
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
        resolve_undersampling_kwargs,
    )

    arm = {
        "acceleration_type": "density_nested",
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": _LADDER_35,
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": True,
        "enable_dynamic_mask": True,
    }
    kwargs = resolve_undersampling_kwargs(arm, phase_encode_axis=axis)
    return KSpaceUndersamplingProcess(num_timesteps=35, **kwargs)


def _frozen_dynamic_lines(draw, acquired, core, seed, budget):
    """``acquired_line_budget.dynamic_lines`` for one sample, at its rung budget."""
    n = draw.shape[-1]
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shuffle = torch.randperm(n, generator=generator).to(draw.device)
    priority = core.long() * (4 * n) + draw.long() * (2 * n) + shuffle
    order = torch.argsort(priority, descending=True)
    ranked = acquired[order]
    take = ranked & (torch.cumsum(ranked.long(), dim=0) <= budget)
    return torch.zeros_like(acquired).scatter(0, order, take)


def _frozen_generate_dynamic(p, batch_size, timesteps, image_shape, device, acquired, seeds):
    """A per-sample loop: one-item ``timestep_masks`` draws + ``_budget_dynamic_draws`` by hand."""
    from spectramr.infrastructure.physics.sampling.native_spec import masks, native_spec
    from spectramr.models.diffusion.acquired_line_budget import lines_to_plane

    def budget_draw(draw, acq, seed, t):
        key = (int(image_shape[0]), int(image_shape[1]))
        ranking = p._line_ranking(key)
        p._check_core_fits(ranking, acq[None], key)
        across = -2 if p.line_dim == -1 else -1
        drawn = (draw[0] > 0).any(dim=across).to(acq.device)
        table = masks.acquired_budget(ranking.kept, acq.sum()[None], ranking.num_lines, strict=True)
        core = p._budget_core_on(ranking, key, acq.device)
        lines = _frozen_dynamic_lines(drawn, acq, core, seed, table[0, t])
        return lines_to_plane(lines[None], key, p.line_dim)[0].to(draw.device, draw.dtype)

    spec = native_spec(p.mask_generator._get_accelerator(p.mask_type).accelerator)
    row = timesteps.detach().reshape(-1)[:batch_size].long()
    if acquired is not None and p.line_dim is not None:
        partial = ~acquired.all(dim=-1).to(row.device)
        steps, flags = torch.stack([row, partial.long()]).cpu().tolist()
    else:
        steps, flags = row.cpu().tolist(), [0] * batch_size
    drawn = []
    for i in range(batch_size):
        mask = masks.timestep_masks(
            spec.family, spec.params, spec.schedule, [steps[i]], seed=int(p.seed),
            indices=[seeds[i]], shape=image_shape, dtype=torch.bool,
        )[0]  # fmt: skip
        drawn.append(budget_draw(mask, acquired[i], seeds[i], steps[i]) if flags[i] else mask)
    return torch.stack(drawn, dim=0).to(device)


def _m4raw_support(n: int, acquired: int) -> torch.Tensor:
    lo = (n - acquired) // 2 - 2
    s = torch.zeros(n, dtype=torch.bool)
    s[lo : lo + acquired] = True
    return s


_SUPPORTS = {
    "195": lambda b: _m4raw_support(256, 195).expand(b, -1).clone(),
    "198": lambda b: _m4raw_support(256, 198).expand(b, -1).clone(),
    "mixed": lambda b: torch.stack(
        [torch.ones(256, dtype=torch.bool), _m4raw_support(256, 195), _m4raw_support(256, 198),
         torch.ones(256, dtype=torch.bool)][:b]
    ),
    "full": lambda b: torch.ones(b, 256, dtype=torch.bool),
    "none": lambda b: None,
}


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("support", sorted(_SUPPORTS))
def test_batched_dynamic_masks_are_bit_identical_to_the_per_sample_loop(batch, support) -> None:
    """Every rung 0..34: same masks, and the global RNG is never read (keyed seeds, U6)."""
    shape, device = (16, 256), torch.device("cpu")
    old_p, new_p = _process_35(), _process_35()
    acquired = _SUPPORTS[support](batch)
    for start in range(0, 35, batch):
        steps = torch.tensor([(start + k) % 35 for k in range(batch)])
        seeds = old_p._dynamic_seeds(batch, start)
        old = _frozen_generate_dynamic(old_p, batch, steps, shape, device, acquired, seeds)
        torch.manual_seed(1000 + start)
        state = torch.get_rng_state()
        new = new_p._generate_batch_masks_dynamic(batch, steps, shape, device, acquired, step=start)
        assert torch.equal(new, old), f"rung batch {steps.tolist()} differs"
        assert old.dtype == new.dtype
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("batch", [1, 4])
def test_eval_mode_reads_the_cascade_not_the_dynamic_draw(batch) -> None:
    """Eval (cascade) masks over 195 lines: unchanged path, independent of the RNG state."""
    p = _process_35().eval()
    acquired = _SUPPORTS["195"](batch)
    x = torch.randn(batch, 2, 16, 256) * acquired[:, None, None, :]
    for start in range(0, 35, batch):
        steps = torch.tensor([(start + k) % 35 for k in range(batch)])
        torch.manual_seed(start)
        _, masks = p.q_sample(x, steps)
        expected = p.cascade_batch_masks(steps, (16, 256), torch.device("cpu"), acquired=acquired)
        assert torch.equal(masks, expected)


def test_a_core_on_a_never_acquired_line_still_raises_in_a_mixed_batch() -> None:
    p = _process_35()
    bad = torch.ones(256, dtype=torch.bool)
    bad[126:130] = False  # punches the ACS core
    acquired = torch.stack([torch.ones(256, dtype=torch.bool), bad])
    with pytest.raises(ValueError, match="ACS core"):
        p._generate_batch_masks_dynamic(2, torch.tensor([34, 34]), (16, 256), torch.device("cpu"), acquired)


class TestUndeclaredDensityPower:
    """Owner decision 2026-11-20: an arm declares the density_power it runs.

    The resolver still applies 1.6 to an undeclared block (trained runs rebuild from a
    declared block that predates the decision) but says so; the audit refuses it.
    """

    def test_an_undeclared_block_runs_the_stated_value_and_warns(self, caplog):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            UNDECLARED_DENSITY_POWER,
            resolve_undersampling_kwargs,
        )

        with caplog.at_level("WARNING", logger="spectramr.models.diffusion.kspace_process"):
            resolved = resolve_undersampling_kwargs(AccelerationConfigSchema(), {})
        assert resolved["schedule_kwargs"]["density_power"] == UNDECLARED_DENSITY_POWER == 1.6
        assert any(
            "Declare `density_power: 1.6` under `undersampling:`" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.parametrize(
        ("block", "overrides"),
        [
            ({"density_power": 1.6}, {}),
            ({}, {"schedule_kwargs": {"density_power": 1.6}}),
        ],
    )
    def test_a_declared_block_is_silent(self, caplog, block, overrides):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
            undeclared_density_power,
        )

        cfg = AccelerationConfigSchema(**block)
        assert undeclared_density_power(cfg, overrides) is None
        with caplog.at_level("WARNING", logger="spectramr.models.diffusion.kspace_process"):
            resolved = resolve_undersampling_kwargs(cfg, overrides)
        assert resolved["schedule_kwargs"]["density_power"] == 1.6
        assert not any("density_power is not declared" in r.getMessage() for r in caplog.records)

    def test_a_dump_cannot_declare_it(self):
        """A model_dump carries the 2.0 default whether or not it was declared."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import undeclared_density_power

        dumped = AccelerationConfigSchema(density_power=1.6).model_dump()
        message = undeclared_density_power(dumped, None, block_path="training.scoring_ladder.undersampling")
        assert message is not None and "under `training.scoring_ladder.undersampling:`" in message

    @pytest.mark.parametrize(
        ("block", "overrides"),
        [
            ({"acceleration_type": "random"}, {}),
            ({}, {"acceleration_type": "spiral"}),
        ],
    )
    def test_a_family_that_does_not_read_it_is_silent_and_unchanged(self, caplog, block, overrides):
        """The family is resolved as ``mask_type`` is; the inert 1.6 still reaches the kwargs."""
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
            undeclared_density_power,
        )

        cfg = AccelerationConfigSchema(**block)
        assert undeclared_density_power(cfg, overrides) is None
        with caplog.at_level("WARNING", logger="spectramr.models.diffusion.kspace_process"):
            resolved = resolve_undersampling_kwargs(cfg, overrides)
        assert resolved["schedule_kwargs"]["density_power"] == 1.6
        assert not any("density_power is not declared" in r.getMessage() for r in caplog.records)


class TestInertDensityPower:
    """A ``density_power`` declared on a family that does not read it is named as inert."""

    @pytest.mark.parametrize(
        ("block", "overrides"),
        [
            ({"acceleration_type": "random", "density_power": 1.6}, {}),
            ({"acceleration_type": "radial"}, {"schedule_kwargs": {"density_power": 1.6}}),
        ],
    )
    def test_a_declaration_on_a_non_reader_is_inert(self, block, overrides):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import inert_density_power

        message = inert_density_power(AccelerationConfigSchema(**block), overrides)
        assert message is not None and "does not read it" in message

    @pytest.mark.parametrize(
        "block",
        [
            {"acceleration_type": "density_nested", "density_power": 1.6},
            {"acceleration_type": "random"},
        ],
    )
    def test_a_reader_or_an_absent_declaration_is_not(self, block):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import inert_density_power

        assert inert_density_power(AccelerationConfigSchema(**block), {}) is None


# resolve_sampling_field: the one rule every sampling fact resolves by (Bend C4)
@pytest.mark.parametrize(
    ("block", "kwargs", "schema_value", "default", "built"),
    [
        ("random", None, "random", "variable_density", "random"),
        (None, "random", "variable_density", "variable_density", "random"),
        ("random", "random", "random", "variable_density", "random"),
        (None, None, "density_nested", "variable_density", "density_nested"),
        (None, None, None, "variable_density", "variable_density"),
        (None, None, None, None, None),
        (0, None, 0, 42, 0),
    ],
)
def test_one_declaration_builds_and_none_takes_the_default(
    block, kwargs, schema_value, default, built
) -> None:
    from spectramr.models.diffusion.kspace_process import resolve_sampling_field

    assert resolve_sampling_field(block, kwargs, schema_value, default, conflict="x") == built


def test_two_disagreeing_declarations_refuse_with_both_values() -> None:
    from spectramr.models.diffusion.kspace_process import resolve_sampling_field

    with pytest.raises(ValueError, match="'random' vs 'radial'"):
        resolve_sampling_field("random", "radial", "random", None, conflict="{block!r} vs {kwargs!r}")


def test_sampling_surfaces_read_declared_from_fields_set_and_from_key_presence() -> None:
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema
    from spectramr.models.diffusion.kspace_process import SamplingSurfaces

    bare = SamplingSurfaces.read(AccelerationConfigSchema(), {"acceleration_type": "random"})
    assert bare.of("mask_type") == (None, "random", "variable_density")
    mapping = SamplingSurfaces.read({"acceleration_type": "radial"}, None)
    assert mapping.of("mask_type") == ("radial", None, "radial")


def test_the_kwargs_surface_holds_only_the_sampling_keys_it_reads() -> None:
    """The generator side is read by name; a key outside the table never reaches a fact."""
    from spectramr.models.diffusion.kspace_process import (
        SAMPLING_KWARG_KEYS,
        SamplingSurfaces,
        sampling_kwargs,
    )

    kw = {"acceleration_type": "random", "seed": 0, "phase_encode_axis": -1, "depth": 4}
    assert sampling_kwargs(kw) == {"acceleration_type": "random", "seed": 0, "phase_encode_axis": -1}
    assert sampling_kwargs(None) == {}
    assert {"schedule_kwargs", "phase_encode_axis", "acceleration_type", "seed"} <= set(SAMPLING_KWARG_KEYS)
    read = SamplingSurfaces.read({"acceleration_type": "random"}, kw)
    assert read.resolve("seed") == 0 and read.kwargs.get("phase_encode_axis") == -1


class TestReverseDispatchDecisions:
    """The pure decisions the reverse loops call (proven in execute/reverse_dispatch)."""

    def test_every_mode_runs_its_own_loop_unfrozen(self) -> None:
        from spectramr.models.diffusion.kspace_process.reverse_dispatch import (
            _REVERSE_LOOPS,
            reverse_loop_key,
        )

        assert {m: reverse_loop_key(m, False) for m in VALID_REVERSE_MODES} == {
            m: m for m in _REVERSE_LOOPS
        }

    def test_a_frozen_call_runs_the_frozen_loop_only_for_a_freezable_mode(self) -> None:
        from spectramr.models.diffusion.kspace_process import reverse_loop_key
        from spectramr.models.diffusion.reverse_freeze import FREEZABLE_REVERSE_MODES

        for mode in FREEZABLE_REVERSE_MODES:
            assert reverse_loop_key(mode, True) == "replace_freeze_dc"
        with pytest.raises(ValueError, match="cannot freeze"):
            reverse_loop_key("single_call_dc", True)
        with pytest.raises(ValueError, match="no reverse loop"):
            reverse_loop_key("replace_freeze_dc_t1", False)

    @pytest.mark.parametrize(
        ("dc", "reverse_dc", "reveals", "overwrite", "inert"),
        [
            ("hard", "per_step", False, False, True),
            ("hard", "per_step", True, False, False),
            ("hard", "per_step", False, True, False),
            ("hard", "unconstrained", False, False, False),
            ("soft", "per_step", False, False, False),
        ],
    )
    def test_only_a_provably_inert_step_is_skipped(self, dc, reverse_dc, reveals, overwrite, inert):
        from spectramr.models.diffusion.kspace_process import step_is_inert

        assert step_is_inert(dc, reverse_dc, reveals, overwrite) is inert

    def test_the_terminal_rewrite_is_the_t0_modes_last_unfrozen_call(self) -> None:
        from spectramr.models.diffusion.kspace_process import terminal_overwrite

        assert terminal_overwrite("replace_freeze_dc_t0", False, True)
        assert not terminal_overwrite("replace_freeze_dc_t0", True, True)
        assert not terminal_overwrite("replace_freeze_dc_t0", False, False)
        assert not terminal_overwrite("replace_freeze_dc", False, True)

    def test_an_unknown_dc_writer_has_no_measured_ceiling(self) -> None:
        from spectramr.models.diffusion.kspace_process import measured_bin_bound

        assert measured_bin_bound("hard") == "unbounded"
        assert measured_bin_bound("whitened_guard") == "unbounded"
        assert measured_bin_bound("soft") == "max_ceil_measured"
        assert measured_bin_bound("unconstrained") == "max_ceil_measured"
        for writer in ("none", "wiener"):
            with pytest.raises(ValueError, match="no measured-bin ceiling"):
                measured_bin_bound(writer)


@pytest.mark.parametrize("name", ["prepare_generation_kwargs", "apply_data_consistency"])
def test_uncalled_process_helpers_stay_deleted(name: str) -> None:
    # Production DC runs through infrastructure/physics/data_consistency, not the process.
    assert not hasattr(KSpaceUndersamplingProcess, name)


class TestFamilyKnobs:
    """pattern_path / pf_fraction / sigma_scaling reach the accelerator or raise."""

    @staticmethod
    def _resolve(**block):
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

        return resolve_undersampling_kwargs(AccelerationConfigSchema(**block), {})

    def test_declared_knob_is_forwarded_through_schedule_kwargs(self):
        kwargs = self._resolve(
            acceleration_type="partial_fourier", max_acceleration=2.0, pf_fraction=0.6
        )
        assert kwargs["schedule_kwargs"]["pf_fraction"] == 0.6

    def test_knob_the_family_does_not_read_raises(self):
        with pytest.raises(ValueError, match="does not read it"):
            self._resolve(acceleration_type="variable_density", sigma_scaling=0.3)

    def test_learned_pattern_without_a_path_raises(self):
        with pytest.raises(ValueError, match=r"requires undersampling\.pattern_path"):
            self._resolve(acceleration_type="learned_pattern")

    def test_partial_fourier_above_its_limit_is_refused_by_name(self):
        with pytest.raises(ValueError, match="supports at most R=2"):
            self._resolve(acceleration_type="partial_fourier", max_acceleration=8.0)


class TestDynamicMaskStepIsSyncFree:
    """The per-step dynamic draw reads no device value back (non-negotiable 9)."""

    @staticmethod
    def _process():
        from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

        return KSpaceUndersamplingProcess(
            num_timesteps=8, max_acceleration=8.0, base_acceleration=2.0, center_fraction=0.08,
            mask_type="random_cartesian", seed=3, mask_direction="phase", phase_encode_axis=-1,
            enable_dynamic_mask=True, enforce_nested=True,
        )  # fmt: skip

    def test_seeds_stay_a_host_tensor_and_repeat_per_step(self):
        p = self._process()
        a = p._dynamic_seeds(4, 5)
        assert a.device.type == "cpu" and a.dtype == torch.int64
        assert torch.equal(a, p._dynamic_seeds(4, 5)) and not torch.equal(a, p._dynamic_seeds(4, 6))

    def test_ranks_that_share_a_sample_draw_the_same_masks(self, monkeypatch):
        """PLANTED: keyed by global rank, a tensor-split model's peers mask one sample differently."""
        from spectramr.core import parallel_groups as groups

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

        def seeds(global_rank: int, dp_rank: int):
            monkeypatch.setattr(torch.distributed, "get_rank", lambda *_: global_rank)
            layout = groups.DPLayout(dp_rank, 2, None, 0, True, ("dp", "tp"), (2, 2))
            monkeypatch.setattr(groups, "_ACTIVE", layout)
            return self._process()._dynamic_seeds(4, 5)

        assert torch.equal(seeds(0, 0), seeds(1, 0))
        assert not torch.equal(seeds(0, 0), seeds(2, 1))

    def test_the_nesting_warning_table_is_built_once_not_per_step(self, monkeypatch):
        from spectramr.infrastructure.physics.sampling.accelerators import cold_diffusion

        built = []
        real = cold_diffusion.build_cascade
        monkeypatch.setattr(
            cold_diffusion, "build_cascade", lambda *a, **k: built.append(1) or real(*a, **k)
        )
        p = self._process()
        for _ in range(4):
            p.mask_generator.generate_batch_masks(
                2, torch.randint(0, 8, (2,)), (32, 32), pattern="random_cartesian"
            )
        assert len(built) == 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_a_cuda_step_runs_under_sync_debug_error(self):
        device = torch.device("cuda")
        p = self._process()
        p.mask_generator.device = device
        timesteps = torch.randint(0, 8, (4,), device=device)
        p._generate_batch_masks_dynamic(4, timesteps, (64, 64), device, step=0)  # warm
        torch.cuda.set_sync_debug_mode("error")
        try:
            p._generate_batch_masks_dynamic(4, timesteps, (64, 64), device, step=1)
        finally:
            torch.cuda.set_sync_debug_mode("default")
