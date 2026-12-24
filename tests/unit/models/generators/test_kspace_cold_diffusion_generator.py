from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch
import torch.nn as nn

from spectramr.infrastructure.physics.dc_plan import DCPlan
from spectramr.models.blocks.kspace_geometry_encoding import KSPACE_GEOMETRY_CHANNELS
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    KSpaceColdDiffusionGenerator,
)
from tests.unit.models.generators._node_support import to_node
from tests.utils.optional_backends import requires_cuda_for_mamba

#: Real channels the v2 geometry planes add to every non-exempt backbone input.
_GEOMETRY_WIDTH = 2 * KSPACE_GEOMETRY_CHANNELS


def _measurement_kwargs(x: torch.Tensor) -> dict:
    """The measurement kwargs a real training forward always supplies.

    ``dc_method`` defaults to ``'hard'``, so a bare ``model(x, timesteps=...)``
    in train mode builds a DC layer and an output magnitude bound and then runs
    NEITHER, because both are gated on ``kspace_measured``. These tests passed
    that way for as long as the skip was silent — the mock-fed shape assertions
    hold whether or not the physics fires, so they never noticed. The generator
    now raises instead, and supplying the measurement is the faithful fix:
    production always does (``_build_generator_kwargs``), and it makes these
    exercise the path that actually runs.
    """
    mask = torch.zeros(x.shape[0], 1, *x.shape[2:])
    mask[..., ::2] = 1.0
    return {"kspace_measured": x * mask, "mask": mask}


def test_generator_dc_methods_sourced_from_physics_ssot():
    """The generator validates ``dc_method`` against the single physics SSOT
    frozenset, not a private literal copy (canonical-homes / SSOT). This keeps
    the model-internal DC builder and the reverse-diffusion sampler in lockstep
    (the 2026-07-05 ``dc_method='adaptive'`` divergence)."""
    from spectramr.infrastructure.physics import data_consistency as dc
    from spectramr.infrastructure.physics import dc_plan

    assert dc_plan.VALID_DC_METHODS is dc.VALID_DC_METHODS


def test_generator_builds_noise_adaptive_dc_layer():
    """``dc_method='noise_adaptive'`` builds the Wiener NoiseAdaptiveDataConsistency
    layer (``dc_weight`` forwarded as the trust temperature β), and its trust
    telemetry is surfaced under ``noise_adaptive_trust/*`` tags."""
    from spectramr.infrastructure.physics.data_consistency import (
        NoiseAdaptiveDataConsistency,
    )

    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=16,
        num_layers=2,
        attention_type="none",
        dc_method="noise_adaptive",
        dc_weight=0.5,
        kspace_log_scaled=True,
    )
    assert isinstance(model.dc_layer, NoiseAdaptiveDataConsistency)
    assert float(model.dc_layer.beta) == pytest.approx(0.5)
    assert model.dc_layer.log_scaled is True
    assert set(model.get_kan_trust_map_telemetry()) == {
        "noise_adaptive_trust/center",
        "noise_adaptive_trust/periphery",
        "noise_adaptive_trust/mean",
        "noise_adaptive_trust/std",
    }


def test_generator_builds_wiener_gain_dc_layer():
    """``dc_method='wiener_gain'`` builds the gain-fitted Wiener layer in the arm's
    declared k-space domain, forwards ``dc_weight`` as beta, and surfaces the gain."""
    from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=16,
        num_layers=2,
        attention_type="none",
        dc_method="wiener_gain",
        dc_weight=0.5,
        kspace_log_scaled=True,
    )
    assert isinstance(model.dc_layer, WienerGainDataConsistency)
    assert model.dc_layer.log_scaled is True
    assert float(model.dc_layer.beta) == pytest.approx(0.5)
    assert "wiener_gain/alpha" in model.get_kan_trust_map_telemetry()


def test_generator_builds_and_fires_the_whitened_guard():
    """``dc_method='whitened_guard'`` builds the guard, its forward DC call clamps, and
    the bind fraction reaches the telemetry the training loop reads."""
    from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency

    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="whitened_guard",
        dc_guard_radius=3.0,
        dc_noise_sigma_source="committed",
        kspace_log_scaled=False,
    )
    assert isinstance(model.dc_layer, WhitenedGuardDataConsistency)
    assert model.dc_layer.guard_radius == 3.0
    measured = torch.zeros(1, 8, 16, 16)
    with torch.no_grad():
        model(
            torch.randn(1, 8, 16, 16),
            timesteps=torch.zeros(1, dtype=torch.long),
            kspace_measured=measured,
            mask=torch.ones(1, 1, 16, 16),
            measurement_noise_sigma=torch.full((1,), 1e-6),
        )
    bound = model.get_kan_trust_map_telemetry()["whitened_guard/bind_fraction"]
    assert float(bound) > 0.5  # an untrained net sits far outside a 3e-6 disc around zero


def test_wiener_gain_refuses_an_undeclared_kspace_domain():
    """The blend is defined on linear k-space, so the compression flag is required."""
    with pytest.raises(ValueError, match="kspace_log_scaled"):
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="none",
            dc_method="wiener_gain",
        )


class TestKSpaceColdDiffusionGenerator:
    """Unit tests for KSpaceColdDiffusionGenerator."""

    @property
    def device(self):
        return torch.device("cpu")

    def test_initialization(self):
        """Test model initialization with standard params."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
        )
        assert isinstance(model, nn.Module)
        assert model.in_channels == 2

    def test_spade_kwargs_fail_loud(self):
        """F-SPADE (smoke_audit_20260524): SPADE marker-conditioning kwargs
        with no consuming backbone must raise at construction, not silently
        run as a plain backbone.

        ``experiment_11b_spade_cold_diffusion`` declared
        ``spade_hidden_channels`` / ``spade_norm_type`` in model_kwargs, but
        ``SPADEBlock``/``SPADEEncoder`` are wired into no
        kspace_cold_diffusion backbone — the kwargs were silently dropped and
        the arm ran as a plain ``complex_unet`` (a mislabeled "SPADE" arm).
        CLAUDE.md #9 forbids silent fallbacks; the guard fails loud instead.
        """
        with pytest.raises(ValueError, match="SPADE"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                spade_hidden_channels=64,
                spade_norm_type="group",
            )

    def test_no_spade_kwargs_builds_cleanly(self):
        """The F-SPADE guard must not fire for ordinary configs — only
        when the SPADE-specific kwargs are present."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
        )
        assert isinstance(model, nn.Module)

    def test_unet_backbone_rejects_unsupported_attention(self):
        """The reconstruction-UNet backbone (``backbone_type='unet'``, non-pure)
        builds ``ConfigurableResidualBlock``, which implements only channel/
        spatial attention. Requesting self/dual_domain there must FAIL LOUD at
        construction with an actionable message (use ``complex_unet``), not the
        generic block-level raise (pitfall #9). This is the guard for the
        attention-refactor's ``unet`` + default ``attention_type='self'``
        breakage."""
        with pytest.raises(ValueError, match="complex_unet"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                backbone={"type": "unet"},
                attention_type="self",
            )

    def test_forward_pass_shape(self):
        """Test forward pass preserves shapes (U-Net like behavior)."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
        )

        # Batch size 2, Channels 2, Size 32x32
        x = torch.randn(2, 2, 32, 32)
        timestep = torch.randint(0, 1000, (2,))

        output = model(x, timesteps=timestep, **_measurement_kwargs(x))

        if isinstance(output, tuple):
            output = output[0]

        assert output.shape == x.shape

    def test_training_forward_exposes_pre_dc(self):
        """Training-mode forward returns (post_dc, pre_dc): the 2nd element is
        the generator's PRE-DC prediction (was None) for opt-in pre-DC fidelity
        supervision. Eval-mode still returns a single tensor."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
        )
        x = torch.randn(2, 2, 32, 32)
        timestep = torch.randint(0, 1000, (2,))

        model.train()
        out = model(x, timesteps=timestep, **_measurement_kwargs(x))
        assert isinstance(out, tuple) and len(out) == 2
        post_dc, pre_dc = out
        assert torch.is_tensor(pre_dc)  # not None
        assert pre_dc.shape == post_dc.shape

        model.eval()
        out_eval = model(x, timesteps=timestep, **_measurement_kwargs(x))
        assert torch.is_tensor(out_eval)  # single tensor in eval, not a tuple

    def test_output_kspace_clip_ratio_rejects_nonpositive(self):
        """Build-time validation (pitfall #15): the scale-control ratio must be
        > 0 or null; an illegal value fails at construction, not mid-training."""
        with pytest.raises(ValueError, match="output_kspace_clip_ratio"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                output_kspace_clip_ratio=0.0,
                kspace_log_scaled=False,
            )

    def test_output_kspace_clip_ratio_bounds_output_magnitude(self):
        """Phase-1 scale-control guard: with ``output_kspace_clip_ratio`` set the
        forward caps |output| at ``ratio × max|measured|`` per sample. The
        unnormalised k-space head has nothing else bounding its scale (the
        experiment_11 measurement-independent collapse). Non-vacuous: the same
        model with the guard OFF exceeds the ceiling on a tiny-scale measurement.
        """
        torch.manual_seed(0)
        kw = dict(
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            attention_type="none",
        )
        x = torch.randn(2, 2, 32, 32)
        t = torch.randint(0, 1000, (2,))
        measured = 0.001 * torch.randn(2, 2, 32, 32)  # tiny scale => tiny ceiling
        mask = torch.zeros(2, 2, 32, 32)
        mask[:, :, :, :16] = 1.0  # half observed => unobserved carries prediction
        ratio = 1.3
        ceil = ratio * float(measured.abs().amax())

        bounded = KSpaceColdDiffusionGenerator(
            output_kspace_clip_ratio=ratio, kspace_log_scaled=False, **kw
        )
        bounded.train()
        with torch.no_grad():
            ob = bounded(x, timesteps=t, kspace_measured=measured, mask=mask)
        ob = ob[0] if isinstance(ob, tuple) else ob
        assert float(ob.abs().max()) <= ceil + 1e-4

        free = KSpaceColdDiffusionGenerator(**kw)  # guard off (default None)
        free.train()
        with torch.no_grad():
            of = free(x, timesteps=t, kspace_measured=measured, mask=mask)
        of = of[0] if isinstance(of, tuple) else of
        assert float(of.abs().max()) > ceil  # unbounded head exceeds the ceiling

    @staticmethod
    def _clip_generator(**kwargs):
        # The plain contract: with ``condition_with_smaps=True`` the backbone is
        # built at 2x in_channels and a bare ``in_channels`` stack is refused.
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            output_kspace_clip_ratio=1.3,
            kspace_log_scaled=False,
            **kwargs,
        )

    def test_hard_dc_bins_survive_a_band_local_clip(self):
        """PLANTED (#2310): the output clip ran after DC on the whole plane, and the
        band_local envelope, a running minimum, cut an outer measured row."""
        torch.manual_seed(0)
        model = self._clip_generator(output_kspace_clip_reference="band_local", dc_method="hard")
        model.train()
        mask = torch.zeros(1, 1, 32, 32)
        mask[..., 14:18, :] = 1.0
        mask[..., 0, :] = 1.0
        measured = 0.001 * torch.randn(1, 2, 32, 32) * mask
        measured[:, 0, 0, 0] = 0.05
        with torch.no_grad():
            out = model(
                torch.randn(1, 2, 32, 32),
                timesteps=torch.zeros(1, dtype=torch.long),
                kspace_measured=measured,
                mask=mask,
            )
        out = out[0] if isinstance(out, tuple) else out
        assert torch.allclose(out * mask, measured, atol=1e-7)

    def test_declared_dc_raises_on_a_batch_mismatch(self):
        """A measurement that cannot align with the prediction is an error when DC
        is declared, not a skipped layer (``72b955514``, #2153)."""
        torch.manual_seed(0)
        model = self._clip_generator()
        model.train()
        x = torch.randn(1, 2, 16, 16)
        measured = 0.001 * torch.randn(2, 2, 16, 16)  # batch 2 != x batch 1
        # The mask matches x: a mismatched mask is refused earlier, by the
        # geometry planes, so it cannot reach the DC alignment check under test.
        with pytest.raises(ValueError, match="do not align"):
            model(x, timesteps=torch.zeros(1, dtype=torch.long), kspace_measured=measured,
                  mask=torch.ones(1, 1, 16, 16))

    def test_output_clip_refuses_a_batch_mismatch_without_dc(self):
        """The clip ceiling is per sample, so a measurement it cannot broadcast
        against is refused rather than skipped; with DC off that is the only consumer of it."""
        torch.manual_seed(0)
        model = self._clip_generator(**_NO_DC)
        model.train()
        x = torch.randn(1, 2, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        measured = 0.001 * torch.randn(2, 2, 16, 16)  # batch 2 != x batch 1
        mask = torch.ones(1, 1, 16, 16)
        with pytest.raises(ValueError, match="does not match the prediction"):
            model(x, timesteps=t, kspace_measured=measured, mask=mask)

    def test_timesteps_kwarg_binds_num_timesteps(self):
        """model_kwargs.timesteps must drive num_timesteps (the time-embedding
        max). A bare timesteps=28 previously fell into **kwargs and left
        num_timesteps=1000, collapsing the sinusoidal time embedding so FiLM
        was timestep-blind (Experiment-11 DC-blob contributor)."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            timesteps=28,
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
        )
        assert model.num_timesteps == 28

    def test_conflicting_timesteps_and_num_timesteps_raise(self):
        """Conflicting explicit num_timesteps + timesteps must raise — no silent
        fallback (CLAUDE.md pitfall #9)."""
        with pytest.raises(ValueError, match="conflicting"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                num_timesteps=500,
                timesteps=28,
            )

    def test_an_explicit_1000_beside_a_different_timesteps_raises(self):
        """PLANTED: 1000 was the "not given" sentinel, so an explicit
        num_timesteps=1000 beside timesteps=28 passed and trained at 28."""
        with pytest.raises(ValueError, match="conflicting"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                num_timesteps=1000,
                timesteps=28,
            )

    def test_forward_pass_complex_conv(self):
        """Test with complex convolutions enabled."""
        # The unet backbone is real unless force_pure_kspace builds PureKSpaceUNet
        # (complex) or use_complex_conv builds the complex bridge (#1359).
        # Channels are Real/Imag pairs, so C must be even.

        model = KSpaceColdDiffusionGenerator(
            force_pure_kspace=True,
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            activation="complex",
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
        )

        x = torch.randn(2, 2, 32, 32)
        timestep = torch.randint(0, 1000, (2,))

        output = model(x, timesteps=timestep, **_measurement_kwargs(x))

        if isinstance(output, tuple):
            output = output[0]

        assert output.shape == x.shape
        # Just basic run check, assuming ComplexConv2d works if imported

    def test_time_embedding_integration(self):
        """Test that time embedding affects the output."""
        # Use a slightly larger model to ensure time embedding has measurable effect
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=32,
            time_embedding_dim=256,
            attention_type="none",  # 'unet' backbone supports none/channel/spatial
            # Declared off rather than left inert. This test asserts the BACKBONE
            # conditions on t, and hard DC would overwrite the sampled bins with
            # the same measurement at both timesteps — weakening the very
            # difference under test. Previously DC was built and then silently
            # skipped for want of a measurement, which happened to give the same
            # result for the wrong reason.
            **_NO_DC,
        )

        x = torch.randn(1, 2, 32, 32)

        # Two different timesteps
        t1 = torch.tensor([100])
        t2 = torch.tensor([900])

        mask = torch.ones(1, 1, 32, 32)
        out1 = model(x, timesteps=t1, mask=mask)
        out2 = model(x, timesteps=t2, mask=mask)

        if isinstance(out1, tuple):
            out1 = out1[0]
        if isinstance(out2, tuple):
            out2 = out2[0]

        # Output should differ if time embedding is used
        assert not torch.allclose(out1, out2, atol=1e-7)

    def test_forward_pass_dual_domain_attention(self):
        """Test with dual-domain attention enabled.

        dual_domain is a block-level attention on the ``complex_unet`` backbone
        (the ``unet`` reconstruction backbone / ConfigurableResidualBlock has no
        such seam), matching the real experiment_11 arms.
        """
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            # This case exercises shape/scale/conditioning behaviour, not S-map
            # conditioning, so it declares the plain contract. With the default
            # ``condition_with_smaps=True`` the backbone is built at 2x
            # in_channels and a bare ``in_channels`` stack is a width error —
            # which FourierBridgeNetwork used to absorb by building an untrained
            # ChannelAdapter (#1326) and now correctly refuses.
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            backbone={"type": "complex_unet"},
            attention_type="dual_domain",
        )

        x = torch.randn(2, 2, 32, 32)
        timestep = torch.randint(0, 1000, (2,))

        output = model(x, timesteps=timestep, **_measurement_kwargs(x))

        if isinstance(output, tuple):
            output = output[0]

        assert output.shape == x.shape
        assert not torch.any(torch.isnan(output))


class TestKSpaceColdDiffusionDCBlobRegression:
    """Regression for the validation "DC blob" artefact (smoke triage of
    ``experiment_11_kspace_cold_diffusion``, 2026-05-26).

    Root cause: ``FourierBridgeNetwork.forward`` fed the phase-safe dual
    attention as ``phase_safe_attention(image_stacked, image_output)``, i.e. it
    passed the *raw input k-space* (``image_stacked`` — and under
    ``force_pure_kspace`` that tensor is k-space, DC spike at centre) as the
    ``x_kspace`` value/residual argument, while the backbone prediction
    (``image_output``) was only the ``x_image`` query.

    ``PhaseSafeDualAttention`` returns ``x_kspace + gamma * out`` with ``gamma``
    initialised to 0, so at init the attention output **equals ``x_kspace``** —
    the input k-space. The model therefore emitted (a scrambled copy of) the
    undersampled input k-space and *discarded the backbone output entirely*. The
    IFFT of undersampled input k-space is a bright central "DC blob", which is
    exactly what the validation ``fake`` PNGs showed — independent of training.

    The fix: refine the *backbone prediction* (``x_kspace=image_output``) using a
    genuine image-domain query (``ifft2c`` of the input when ``force_pure_kspace``).
    """

    def _build(self, attention_type="dual_domain"):
        # Mirror experiment_11 (pure k-space, complex_unet) at a tiny size.
        # out_channels must be >= 4 for the FourierBridge attention path to engage.
        return KSpaceColdDiffusionGenerator(
            in_channels=4,
            out_channels=4,
            base_channels=8,
            num_layers=2,
            attention_type=attention_type,
            activation="complex",
            backbone={"type": "complex_unet"},
            force_pure_kspace=True,
            condition_with_smaps=False,
            num_timesteps=1000,
            time_embedding_dim=32,
        ).eval()

    @pytest.mark.parametrize(
        "attention_type",
        # ``dual_domain`` is the arm that had the passthrough bug; the others
        # share the FourierBridge attention block and must also keep the
        # backbone wired (the pre-fix code hit a silent ``except`` fallback for
        # every non-``dual_domain`` complex_unet arm because it called a
        # ``None`` ``phase_safe_attention``).
        ["dual_domain", "kan_dual_domain", "channel", "self", "none"],
    )
    def test_backbone_output_drives_prediction(self, attention_type):
        """The backbone (the U-Net doing the actual reconstruction) MUST
        influence the generator output for every attention type. Pre-fix the
        ``dual_domain`` arm discarded it via the attention passthrough: forcing
        the backbone output to two different constants left the generator output
        bit-identical (the input k-space).
        """
        model = self._build(attention_type)
        x = torch.randn(2, 4, 64, 64)
        t = torch.full((2,), 500, dtype=torch.long)
        mask = torch.ones(2, 1, 64, 64)

        const = {"v": 0.0}

        def _force_const(_mod, _inp, out):
            if isinstance(out, tuple):
                return (torch.full_like(out[0], const["v"]), *tuple(out[1:]))
            return torch.full_like(out, const["v"])

        handle = model.backbone.backbone.register_forward_hook(_force_const)
        try:
            with torch.no_grad():
                const["v"] = 1.0
                o1 = model(x, timesteps=t, mask=mask, generator_dc=False)
                o1 = o1[0] if isinstance(o1, tuple) else o1
                const["v"] = -1.0
                o2 = model(x, timesteps=t, mask=mask, generator_dc=False)
                o2 = o2[0] if isinstance(o2, tuple) else o2
        finally:
            handle.remove()

        delta = (o1 - o2).abs().max().item()
        assert delta > 1e-3, (
            f"[attention_type={attention_type}] Backbone output discarded "
            f"(DC-blob passthrough bug): forcing the backbone to +1 vs -1 changed "
            f"the generator output by only {delta:.2e}. The FourierBridge attention "
            "must refine the backbone prediction (x_kspace=image_output), not pass "
            "the input k-space through."
        )


class TestPhaseSafeDualAttentionResidualContract:
    """Documents the PhaseSafeDualAttention contract the generator must respect:
    the residual/value comes from ``x_kspace``; ``x_image`` only steers weights.
    """

    def test_residual_and_value_come_from_x_kspace(self):
        from spectramr.models.blocks.attention import PhaseSafeDualAttention

        attn = PhaseSafeDualAttention(in_channels=2, num_heads=1, reduction=1).eval()
        x_kspace = torch.randn(2, 4, 16, 16)
        with torch.no_grad():
            out_a = attn(x_kspace=x_kspace, x_image=torch.randn(2, 4, 16, 16))
            out_b = attn(x_kspace=x_kspace, x_image=torch.randn(2, 4, 16, 16))
        # gamma initialises to 0 -> output equals x_kspace, independent of x_image.
        assert torch.allclose(out_a, x_kspace, atol=1e-6)
        assert torch.allclose(out_a, out_b, atol=1e-6)

    def test_full_resolution_map_runs_in_bounded_memory(self):
        """A dense ``[B, N, N]`` softmax at 256x256 would need ~17 GiB; linear
        attention runs the same map at native resolution in O(N) memory."""
        from spectramr.models.blocks.attention import PhaseSafeDualAttention

        attn = PhaseSafeDualAttention(in_channels=4, num_heads=1, reduction=1).eval()
        x_kspace = torch.randn(1, 8, 256, 256)
        x_image = torch.randn(1, 8, 256, 256)
        with torch.no_grad():
            out = attn(x_kspace, x_image)
        assert out.shape == x_kspace.shape
        assert torch.isfinite(out).all()

    def test_gamma_zero_is_an_exact_passthrough(self):
        """The gamma=0 residual yields an exact x_kspace passthrough."""
        from spectramr.models.blocks.attention import PhaseSafeDualAttention

        attn = PhaseSafeDualAttention(in_channels=2, num_heads=1, reduction=1).eval()
        x = torch.randn(2, 4, 16, 16)
        with torch.no_grad():
            out = attn(x, torch.randn(2, 4, 16, 16))
        assert out.shape == x.shape
        assert torch.allclose(out, x, atol=1e-6)

    def test_retired_max_tokens_is_rejected_not_ignored(self):
        """The token cap no longer changes the computation, so passing it raises (pitfall 15)."""
        from spectramr.models.blocks.attention import PhaseSafeDualAttention

        with pytest.raises(TypeError, match="max_tokens"):
            PhaseSafeDualAttention(in_channels=2, max_tokens=4096)


class TestKSpaceColdDiffusionMultiStepSample:
    """The multi-step cold restoration that the 2026-06-08 opt-in validation
    knob (``validation.multistep_cold_sampling``) invokes through
    DiffusionTrainingStrategy. It must return correctly-shaped, FINITE K-SPACE
    (matching ``forward()``) so the downstream cold-branch IFFT stays correct —
    calling ``generate()`` (image output) instead would re-create the DC blob."""

    @pytest.mark.parametrize("log_scaled", [False, True])
    def test_generate_combines_interleaved_coils(self, log_scaled):
        """``generate`` reads the sampler's (Re, Im) pairs, in linear k-space, as [B, 1, H, W]."""
        from types import SimpleNamespace

        from spectramr.infrastructure.physics.coil_basis import unit_coil_rss
        from spectramr.infrastructure.physics.fft_ops import fft2c
        from spectramr.models.diffusion.reverse_domain import stacked_kspace
        from spectramr.models.generators.kspace_cold_diffusion.sampling import generate

        gen = torch.Generator().manual_seed(0)
        image = torch.randn(2, 1, 16, 16, dtype=torch.complex64, generator=gen)
        maps = torch.randn(2, 3, 16, 16, dtype=torch.complex64, generator=gen)
        maps = unit_coil_rss(maps)
        k = stacked_kspace(fft2c(image * maps), torch.zeros(1), log_scaled=log_scaled)
        stub = SimpleNamespace(
            sample=lambda **_kw: k, _kspace_log_scaled=log_scaled, _sampling_steps=2
        )

        out = generate(stub, k, sensitivity_maps=maps)
        torch.testing.assert_close(out, image.abs(), atol=1e-4, rtol=1e-4)
        assert torch.equal(generate(stub, k, output_domain="kspace"), k)
        with pytest.raises(ValueError, match="no sensitivity_maps"):
            generate(stub, k)

    def test_sample_returns_finite_kspace_matching_measurement(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="channel",
            process_type="cold_diffusion",
            # The reverse sampler always builds a magnitude ceiling, so unlike
            # the opt-in training bound this one always needs the domain.
            kspace_log_scaled=False,
            # Declared, not defaulted. This case asserts shape + finiteness of
            # the reverse loop; with S-map conditioning ON, sampling without
            # maps is a width error. Note that shape+finiteness is exactly what
            # could NOT see the original defect: an untrained random projection
            # returns output that is correctly shaped and finite. The
            # differential that does see it lives in
            # TestChannelAdapterWidthContract below.
            condition_with_smaps=False,
        ).eval()
        meas = torch.randn(1, 2, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        mask[..., ::2] = 0  # undersample
        with torch.no_grad():
            out = model.sample(measurement=meas, mask=mask, inference_timesteps=2)
        assert out.shape == meas.shape, (
            f"sample() must return k-space matching the measurement shape, got {tuple(out.shape)}"
        )
        assert torch.isfinite(out).all(), "sample() produced non-finite k-space"


class TestChannelAdapterWidthContract:
    """The train/validation width skew that made experiment_11_attention_none's
    R8x/R32x fakes anticorrelated with their targets (#1326 on the sampling
    paths).

    ``FourierBridgeNetwork.channel_adapter`` is ``None`` in ``__init__`` and was
    constructed ONLY inside ``forward``, rebuilt whenever the input width
    changed. Because it is created after the optimizer captured
    ``model.parameters()``, a non-Identity adapter is never trained, never
    checkpointed, and is redrawn on every flip. Training fed 16ch
    (``[kspace || smaps_k]``) and the multi-step validation sampler fed 8ch
    (bare measurement), so they flipped it against each other every validation.

    Every assertion here fails on the pre-fix generator. The pre-existing
    ``sample()`` test does not, and could not: it asserts shape and finiteness,
    and a random 1x1 projection returns output that is correctly shaped and
    finite. Only a differential — same weights, same input, twice, with a width
    flip in between — can see it.
    """

    IN_CH: ClassVar[int] = 4

    def _build(self, **over) -> KSpaceColdDiffusionGenerator:
        kw = {
            "in_channels": self.IN_CH,
            "out_channels": self.IN_CH,
            "base_channels": 8,
            "num_layers": 2,
            "backbone": {"type": "complex_unet"},
            "attention_type": "none",
            "timesteps": 4,
            "kspace_log_scaled": False,
        }
        kw.update(over)
        model = KSpaceColdDiffusionGenerator(**kw).eval()
        # ``HardDataConsistency.eval_noise_level`` defaults to 0.005, so the DC
        # layer perturbs the measured k-space with a fresh ``randn_like`` draw
        # on every eval forward THAT REACHES IT -- i.e. one carrying a mask and
        # a measurement, which is every real validation step. (A bare
        # ``forward(x, t)`` never touches the DC layer and is reproducible, so
        # this is easy to under-diagnose.) Measured on the layer itself at its
        # defaults: two identical eval calls differ by max|d| = 0.023, 0.69%
        # relative; exactly 0.0 when zeroed. That is a separate source of
        # validation non-reproducibility and it would mask the adapter
        # differential below, which is the thing under test. Silenced
        # explicitly rather than worked around, so the test states what it
        # controls for -- and the zeroing is load-bearing: without it
        # ``test_repeat_forwards_across_a_width_flip_are_bit_identical`` fails.
        for _, module in model.named_modules():
            if hasattr(module, "eval_noise_level"):
                module.eval_noise_level = 0.0
                module.train_noise_level = 0.0
        return model

    @staticmethod
    def _bridge(model: KSpaceColdDiffusionGenerator):
        return next(
            m for _, m in model.named_modules()
            if type(m).__name__ == "FourierBridgeNetwork"
        )

    def _smaps(self, b: int, h: int, w: int) -> torch.Tensor:
        """Image-domain complex maps, as ESPIRiT returns them."""
        return torch.randn(b, self.IN_CH // 2, h, w, dtype=torch.complex64)

    @staticmethod
    def _record_widths(bridge, seen: list[int]):
        """Record the channel count the backbone actually receives.

        This is the observation that discriminates: the pre-fix generator
        forwarded a bare ``in_channels`` stack and let the bridge coerce it, so
        assertions on the OUTPUT (shape, finiteness, equality) all held. Only
        watching the width at the boundary shows the difference.
        """

        def _hook(_m, inputs):
            seen.append(inputs[0].shape[1])
            return None  # a pre-hook returning non-None REPLACES the input

        return bridge.register_forward_pre_hook(_hook)

    def test_expects_smaps_concat_matches_the_backbone_width(self) -> None:
        """The elected owner (CLAUDE.md #17): one predicate decides both the
        backbone's width and whether a caller may concatenate."""
        model = self._build()
        assert model.expects_smaps_concat is True
        assert self._bridge(model).config.in_channels == 2 * model.in_channels + _GEOMETRY_WIDTH

    def test_backbone_in_channels_is_published_for_the_contract(self) -> None:
        """The width the model-input contract compares against.

        ``in_channels`` is the BARE measurement -- correct for the concat gate
        in ``forward`` and for the validation sampler that re-enters un-doubled,
        wrong as a description of what the backbone is handed on the training
        path. The contract read ``in_channels`` and so reported a mismatch on
        every conditioned arm; it now reads this attribute, which must agree
        with the width the bridge was actually built at whichever way
        ``expects_smaps_concat`` falls.
        """
        # The geometry planes join inside the generator, after the model input
        # this attribute describes, so the build is wider by exactly their width.
        conditioned = self._build()
        assert conditioned.backbone_in_channels == 2 * conditioned.in_channels
        assert (
            conditioned.backbone_in_channels + _GEOMETRY_WIDTH
            == self._bridge(conditioned).config.in_channels
        )

        plain = self._build(condition_with_smaps=False)
        assert plain.backbone_in_channels == plain.in_channels
        assert (
            plain.backbone_in_channels + _GEOMETRY_WIDTH
            == self._bridge(plain).config.in_channels
        )

    def test_the_contract_resolver_reads_the_published_width(self) -> None:
        """Wiring, not just presence (CLAUDE.md #16): the attribute is only a
        fix if the resolver that fires the warning actually reaches it."""
        from spectramr.infrastructure.training.model_input_contract import (
            resolve_model_in_channels,
        )

        model = self._build()
        channels, source = resolve_model_in_channels(model)
        assert source == "module.backbone_in_channels"
        assert channels == 2 * model.in_channels

        plain = self._build(condition_with_smaps=False)
        assert plain.expects_smaps_concat is False
        assert self._bridge(plain).config.in_channels == plain.in_channels + _GEOMETRY_WIDTH

    def test_bare_width_raises_instead_of_building_an_untrained_adapter(self) -> None:
        """PLANTED VIOLATION: the exact call the multi-step validation path
        made. It used to return plausible garbage; it must now raise."""
        model = self._build()
        x = torch.randn(1, self.IN_CH, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        with pytest.raises(ValueError, match=r"built for"), torch.no_grad():
            model(x, t, **_measurement_kwargs(x))

    def test_adapter_is_never_a_trainable_free_rider(self) -> None:
        """Whatever adapter exists after a forward must be an Identity — a
        Conv2d here would carry weights no optimizer step ever reaches."""
        model = self._build()
        x = torch.randn(1, self.IN_CH, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        with torch.no_grad():
            model(x, t, smaps=self._smaps(1, 16, 16), **_measurement_kwargs(x))
        adapter = self._bridge(model).channel_adapter
        inner = getattr(adapter, "adapter", adapter)
        assert isinstance(inner, nn.Identity), (
            f"channel_adapter resolved to {type(inner).__name__}; a non-Identity "
            "adapter is built inside forward(), after the optimizer captured "
            "parameters(), so it is untrained and absent from checkpoints."
        )

    def test_smaps_complete_a_bare_stack_to_the_trained_width(self) -> None:
        """The generator itself completes the stack, per reverse step, so the
        sampler need only hand over image-domain maps."""
        model = self._build()
        bridge = self._bridge(model)
        seen: list[int] = []

        def _rec(_m, inputs):
            seen.append(inputs[0].shape[1])
            return None  # a pre-hook returning non-None REPLACES the input

        handle = bridge.register_forward_pre_hook(_rec)
        x = torch.randn(1, self.IN_CH, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        try:
            with torch.no_grad():
                model(x, t, smaps=self._smaps(1, 16, 16), **_measurement_kwargs(x))
        finally:
            handle.remove()
        assert seen == [2 * self.IN_CH], (
            f"backbone saw {seen} channels, expected {[2 * self.IN_CH]}"
        )

    def test_complex_and_real_maps_produce_the_same_width(self) -> None:
        """Map dtype must be aligned before the concat. ``torch.cat`` promotes a
        real stack to complex, and the bridge's entry transform then interleaves
        C complex channels into 2C real ones — so raw complex maps silently
        widened the stack instead of failing."""
        model = self._build()
        x = torch.randn(1, self.IN_CH, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        maps_c = self._smaps(1, 16, 16)
        maps_r = torch.view_as_real(maps_c).permute(0, 1, 4, 2, 3).reshape(
            1, self.IN_CH, 16, 16
        )
        seen: list[int] = []
        handle = self._record_widths(self._bridge(model), seen)
        try:
            with torch.no_grad():
                a = model(x, t, smaps=maps_c, **_measurement_kwargs(x))
                b = model(x, t, smaps=maps_r, **_measurement_kwargs(x))
        finally:
            handle.remove()
        a = a[0] if isinstance(a, tuple) else a
        b = b[0] if isinstance(b, tuple) else b
        assert a.shape == b.shape
        assert seen == [2 * self.IN_CH, 2 * self.IN_CH], (
            f"backbone saw {seen}; complex maps must be real-interleaved before "
            "the concat, or torch.cat promotes the whole stack to complex and "
            "the entry transform doubles it again."
        )

    def test_repeat_forwards_across_a_width_flip_are_bit_identical(self) -> None:
        """THE regression. Pre-fix this differential was 137% on the real
        experiment_11 model: the flip to the training width destroyed the
        adapter, and the next validation drew a fresh random one."""
        model = self._build()
        x_bare = torch.randn(1, self.IN_CH, 16, 16)
        x_train = torch.randn(1, 2 * self.IN_CH, 16, 16)
        smaps = self._smaps(1, 16, 16)
        t = torch.zeros(1, dtype=torch.long)
        mk = _measurement_kwargs(x_bare)
        with torch.no_grad():
            first = model(x_bare, t, smaps=smaps, **mk)
            model(x_train, t, **_measurement_kwargs(x_train))  # a training step
            second = model(x_bare, t, smaps=smaps, **mk)
        first = first[0] if isinstance(first, tuple) else first
        second = second[0] if isinstance(second, tuple) else second
        assert torch.equal(first, second), (
            f"two identical validations disagree by "
            f"{(first - second).abs().max().item():.6f}; the model is "
            "non-deterministic across a width flip."
        )

    def test_sample_threads_smaps_and_restores_the_stash(self) -> None:
        """``sample()`` must stash the maps for the whole reverse loop (the
        sampler re-enters ``forward(x_t, t)`` with no kwargs) and restore the
        previous value afterwards, so a validation cannot leak its maps into the
        next training step."""
        model = self._build()
        model.set_current_smaps(None)
        meas = torch.randn(1, self.IN_CH, 16, 16)
        mask = torch.ones(1, 1, 16, 16)
        mask[..., ::2] = 0
        seen: list[int] = []
        handle = self._record_widths(self._bridge(model), seen)
        try:
            with torch.no_grad():
                out = model.sample(
                    measurement=meas,
                    mask=mask,
                    inference_timesteps=2,
                    smaps=self._smaps(1, 16, 16),
                )
        finally:
            handle.remove()
        assert out.shape == meas.shape
        assert torch.isfinite(out).all()
        assert seen and set(seen) == {2 * self.IN_CH}, (
            f"reverse steps ran at widths {seen}; EVERY step must see the "
            "trained width. A stash set once and then overwritten by forward() "
            "conditions step 1 only."
        )
        assert getattr(model, "_current_smaps", None) is None, (
            "sample() leaked its S-maps into the generator's stash"
        )

    def test_sample_without_smaps_raises_rather_than_reconstructing_noise(self) -> None:
        """PLANTED VIOLATION: the pre-fix multi-step validation call verbatim."""
        model = self._build()
        meas = torch.randn(1, self.IN_CH, 16, 16)
        mask = torch.ones(1, 1, 16, 16)
        with pytest.raises(ValueError, match=r"built for"), torch.no_grad():
            model.sample(measurement=meas, mask=mask, inference_timesteps=2)


class TestDynamicMaskWiring:
    """``acceleration.enable_dynamic_mask`` was a dead façade knob (declared in
    the schema + YAMLs, read nowhere — pitfall #15). It must now flow through the
    generator into the degradation operator so the YAML knob is real: when on,
    the model trains on a fresh undersampling pattern per sample instead of one
    fixed pattern per acceleration level.
    """

    def _build(self, dynamic: bool) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="channel",
            process_type="cold_diffusion",
            acceleration_config={
                "acceleration_type": "equispaced",
                "enable_dynamic_mask": dynamic,
            },
        )

    def test_enable_dynamic_mask_reaches_kspace_process(self) -> None:
        assert self._build(True).kspace_process.enable_dynamic_mask is True

    def test_default_dynamic_mask_is_off(self) -> None:
        assert self._build(False).kspace_process.enable_dynamic_mask is False


class TestInternalDCBackboneSmapChannels:
    """Regression: unrolled backbones with an internal ``MaskedReplacementDataConsistency``
    (``diff_varnet`` / ``diff_varnet_kan``) must NOT have their input channels
    doubled for S-map conditioning.

    Crash (cluster run ``experiment_11_kspace_cold_diffusion_varnet``,
    2026-06-14, iter 1)::

        data_consistency_layer.py:154
        RuntimeError: The size of tensor a (8) must match the size of tensor b
        (4) at non-singleton dimension 1

    Root cause: with ``condition_with_smaps=True`` (default) the generator built
    the backbone with ``in_channels * 2`` to accept the strategy's
    ``[noisy || smaps]`` concatenation. But ``diff_varnet`` applies DC against
    the **un-doubled** measured k-space at every cascade and PRESERVES the
    channel count end-to-end (no final projection to ``out_channels`` — unlike
    ``swin_diff_rec``, whose ``final_conv`` reduces to ``out_channels`` *before*
    its single DC). So ``k_guessed`` (``in_channels // 2`` complex) mismatched
    ``measured`` (``in_channels // 4`` complex) inside the DC.

    Fix: skip the S-map channel-doubling for the internal-DC backbones
    (``KSpaceColdDiffusionGenerator._INTERNAL_DC_BACKBONES``). ``complex_unet``
    (no internal DC) keeps the doubling.

    S-map conditioning does NOT "still reach them via the learned ChannelAdapter
    1x1 projection" — that adapter is constructed inside
    ``FourierBridgeNetwork.forward``, i.e. after the optimizer captured
    ``model.parameters()``, so it is never trained, never checkpointed and is
    redrawn on every width change (#1326). These backbones simply receive no
    S-maps, and the width mismatch that used to be absorbed by that adapter now
    raises. ``expects_smaps_concat`` is the one predicate that decides both the
    backbone's width and whether any caller may concatenate.
    """

    def _build(self, backbone_type: str) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=8,
            out_channels=8,
            base_channels=16,
            num_layers=2,
            backbone={"type": backbone_type},
            # force_pure_kspace is incidental to what this class asserts (S-map
            # channel arithmetic). It was True; the internal-DC backbones now
            # reject that pairing, because their MaskedReplacementDataConsistency takes an
            # IMAGE and FFTs it, so skipping the bridge's entry ifft2c applied DC
            # in the wrong domain. False is the correct pairing and leaves the
            # channel-doubling behaviour under test unchanged. complex_unet (the
            # scope-guard case below) is k-space-native and unaffected either way.
            force_pure_kspace=False,
            timesteps=28,
        )

    @pytest.mark.parametrize("backbone_type", ["diff_varnet", "diff_varnet_kan"])
    def test_internal_dc_backbone_input_channels_not_doubled(self, backbone_type: str) -> None:
        """The unrolled core is built with ``in_channels == 8`` (the measured
        k-space width), not the doubled ``16`` — otherwise its internal DC
        crashes against the un-doubled measured k-space."""
        model = self._build(backbone_type)
        core = model.backbone.backbone  # FourierBridgeNetwork -> DiffVarNet(KAN)
        assert core.in_channels == 8, (
            f"{backbone_type} built with in_channels={core.in_channels}; the "
            "S-map channel-doubling must be skipped for internal-DC backbones."
        )

    @pytest.mark.parametrize("backbone_type", ["diff_varnet", "diff_varnet_kan"])
    def test_internal_dc_backbone_does_not_expect_smaps(self, backbone_type: str) -> None:
        """``expects_smaps_concat`` is False for the internal-DC backbones, and
        it agrees with the width their backbone was actually built at.

        This is the elected owner (CLAUDE.md #17): the strategy reads it to
        decide whether to concatenate, so the two can no longer disagree."""
        model = self._build(backbone_type)
        assert model.expects_smaps_concat is False
        assert model.backbone.config.in_channels == model.in_channels

    def test_doubled_input_into_internal_dc_backbone_raises(self) -> None:
        """A ``[noisy || smaps]`` (2x ``in_channels``) stack handed to a backbone
        built at ``in_channels`` must RAISE.

        It used to be silently absorbed by a rebuilt ChannelAdapter, so every
        diff_varnet arm trained through an untrained 1x1 projection for its whole
        run. The strategy no longer produces this stack for these backbones; a
        caller that still does is now told."""
        model = self._build("diff_varnet").eval()
        x_doubled = torch.randn(1, 16, 32, 32)
        t = torch.zeros(1, dtype=torch.long)
        with pytest.raises(ValueError, match="channel"), torch.no_grad():
            model(x_doubled, t, **_measurement_kwargs(x_doubled))

    def test_non_internal_dc_backbone_still_doubled_for_smaps(self) -> None:
        """Scope guard: ``complex_unet`` has NO internal DC, so it keeps the
        doubled (2x ``in_channels``) input for S-map conditioning — the fix must
        not over-correct working backbones."""
        model = self._build("complex_unet")
        # FourierBridgeNetwork.config.in_channels carries the build-time width:
        # the doubled stack plus the geometry planes the internal-DC pair omits.
        assert model.backbone.config.in_channels == 16 + _GEOMETRY_WIDTH


class TestWaveletGateDispatch:
    """2026-07-01: ``gate_type`` must flow through the KSpaceDownsample/Upsample
    dispatch to ``WaveletFreqAttentionBlock``. Previously the ``wavelet_freq``
    kwarg filter dropped it, so attn_kan_wavelet == attn_mlp_wavelet (facade)."""

    def test_gate_type_reaches_wavelet_block(self):
        from spectramr.models.blocks.dual_domain_attention_kan import (
            WaveletFreqAttentionBlock,
        )
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
        )

        block = KSpaceDownsampleBlock(
            in_channels=8,
            out_channels=8,
            attention_type="wavelet_freq",
            kan_dual_domain_kwargs={"gate_type": "mlp", "num_levels": 1},
            feature_domain="kspace",
        )
        # `.inner`: the dispatch wraps every block in IdentityAtInitAttention
        # (issue #471). Unwrapping is deliberate -- the wrapper does NOT forward
        # attribute lookups, so a stale path raises instead of resolving silently.
        assert isinstance(block.attention.inner, WaveletFreqAttentionBlock)
        assert block.attention.inner.gate_type == "mlp"

    def test_default_gate_type_is_kan(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
        )

        block = KSpaceDownsampleBlock(
            in_channels=8,
            out_channels=8,
            attention_type="wavelet_freq",
            kan_dual_domain_kwargs={"num_levels": 1},
            feature_domain="kspace",
        )
        assert block.attention.inner.gate_type == "kan"

    def test_unread_kwarg_is_refused_at_build(self):
        """The dispatch used to filter ``num_bands`` away in silence; now it raises."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUpsampleBlock,
        )

        with pytest.raises(ValueError, match="num_bands"):
            KSpaceUpsampleBlock(
                in_channels=8,
                out_channels=8,
                attention_type="wavelet_freq",
                kan_dual_domain_kwargs={"num_levels": 1, "num_bands": 8},
                feature_domain="kspace",
            )

    def test_unread_kwarg_is_a_config_defect(self):
        """The audit reports it through backbone_kwargs_defects, not only the build."""
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
            backbone_kwargs_defects,
        )

        clean = {
            "backbone": {"type": "complex_unet"},
            "force_pure_kspace": True,
            "attention_type": "wavelet_freq",
            "kan_dual_domain_kwargs": {"num_levels": 2},
        }
        planted = {**clean, "kan_dual_domain_kwargs": {"num_levels": 2, "num_bands": 8}}
        assert not [d for d in backbone_kwargs_defects(clean) if "kan_dual_domain_kwargs" in d]
        assert any("num_bands" in d for d in backbone_kwargs_defects(planted))

    def test_spatial_still_builds_only_in_the_up_block(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
            KSpaceUpsampleBlock,
        )

        up = KSpaceUpsampleBlock(8, 8, attention_type="spatial", feature_domain="image")
        assert type(up.attention.inner).__name__ == "CBAMSpatialAttention"
        with pytest.raises(ValueError, match="Unsupported attention_type"):
            KSpaceDownsampleBlock(8, 8, attention_type="spatial", feature_domain="image")


class TestChannelAttentionIsPhasePreservingOnComplexFeatures:
    """``attention_type: channel`` on interleaved complex features gates each complex
    channel with one gain; a per-real-channel gate would rotate phase."""

    @pytest.mark.parametrize("block_name", ["KSpaceDownsampleBlock", "KSpaceUpsampleBlock"])
    @pytest.mark.parametrize("complex_conv", [True, False])
    def test_gate_follows_the_feature_layout(self, block_name: str, complex_conv: bool):
        from spectramr.models.blocks.attention import ChannelAttention, ComplexChannelAttention
        from spectramr.models.generators import kspace_cold_diffusion_generator as gen

        block = getattr(gen, block_name)(
            in_channels=16,
            out_channels=16,
            attention_type="channel",
            use_complex_conv=complex_conv,
            feature_domain="kspace",
        )
        gate = getattr(block.attention, "inner", block.attention)
        expected = ComplexChannelAttention if complex_conv else ChannelAttention
        assert type(gate) is expected

class TestBlockActivationValidation:
    """Pitfall #9: the k-space blocks' activation resolution must raise on an
    unknown name and on odd channel counts for the complex activations, never
    silently degrade to ReLU (the old fallback turned a mistyped/odd-channel
    'complex' request into a phase-destroying real ReLU)."""

    VALID_REAL = ("relu", "leaky_relu", "gelu")
    VALID_COMPLEX = ("complex", "modrelu")

    def test_unet_block_valid_activations_forward_finite(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUNetBlock,
        )

        x = torch.randn(1, 8, 16, 16)
        for name in (*self.VALID_REAL, *self.VALID_COMPLEX):
            block = KSpaceUNetBlock(in_channels=8, out_channels=8, activation=name)
            out = block(x)
            assert out.shape == x.shape
            assert torch.isfinite(out).all()

    def test_unet_block_unknown_activation_raises(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUNetBlock,
        )

        with pytest.raises(ValueError, match=r"relu.*leaky_relu.*gelu.*complex.*modrelu"):
            KSpaceUNetBlock(in_channels=8, out_channels=8, activation="silu")

    def test_unet_block_odd_channels_complex_raises(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUNetBlock,
        )

        with pytest.raises(ValueError, match="even"):
            KSpaceUNetBlock(in_channels=8, out_channels=3, activation="complex")

    def test_downsample_block_valid_activations_forward_finite(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
        )

        x = torch.randn(1, 8, 16, 16)
        for name in (*self.VALID_REAL, *self.VALID_COMPLEX):
            block = KSpaceDownsampleBlock(
                in_channels=8,
                out_channels=8,
                attention_type="none",
                activation=name,
                feature_domain="kspace",
            )
            out, skip = block(x)
            assert torch.isfinite(out).all()
            assert torch.isfinite(skip).all()

    def test_downsample_block_unknown_activation_raises(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
        )

        with pytest.raises(ValueError, match=r"relu.*leaky_relu.*gelu.*complex.*modrelu"):
            KSpaceDownsampleBlock(
                in_channels=8,
                out_channels=8,
                attention_type="none",
                activation="swish",
                feature_domain="kspace",
            )

    @pytest.mark.parametrize("name", VALID_COMPLEX)
    def test_downsample_block_odd_channels_complex_raises(self, name):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceDownsampleBlock,
        )

        with pytest.raises(ValueError, match="even"):
            KSpaceDownsampleBlock(
                in_channels=8,
                out_channels=3,
                attention_type="none",
                activation=name,
                feature_domain="kspace",
            )

    def test_upsample_block_valid_activations_forward_finite(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUpsampleBlock,
        )

        x = torch.randn(1, 8, 8, 8)
        skip = torch.randn(1, 8, 16, 16)
        for name in (*self.VALID_REAL, *self.VALID_COMPLEX):
            block = KSpaceUpsampleBlock(
                in_channels=8,
                out_channels=8,
                attention_type="none",
                activation=name,
                feature_domain="kspace",
            )
            out = block(x, skip)
            assert torch.isfinite(out).all()

    def test_upsample_block_unknown_activation_raises(self):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUpsampleBlock,
        )

        with pytest.raises(ValueError, match=r"relu.*leaky_relu.*gelu.*complex.*modrelu"):
            KSpaceUpsampleBlock(
                in_channels=8,
                out_channels=8,
                attention_type="none",
                activation="swish",
                feature_domain="kspace",
            )

    @pytest.mark.parametrize("name", VALID_COMPLEX)
    def test_upsample_block_odd_channels_complex_raises(self, name):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceUpsampleBlock,
        )

        with pytest.raises(ValueError, match="even"):
            KSpaceUpsampleBlock(
                in_channels=8,
                out_channels=3,
                attention_type="none",
                activation=name,
                feature_domain="kspace",
            )

    def test_generator_default_complex_activation_still_builds(self):
        """The generator ships activation='complex' by default — the tightened
        validation must not reject the shipped default.

        attention_type='channel' sidesteps a pre-existing, unrelated crash:
        the generator default 'self' is rejected by ConfigurableResidualBlock
        in reconstruction/unet.py (fails identically at HEAD)."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="channel",
        )
        assert isinstance(model, nn.Module)


class TestFeatureDomainDerivation:
    """force_pure_kspace must derive the feature_domain threaded into every
    domain-aware sub-block of the complex_unet backbone (2026-07-03)."""

    _AWARE = (
        "DualDomainBlock",
        "DualDomainAttention",
        "KANGatedDualDomainAttention",
        "WaveletFreqAttentionBlock",
    )

    def _domains(self, model):
        return {
            getattr(m, "feature_domain", None)
            for m in model.modules()
            if type(m).__name__ in self._AWARE
        }

    def test_force_pure_kspace_derives_kspace_domain(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=8,
            out_channels=8,
            base_channels=16,
            num_res_blocks=2,
            attention_type="kan_dual_domain",
            backbone={"type": "complex_unet"},
            force_pure_kspace=True,
            activation="complex",
            time_embedding_dim=64,
            timesteps=28,
            kan_dual_domain_kwargs={"num_heads": 2, "num_bands": 4, "kan_hidden": 8},
        )
        assert self._domains(model) == {"kspace"}

    def test_bridge_mode_derives_image_domain(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=8,
            out_channels=8,
            base_channels=16,
            num_res_blocks=2,
            attention_type="dual_domain",
            backbone={"type": "complex_unet"},
            force_pure_kspace=False,
            activation="complex",
            time_embedding_dim=64,
            timesteps=28,
        )
        assert self._domains(model) == {"image"}

    def test_pure_kspace_unet_rejects_nonnull_attention(self):
        """backbone=unet + force_pure_kspace builds PureKSpaceUNet (no attention
        seam) — a non-'none' attention_type must fail loud, not be dropped."""
        with pytest.raises(ValueError, match="PureKSpaceUNet"):
            KSpaceColdDiffusionGenerator(
                in_channels=8,
                out_channels=8,
                base_channels=16,
                num_res_blocks=2,
                attention_type="self",
                backbone={"type": "unet"},
                force_pure_kspace=True,
                activation="complex",
                time_embedding_dim=64,
                timesteps=28,
            )

    def test_pure_kspace_unet_builds_with_none_attention(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=8,
            out_channels=8,
            base_channels=16,
            num_res_blocks=2,
            attention_type="none",
            backbone={"type": "unet"},
            force_pure_kspace=True,
            activation="complex",
            time_embedding_dim=64,
            timesteps=28,
        )
        assert isinstance(model, nn.Module)


class TestReverseSamplingModeKnob:
    """The ``reverse_sampling_mode`` / ``reverse_clip_ratio`` model_kwargs knobs
    are read, validated at BUILD (pitfall #15), and stamped on the generator."""

    def test_unknown_reverse_sampling_mode_raises_at_build(self):
        """An illegal value fails at construction, not mid-validation."""
        with pytest.raises(ValueError, match="reverse_sampling_mode"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                reverse_sampling_mode="bogus",
            )

    def test_nonpositive_reverse_clip_ratio_raises_at_build(self):
        with pytest.raises(ValueError, match="reverse_clip_ratio"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                reverse_sampling_mode="replace_freeze_dc",
                reverse_clip_ratio=-1.0,
            )

    def test_sampling_steps_is_a_named_parameter_the_builder_can_inject(self):
        """PLANTED (#566): the generator read ``kwargs.get("sampling_steps", 50)``, so the
        declared training.diffusion.sampling_steps never reached ``sample()``."""
        import inspect

        assert "sampling_steps" in inspect.signature(KSpaceColdDiffusionGenerator.__init__).parameters
        declared = KSpaceColdDiffusionGenerator(
            in_channels=2, out_channels=2, base_channels=8, num_layers=2,
            attention_type="none", num_timesteps=29, sampling_steps=20,
        )
        assert declared._sampling_steps == 20
        undeclared = KSpaceColdDiffusionGenerator(
            in_channels=2, out_channels=2, base_channels=8, num_layers=2,
            attention_type="none", num_timesteps=29,
        )
        assert undeclared._sampling_steps == 29

    def test_default_is_additive(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
        )
        assert model._reverse_mode == "additive"
        assert model._reverse_clip_ratio == pytest.approx(4.0)

    def test_replace_freeze_stamped(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            reverse_sampling_mode="replace_freeze",
            reverse_clip_ratio=3.0,
        )
        assert model._reverse_mode == "replace_freeze"
        assert model._reverse_clip_ratio == pytest.approx(3.0)

    def test_refine_alpha_under_another_mode_raises_at_build(self):
        """An unread knob is refused at construction (pitfall 15)."""
        with pytest.raises(ValueError, match="reverse_refine_alpha"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                reverse_sampling_mode="replace_freeze_dc",
                reverse_refine_alpha=0.5,
            )

    def test_refine_mode_without_alpha_raises_at_build(self):
        with pytest.raises(ValueError, match="reverse_refine_alpha"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                reverse_sampling_mode="reveal_refine_dc",
            )

    def test_refine_alpha_stamped(self):
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            reverse_sampling_mode="reveal_refine_dc",
            reverse_refine_alpha=0.5,
        )
        assert model._refine_alpha == pytest.approx(0.5)

    def test_unknown_integrity_check_raises_at_build(self):
        with pytest.raises(ValueError, match="reverse_integrity_check"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                reverse_integrity_check="warn",
            )

    def test_integrity_check_fires_on_the_sample_path(self):
        """The knob reaches the sampler ``sample()`` builds, and the check runs there."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            process_type="cold_diffusion",
            kspace_log_scaled=False,
            condition_with_smaps=False,
            reverse_sampling_mode="additive_normalized",
            reverse_integrity_check="raise",
        ).eval()
        meas = torch.randn(1, 2, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        mask[..., ::2] = 0
        meas = meas * mask
        with torch.no_grad():
            model.sample(measurement=meas, mask=mask, inference_timesteps=3)
        stats = model.last_reverse_stats
        assert stats["reverse_mode"] == "additive_normalized"
        assert stats["integrity_check"] == "raise"
        assert stats["integrity_steps_verified"] == stats["effective_steps"] > 0
        assert stats["band_divisor_max"] is not None


    def test_an_illegal_reverse_physics_option_raises_at_build(self):
        with pytest.raises(ValueError, match="reverse_support_radius"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                reverse_sampling_mode="replace_freeze_dc",
                reverse_support_radius=2,
            )

    def test_reverse_physics_fires_on_the_sample_path(self):
        """Support-ordered commitment with the joint-TV projection runs under ``sample()``."""
        arm: dict[str, Any] = {
            "in_channels": 2,
            "out_channels": 2,
            "base_channels": 8,
            "num_layers": 2,
            "attention_type": "none",
            "process_type": "cold_diffusion",
            "kspace_log_scaled": False,
            "condition_with_smaps": False,
            "reverse_sampling_mode": "support_ordered_dc",
            "reverse_support_radius": 2,
            "reverse_projection": "joint_tv",
            "reverse_integrity_check": "raise",
        }
        with pytest.raises(ValueError, match="no line axis"):
            KSpaceColdDiffusionGenerator(acceleration_type="gaussian", **arm)
        model = KSpaceColdDiffusionGenerator(acceleration_type="equispaced", **arm).eval()
        meas = torch.randn(1, 2, 32, 32)
        mask = torch.zeros(1, 1, 32, 32)
        mask[..., 14:19, :] = 1.0
        mask[..., ::4, :] = 1.0
        meas = meas * mask
        with torch.no_grad():
            model.sample(measurement=meas, mask=mask, inference_timesteps=3)
        stats = model.last_reverse_stats
        assert stats["reverse_mode"] == "support_ordered_dc"
        assert stats["reverse_physics"]["projection"] == "joint_tv"
        assert stats["reverse_physics"]["support_radius"] == 2
        assert stats["integrity_steps_verified"] == stats["effective_steps"] > 0
        assert stats["projection_rejected_steps"] is not None

    def test_reverse_dc_reaches_the_sample_path_and_is_stamped(self):
        """Same weights, same input: only the per-step pin differs, and the output moves."""
        mask = torch.zeros(1, 1, 32, 32)
        mask[..., 14:19, :] = 1.0
        mask[..., ::4, :] = 1.0
        meas = torch.randn(1, 2, 32, 32, generator=torch.Generator().manual_seed(1)) * mask
        outs = {}
        for reverse_dc in ("per_step", "unconstrained"):
            torch.manual_seed(0)
            model = KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                process_type="cold_diffusion",
                kspace_log_scaled=False,
                condition_with_smaps=False,
                reverse_sampling_mode="replace_freeze_dc",
                reverse_dc=reverse_dc,
            ).eval()
            with torch.no_grad():
                outs[reverse_dc] = model.sample(measurement=meas, mask=mask, inference_timesteps=3)
            assert model.last_reverse_stats["reverse_physics"]["reverse_dc"] == reverse_dc
        assert not torch.allclose(outs["per_step"], outs["unconstrained"])

    @staticmethod
    def _noise_order_arm() -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            process_type="cold_diffusion",
            kspace_log_scaled=False,
            condition_with_smaps=False,
            reverse_sampling_mode="replace_freeze_dc",
            reverse_integrity_check="raise",
            sampler_sigma=0.1,
            sampler_seed=0,
            reverse_noise_order="after_bound",
        ).eval()

    def test_the_noise_order_reaches_the_sample_path_and_is_stamped(self):
        mask = torch.zeros(1, 1, 32, 32)
        mask[..., 14:19, :] = 1.0
        mask[..., ::4, :] = 1.0
        meas = torch.randn(1, 2, 32, 32, generator=torch.Generator().manual_seed(1)) * mask
        model = self._noise_order_arm()
        with torch.no_grad():
            model.sample(measurement=meas, mask=mask, inference_timesteps=3)
        stats = model.last_reverse_stats
        assert stats["reverse_physics"]["noise_order"] == "after_bound"
        assert stats["integrity_steps_verified"] == stats["effective_steps"] > 0

    def test_a_noise_order_under_a_non_cold_sampler_raises(self):
        """PLANTED: only cold_mri reads the order; another sampler would drop it silently."""
        model = self._noise_order_arm()
        model._sampler_name = "stub_sampler"
        mask = torch.ones(1, 1, 32, 32)
        with pytest.raises(ValueError, match="reverse_noise_order orders"):
            model.sample(measurement=torch.randn(1, 2, 32, 32), mask=mask, inference_timesteps=3)


class TestTimestepEmbeddingScaleKnob:
    """``model_kwargs.timestep_embedding_scale`` is read, validated at build and
    forwarded to the backbone as ``timestep_scale`` (#2315)."""

    def _build(self, **kwargs):
        return KSpaceColdDiffusionGenerator(
            in_channels=2, out_channels=2, base_channels=8, num_layers=2,
            # complex_unet honours every scale; the default unet refuses horizon_band.
            attention_type="none", backbone={"type": "complex_unet"}, **kwargs,
        )

    def test_default_is_the_legacy_dividing_form(self):
        assert self._build()._timestep_embedding_scale == "unit_interval"

    @pytest.mark.parametrize("scale", ["integer", "horizon_band"])
    def test_non_default_scale_is_stamped(self, scale):
        assert self._build(timestep_embedding_scale=scale)._timestep_embedding_scale == scale

    def test_unknown_value_raises_at_build(self):
        with pytest.raises(ValueError, match="timestep embedding scale"):
            self._build(timestep_embedding_scale="log")


class TestKSpaceFeatureNormPlumbing:
    """``kspace_feature_norm`` reaches the complex_unet backbone; misuse raises."""

    def test_rms_reaches_complex_unet_backbone(self):
        """The model_kwarg threads generator -> FourierBridgeNetwork -> ComplexUNet
        and materializes ComplexRMSNorm modules (the experiment_11 divergence fix)."""
        from spectramr.models.layers.complex_norm import ComplexRMSNorm

        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            force_pure_kspace=True,
            backbone={"type": "complex_unet"},
            kspace_feature_norm="rms",
        )
        norms = [m for m in model.modules() if isinstance(m, ComplexRMSNorm)]
        assert len(norms) >= 1

    def test_misapplied_to_non_complex_unet_raises(self):
        """Setting the knob on a backbone that cannot consume it must fail loud
        (pitfall #15: no silently-swallowed knob), not no-op."""
        with pytest.raises(ValueError, match="complex_unet"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                backbone={"type": "unet"},
                kspace_feature_norm="rms",
            )

    def test_the_pure_kspace_branch_is_gated_too(self):
        """The branch the gate used to miss entirely.

        ``force_pure_kspace`` + ``backbone_type: 'unet'`` builds PureKSpaceUNet
        **directly** and never constructs FourierBridgeNetwork, where the gate
        used to live -- so this arm built without a word and materialised zero
        ``ComplexRMSNorm`` modules while declaring the knob. Planted here because
        no arm in the corpus exercises the combination, which is why it survived.
        """
        with pytest.raises(ValueError, match="complex_unet"):
            KSpaceColdDiffusionGenerator(
                in_channels=2,
                out_channels=2,
                base_channels=8,
                num_layers=2,
                attention_type="none",
                force_pure_kspace=True,
                backbone={"type": "unet"},
                kspace_feature_norm="rms",
            )

    def test_the_declared_time_embedding_width_reaches_the_backbone(self):
        """It was hardcoded to 256 at the bridge, so a declared value was inert."""
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            force_pure_kspace=True,
            backbone={"type": "complex_unet"},
            time_embedding_dim=64,
        )
        assert model.backbone.backbone.time_embedding_dim == 64


def test_both_block_dispatches_wrap_attention_identity_at_init() -> None:
    """Down AND up blocks must wrap (issue #471).

    The up-block dispatch is a near-copy of the down-block one, so a fix applied to
    only one of them is the easy mistake -- and it is exactly what happened with
    ``spatial``, which exists in the up dispatch alone.
    """
    from spectramr.models.blocks.attention import IdentityAtInitAttention
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceDownsampleBlock,
        KSpaceUpsampleBlock,
    )

    down = KSpaceDownsampleBlock(
        in_channels=16,
        out_channels=16,
        activation="modrelu",
        time_embedding_dim=64,
        attention_type="channel",
        feature_domain="kspace",
    )
    up = KSpaceUpsampleBlock(
        in_channels=16,
        out_channels=16,
        activation="modrelu",
        time_embedding_dim=64,
        attention_type="channel",
        feature_domain="kspace",
    )

    for blk in (down, up):
        assert isinstance(blk.attention, IdentityAtInitAttention)
        assert blk.attention.gamma.item() == 0.0


def test_attention_type_none_is_not_wrapped() -> None:
    """The control must stay a bare Identity: energy_probe skips on isinstance."""
    from torch import nn

    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceDownsampleBlock,
    )

    blk = KSpaceDownsampleBlock(
        in_channels=16,
        out_channels=16,
        activation="modrelu",
        time_embedding_dim=64,
        attention_type="none",
        feature_domain="kspace",
    )
    assert isinstance(blk.attention, nn.Identity)


class TestAccelerationConfigObjectContract:
    """``acceleration_config`` arrives in three different shapes (issue #550).

    ``ModelBuilder`` injects the live ``AccelerationConfigSchema``,
    ``ModelFactory`` injects its ``model_dump()``, and tests/scripts pass raw
    dicts. The constructor annotates the parameter ``dict | None`` and used to
    call ``.get`` on it directly, so only the factory path worked: any caller
    that built the generator from a config object hit an AttributeError. All
    three must produce the same degradation operator.
    """

    ACCEL: ClassVar[dict] = {
        "acceleration_type": "equispaced",
        "schedule_type": "step",
        "base_acceleration": 2.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0],
    }

    def _build(self, acceleration_config) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="channel",
            process_type="cold_diffusion",
            timesteps=28,
            acceleration_config=acceleration_config,
        )

    def _fingerprint(self, model: KSpaceColdDiffusionGenerator) -> tuple:
        process = model.kspace_process
        return (
            process.center_fraction,
            process.min_center_fraction,
            process.max_accel,
            process.base_acceleration,
            process.mask_type,
            tuple(e for _t, _n, e, _k in process.describe_ladder((256, 256))),
        )

    def test_schema_object_matches_raw_dict(self) -> None:
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        config = AccelerationConfigSchema(**self.ACCEL)
        assert self._fingerprint(self._build(config)) == self._fingerprint(self._build(self.ACCEL))

    def test_model_dump_matches_raw_dict(self) -> None:
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        dumped = AccelerationConfigSchema(**self.ACCEL).model_dump()
        assert self._fingerprint(self._build(dumped)) == self._fingerprint(self._build(self.ACCEL))

    def test_min_center_fraction_reaches_the_degradation_operator(self) -> None:
        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        model = self._build(AccelerationConfigSchema(**self.ACCEL))
        assert model.kspace_process.min_center_fraction == 0.02
        assert model.kspace_process.declared_ladder_defects((256, 256)) == []


# ---------------------------------------------------------------------------
# The default build must be constructible (regression, cluster job 8004252)
# ---------------------------------------------------------------------------


def _tiny(**kw):
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        timesteps=28,
        **kw,
    )


class TestAttentionDefaultIsBackboneAware:
    """``backbone_type`` and ``attention_type`` defaulted to an INVALID pair.

    ``backbone_type`` defaults to ``'unet'`` and ``attention_type`` defaulted to
    ``'self'``, which the unet branch rejects — so the zero-extra-kwargs build
    raised, and **22 corpus arms declaring neither knob** could not construct
    their model at all. Four of cluster job 8004252's failures were tests that
    pass neither knob and were reported as configuration errors.

    The guard itself is right and stays: an explicit unsupported request must
    fail loud (pitfall #9). What changed is that it can no longer fire on a
    value nobody asked for — "a new validation must not reject the library
    default; guard the explicit argument, not the resolved one."
    """

    def test_default_build_constructs(self) -> None:
        assert _tiny() is not None

    def test_unet_default_resolves_to_the_blocks_own_default(self) -> None:
        """``none`` is ConfigurableResidualBlock's own default, not a third answer.

        Pinning the VALUE, not just "it constructs": resolving to ``spatial`` or
        ``channel`` would also construct while silently giving the arm an
        attention mechanism its author never asked for.
        """
        import inspect

        from spectramr.models.reconstruction.unet import ConfigurableResidualBlock

        block_default = (
            inspect.signature(ConfigurableResidualBlock.__init__)
            .parameters["attention_type"]
            .default
        )
        assert block_default.value == "none"

    def test_explicit_unsupported_attention_still_raises(self) -> None:
        """The guard is intact for a value the user actually asked for."""
        with pytest.raises(ValueError, match="backbone_type='unet'"):
            _tiny(attention_type="self")

    def test_explicit_supported_attention_is_accepted(self) -> None:
        assert _tiny(attention_type="spatial") is not None

    def test_complex_unet_keeps_self_attention(self) -> None:
        """The other backbone's default is unchanged — this is not a global swap."""
        assert _tiny(backbone={"type": "complex_unet"}) is not None


# ---------------------------------------------------------------------------
# Seamless-backbone attention guard
#
# swin_diff_rec / diff_varnet / nafnet (and the two KAN twins) contain zero
# references to ``attention_type`` and absorb it via ``**kwargs``. Before this
# guard the value was validated against the registry and then discarded, so an
# arm could advertise attention it never ran (pitfall #16 facade) — measured on
# swin_diff_rec, every legal value produced a byte-identical 26.40M-parameter
# model while a bogus value still raised.
#
# The five restoration/ViT backbones joined the set on 2026-09-17, on the sweep
# the guard's comment had been waiting for: every registered attention_type
# leaves each of their parameter counts exactly unchanged, and ``dual_domain``
# -- the only one that builds extra submodules -- adds eleven carrying zero
# parameters between them. vision_mamba is still absent because it cannot be
# constructed without the ``.[mamba]`` extra, so it was never measured.
# ---------------------------------------------------------------------------

#: DC declared off. Only the unconstrained freeze loop runs without a DC operator.
_NO_DC = {
    "dc_method": "none",
    "reverse_dc": "unconstrained",
    "reverse_sampling_mode": "replace_freeze_dc",
}

_SEAMLESS = [
    "swin_diff_rec",
    "swin_diff_rec_kan",
    "diff_varnet",
    "diff_varnet_kan",
    "nafnet",
    "restormer",
    "swinir",
    "vision_transformer",
    "swin_transformer",
    "vision_mamba",
    "dit",
    "uvit",
    "hat",
    "diffit",
    "kspace_ar",
    "kspace_masked",
    "kspace_former",
    "classical_sense",
    "e2e_varnet",
    "modl",
    "score_mri",
    "sense_combined_unet",
]

#: What a seamless backbone needs beyond the shared kwargs: the classical solver has no defaults.
_UNROLLED_SEAT = {
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
    "kspace_log_scaled": False,
}
_SEAMLESS_KWARGS = {
    "classical_sense": {
        "classical_regularization": "none",
        "classical_num_iterations": 2,
        "kspace_log_scaled": False,
    },
    "e2e_varnet": {
        **_UNROLLED_SEAT,
        "e2e_varnet_num_cascades": 1,
        "e2e_varnet_chans": 2,
        "e2e_varnet_pools": 1,
        "e2e_varnet_sens_chans": 2,
        "e2e_varnet_sens_pools": 1,
    },
    "sense_combined_unet": {
        **_UNROLLED_SEAT,
        # The anchor needs a line acquisition with an always-acquired centre.
        "acceleration_type": "density_nested",
        "mask_direction": "phase",
        "phase_encode_axis": -1,
    },
    "modl": {
        **_UNROLLED_SEAT,
        "modl_num_unrolls": 1,
        "modl_cg_iterations": 1,
        "modl_features": 2,
        "modl_layers": 2,
    },
    "score_mri": {
        "kspace_log_scaled": False,
        "score_mri_sigma_min": 0.01,
        "score_mri_sigma_max": 5.0,
        "score_mri_num_steps": 2,
        "score_mri_snr": 0.16,
        "score_mri_corrector_steps": 1,
        "score_mri_dc_weight": 1.0,
        "score_mri_seed": 0,
        "score_mri_channel_mult": [1, 2],
    },
}

#: Names in ``_SEAMLESS`` that cannot be CONSTRUCTED in this environment, so the
#: build-side cases below skip them while the raise-side cases still run: the
#: mamba pair needs the ``.[mamba]`` extra (deliberately outside ``[dev]``).
_SEAMLESS_UNBUILDABLE = {"vision_mamba"}

#: Line-token backbones have no image-domain view, and the classical solver reads k-space.
_PURE_KSPACE_ONLY = {"kspace_ar", "kspace_masked", "classical_sense", "score_mri"}

#: Seamless backbones that never read the timestep: the generator refuses to build on them.
_TIME_BLIND = {"restormer", "swinir", "vision_transformer", "swin_transformer"}
_TIME_BLIND_MATCH = "never reads the diffusion timestep"


@pytest.mark.parametrize("backbone", _SEAMLESS)
@pytest.mark.parametrize("attention", ["self", "channel", "dual_domain", "kan_dual_domain"])
def test_seamless_backbone_rejects_non_none_attention(backbone, attention):
    """A backbone with no attention seam must RAISE rather than silently drop
    the request. The message has to name 'none' (the fix) and 'complex_unet'
    (where the seam actually lives), so the user can act without grepping."""
    match = _TIME_BLIND_MATCH if backbone in _TIME_BLIND else "no attention seam"
    with pytest.raises(ValueError, match=match):
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            **to_node({"backbone_type": backbone, **_SEAMLESS_KWARGS.get(backbone, {})}),
            attention_type=attention,
            force_pure_kspace=backbone in _PURE_KSPACE_ONLY,
        )


@pytest.mark.parametrize("backbone", _SEAMLESS)
def test_seamless_backbone_accepts_none_attention(backbone):
    """``attention_type='none'`` is the honest declaration and must still build.
    Guarding must not make these backbones unreachable."""
    if backbone in _SEAMLESS_UNBUILDABLE:
        pytest.skip(f"{backbone} needs the .[mamba] extra to construct")
    if backbone in _TIME_BLIND:
        with pytest.raises(ValueError, match=_TIME_BLIND_MATCH):
            KSpaceColdDiffusionGenerator(
                in_channels=2, out_channels=2, backbone={"type": backbone}, attention_type="none"
            )
        return
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        **to_node({"backbone_type": backbone, **_SEAMLESS_KWARGS.get(backbone, {})}),
        attention_type="none",
        force_pure_kspace=backbone in _PURE_KSPACE_ONLY,
    )
    assert isinstance(model, nn.Module)


def test_only_the_seam_table_builds_attention():
    """complex_unet and unet own the seam; every backbone listed here has none.
    Anchors the set against attention_plan's positive table rather than a copy."""
    from spectramr.models.blocks.attention_plan import ATTENTION_SEAM, SEAM_NONE, attention_seam

    assert set(ATTENTION_SEAM) == {"complex_unet", "unet"}
    for backbone in _SEAMLESS:
        seam = attention_seam(backbone, force_pure_kspace=False, use_complex_conv=False)
        assert seam == SEAM_NONE, backbone


@pytest.mark.parametrize("backbone", _SEAMLESS)
def test_seamless_backbone_unspecified_attention_resolves_to_none(backbone):
    """ "Nobody asked" must not trip the guard. ``attention_type`` defaults to the
    None sentinel, and for a seamless backbone that has to resolve to 'none' --
    otherwise the library default ('self') would make every config that simply
    omits the knob unconstructible, which is the exact regression the unet
    branch of this resolution was written to prevent."""
    if backbone in _SEAMLESS_UNBUILDABLE:
        pytest.skip(f"{backbone} needs the .[mamba] extra to construct")
    if backbone in _TIME_BLIND:
        pytest.skip(f"{backbone} is refused as timestep-blind before attention resolves")
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        **to_node({"backbone_type": backbone, **_SEAMLESS_KWARGS.get(backbone, {})}),
        force_pure_kspace=backbone in _PURE_KSPACE_ONLY,
    )
    assert isinstance(model, nn.Module)


@pytest.mark.parametrize("backbone", ["diff_varnet", "diff_varnet_kan"])
def test_internal_dc_backbone_rejects_force_pure_kspace(backbone):
    """DiffVarNet's MaskedReplacementDataConsistency takes an IMAGE and FFTs it internally.
    ``force_pure_kspace=true`` makes FourierBridgeNetwork skip the entry ifft2c,
    so the backbone would receive k-space and DC would transform it a second
    time — data consistency enforced in the wrong domain, silently. Verified
    live that the DC layers do fire (forward-hook count), so this is a live path.
    """
    with pytest.raises(ValueError, match="force_pure_kspace"):
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            backbone={"type": backbone},
            attention_type="none",
            force_pure_kspace=True,
        )


@pytest.mark.parametrize("backbone", ["diff_varnet", "diff_varnet_kan"])
def test_internal_dc_backbone_builds_in_bridge_mode(backbone):
    """``force_pure_kspace=false`` is the correct pairing — the bridge does the
    ifft2c and the backbone gets the image-domain tensor its DC assumes."""
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        backbone={"type": backbone},
        attention_type="none",
        force_pure_kspace=False,
    )
    assert isinstance(model, nn.Module)


class TestGradCheckpointingDelegation:
    """The builder probes the GENERATOR, but the blocks live two levels down.

    ``ModelBuilder`` takes its native branch on
    ``hasattr(generator, "set_grad_checkpointing")``. The parameters are in
    ``generator.backbone.backbone`` (FourierBridgeNetwork -> ComplexUNet), so the
    call has to be forwarded or the flag is a no-op that still logs success.
    """

    @staticmethod
    def _model():
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="none",
            backbone={"type": "complex_unet"},
        )

    def test_model_builder_native_branch_is_reachable(self):
        """This attribute is the whole trigger for the non-generic path."""
        assert hasattr(self._model(), "set_grad_checkpointing")

    def test_enabling_reaches_the_complex_unet(self):
        model = self._model()
        unet = model.backbone.backbone
        assert hasattr(unet, "grad_checkpointing"), (
            "backbone.backbone is not the ComplexUNet — this test's target moved"
        )
        assert unet.grad_checkpointing is False

        model.set_grad_checkpointing(True)
        assert unet.grad_checkpointing is True

        model.set_grad_checkpointing(False)
        assert unet.grad_checkpointing is False

    def test_unsupported_backbone_raises_rather_than_no_ops(self):
        """Non-negotiable 3: a memory claim that cannot be honored must fail loud.

        Degrading here is what produced the original defect — an arm requesting
        checkpointing, receiving ~3% coverage, and OOMing with no clue why.
        """
        model = self._model()
        model.backbone.backbone = nn.Identity()  # a backbone with no such hook

        with pytest.raises(NotImplementedError, match="set_grad_checkpointing"):
            model.set_grad_checkpointing(True)

    def test_the_error_names_the_backbone_and_the_way_out(self):
        model = self._model()
        model.backbone.backbone = nn.Identity()

        with pytest.raises(NotImplementedError) as excinfo:
            model.set_grad_checkpointing(True)

        message = str(excinfo.value)
        assert "complex_unet" in message, "does not point at a backbone that works"
        assert "enable_checkpointing" in message, "does not name the knob to unset"


# ---------------------------------------------------------------------------
# The generator's own fallback concat also FFTs the maps first (#1297)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fallback_concat_prepares_smaps_and_leaves_sense_input_untouched() -> None:
    """The in-generator concat is a fourth stack-building site.

    It only fires for backbones outside ``_no_concat_backbones`` (so not for
    exp11's ``complex_unet``), but when it does it must match the strategy or
    those arms train on a different stack than the rest. Critically the raw
    ``smaps`` name must survive: ``self.sense_projector(x_out, smaps)`` further
    down is the ONE physically-correct use of the maps in the forward pass, and
    it needs them in image space.
    """
    import ast
    import inspect

    from spectramr.models.generators.kspace_cold_diffusion import (
        forward_clip,
        forward_conditioning,
        forward_dc,
        forward_inputs,
        forward_smaps,
    )

    src = "\n".join(
        inspect.getsource(f)
        for f in (
            forward_inputs.forward,
            forward_conditioning.condition_and_run,
            forward_smaps.project_smaps,
            forward_dc.apply_dc,
            forward_clip.clip_and_return,
        )
    )
    tree = ast.parse(src)

    prepared = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "prepare_smaps_for_kspace_conditioning"
    ]
    assert len(prepared) == 1

    for node in ast.walk(tree):
        is_cat = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "cat"
            and node.args
            and isinstance(node.args[0], (ast.List, ast.Tuple))
        )
        if not is_cat:
            continue
        names = [e.id for e in node.args[0].elts if isinstance(e, ast.Name)]
        if "smaps_k" in names or "smaps" in names:
            assert "smaps" not in names, "raw image-domain maps concatenated"

    # the SENSE projection still receives the untransformed maps, and its domain
    assert "self.sense_projector(x_out, smaps, log_scaled=self._kspace_log_scaled)" in src


@pytest.mark.unit
def test_the_projection_refuses_to_guess_the_kspace_domain() -> None:
    """Maps passed, ``kspace_log_scaled`` never supplied: raise before projecting (#2488)."""
    generator = KSpaceColdDiffusionGenerator(
        in_channels=4,
        out_channels=4,
        base_channels=8,
        num_layers=2,
        backbone={"type": "complex_unet"},
        attention_type="none",
        timesteps=4,
        condition_with_smaps=False,
    ).eval()
    x = torch.randn(1, 4, 16, 16)
    smaps = torch.ones(1, 2, 16, 16, dtype=torch.complex64) / 2**0.5
    with pytest.raises(ValueError, match="kspace_log_scaled was never supplied"):
        generator(
            x, torch.full((1,), 1, dtype=torch.long), smaps=smaps, mask=torch.ones(1, 1, 16, 16)
        )


class TestTheOneWidthResolver:
    """``model_expects_smaps_concat`` is the single owner of "is the stack
    doubled?" (CLAUDE.md #17).

    Four call sites used to answer it independently -- the training strategy,
    ``forward_probe``, ``energy_probe`` and ``ColdDiffusionInferenceStrategy``
    -- three by reading ``condition_with_smaps`` and the fourth
    (``_assert_trained_width``) by hard-coding ``2 * in_channels``. All four
    were wrong for the internal-DC backbones, whose declaration is honoured and
    whose backbone is still built at 1x.
    """

    @staticmethod
    def _gen(backbone_type: str):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        kwargs = {
            "in_channels": 8,
            "out_channels": 8,
            "backbone": {"type": backbone_type},
            "condition_with_smaps": True,
            "base_channels": 8,
            "num_timesteps": 4,
        }
        if backbone_type.startswith("diff_varnet"):
            # diff_varnet's own DC is incompatible with the pure-k-space path.
            kwargs["force_pure_kspace"] = False
        return KSpaceColdDiffusionGenerator(**kwargs)

    @staticmethod
    def _first_conv_width(model) -> int:
        """What the backbone actually accepts -- read off the built module.

        ComplexUNet's stem is a complex conv that stores complex channels, so its
        real width is twice the stored count. Other backbones publish the width
        they were built with. The bridge's repetition fusion is not on this path:
        the old search reached it first and read its width by accident.
        """
        backbone = model.backbone.backbone
        stem = getattr(backbone, "initial_conv", None)
        if stem is not None:
            return 2 * stem.in_channels
        width = getattr(backbone, "in_channels", None)
        if isinstance(width, int):
            return width
        raise AssertionError("backbone publishes no input width")

    @pytest.mark.parametrize(
        ("backbone_type", "doubled"),
        [
            ("complex_unet", True),
            ("diff_varnet", False),
            ("diff_varnet_kan", False),
        ],
    )
    def test_the_resolver_matches_the_real_backbone_width(
        self, backbone_type: str, doubled: bool
    ) -> None:
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            model_expects_smaps_concat,
        )

        model = self._gen(backbone_type)
        # Every arm here DECLARES conditioning; only the resolved answer differs.
        assert model.condition_with_smaps is True
        assert model_expects_smaps_concat(model) is doubled
        # complex_unet also carries the geometry planes; the internal-DC pair is exempt.
        expected = 16 + _GEOMETRY_WIDTH if doubled else 8
        assert self._first_conv_width(model) == expected

    def test_the_resolved_contract_outranks_the_declaration(self) -> None:
        """A stub that declares conditioning and disowns the concat resolves to
        the concat's answer -- this is the divergence every blind site missed."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            model_expects_smaps_concat,
        )

        internal_dc = SimpleNamespace(
            condition_with_smaps=True, expects_smaps_concat=False
        )
        assert model_expects_smaps_concat(internal_dc) is False
        assert model_expects_smaps_concat(internal_dc, default=True) is False

    def test_a_pre_contract_model_falls_back_to_its_declaration(self) -> None:
        """Models predating ``expects_smaps_concat`` keep their old answer; this
        is the one place in the codebase that substitution is allowed."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            model_expects_smaps_concat,
        )

        assert model_expects_smaps_concat(SimpleNamespace(condition_with_smaps=True))
        assert not model_expects_smaps_concat(
            SimpleNamespace(condition_with_smaps=False)
        )
        # ...and the declaration still outranks the caller's default, because it
        # is a real statement about the model rather than an absence.
        assert not model_expects_smaps_concat(
            SimpleNamespace(condition_with_smaps=False), default=True
        )

    def test_the_default_differs_by_call_site_and_must_be_explicit(self) -> None:
        """A model carrying neither attribute has no answer of its own.

        The probes and the inference path read ``getattr(..., False)`` before
        this resolver existed and must keep answering False; the training
        strategy concatenated unconditionally and must keep answering True.
        Collapsing the two would silently change one of them.
        """
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            model_expects_smaps_concat,
        )

        bare = SimpleNamespace()
        assert model_expects_smaps_concat(bare) is False
        assert model_expects_smaps_concat(bare, default=True) is True


class TestSampleStartTimestepForwarding:
    """``sample()`` hands the trajectory head to samplers that understand it.

    ``start_timestep`` is a cold_mri concept (#535/#1388): it starts the reverse
    trajectory at the timestep the measurement is actually degraded at instead of
    replaying the fully-degraded schedule. The posterior samplers
    (dps_posterior / pi_gdm / dds / red / pnp_admm) route through this SAME method
    and their ``sample()`` does not take it, so it is forwarded by signature
    inspection. The failure mode being pinned is the quiet one: dropping a value
    the caller explicitly set (pitfall #15).
    """

    @staticmethod
    def _generator() -> KSpaceColdDiffusionGenerator:
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
        )
        # Any non-cold name: keeps the cold_mri-only kwargs out of the way so the
        # test exercises forwarding rather than sampler construction.
        model._sampler_name = "stub_sampler"
        return model

    @staticmethod
    def _patch(monkeypatch, sampler) -> None:
        import spectramr.models.diffusion.samplers as samplers

        monkeypatch.setattr(samplers, "get_sampler", lambda name, **kw: sampler)

    @staticmethod
    def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
        measurement = torch.randn(1, 2, 16, 16)
        mask = torch.zeros(1, 1, 16, 16)
        mask[..., ::2] = 1.0
        return measurement * mask, mask

    def test_forwarded_when_the_sampler_accepts_it(self, monkeypatch) -> None:
        """A cold_mri-style sampler receives the head verbatim."""

        class Accepting:
            received: ClassVar[list] = []

            def sample(self, measurement, mask, start_timestep=None):
                Accepting.received.append(start_timestep)
                return measurement

        Accepting.received.clear()
        self._patch(monkeypatch, Accepting())
        measurement, mask = self._inputs()

        self._generator().sample(measurement, mask=mask, start_timestep=7)

        assert Accepting.received == [7]

    def test_absent_when_the_caller_did_not_ask(self, monkeypatch) -> None:
        """``None`` must not be forwarded as an explicit ``start_timestep=None``.

        The legacy call has to stay byte-for-byte identical for every sampler,
        including ones whose ``sample()`` takes no such parameter at all.
        """

        class Strict:
            seen_kwargs: ClassVar[list] = []

            def sample(self, measurement, mask, **kwargs):
                Strict.seen_kwargs.append(dict(kwargs))
                return measurement

        Strict.seen_kwargs.clear()
        self._patch(monkeypatch, Strict())
        measurement, mask = self._inputs()

        self._generator().sample(measurement, mask=mask)

        assert Strict.seen_kwargs == [{}]

    def test_unsupported_sampler_warns_instead_of_dropping(
        self, monkeypatch, caplog
    ) -> None:
        """The posterior samplers cannot honour it -- so say so, out loud.

        Silently ignoring it would leave a caller believing the trajectory was
        shortened while it still ran from the fully-degraded head.
        """
        import logging

        class Unsupported:
            def sample(self, measurement, mask):
                return measurement

        self._patch(monkeypatch, Unsupported())
        measurement, mask = self._inputs()

        with caplog.at_level(
            logging.WARNING,
            logger="spectramr.models.generators.kspace_cold_diffusion.sampling_loop",
        ):
            self._generator().sample(measurement, mask=mask, start_timestep=7)

        # ``getMessage()`` -- ``.message`` is only populated once a handler has
        # formatted the record, which is order-dependent across a wide run.
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any("start_timestep" in m for m in warnings), warnings

    def test_unsupported_sampler_still_reconstructs(self, monkeypatch) -> None:
        """Warning, not raising: an unsupported sampler must still return a result."""

        class Unsupported:
            def sample(self, measurement, mask):
                return measurement

        self._patch(monkeypatch, Unsupported())
        measurement, mask = self._inputs()

        out = self._generator().sample(measurement, mask=mask, start_timestep=7)

        assert out.shape == measurement.shape


class TestForcePureKSpaceDomainGuard:
    """``force_pure_kspace`` must be rejected for every backbone whose internal
    DC is image-domain -- not just the two in the channel-width set.

    ``FourierBridgeNetwork`` skips the entry ``ifft2c`` under the flag, so the
    inner backbone receives k-space. A backbone that then runs its own
    ``MaskedReplacementDataConsistency`` FFTs that k-space a SECOND time and enforces data
    consistency in the wrong domain. There is no shape error, so nothing
    surfaces at runtime -- the arm trains and reports metrics.

    The guard used to key on ``_INTERNAL_DC_BACKBONES``, whose membership
    answers the unrelated CHANNEL-WIDTH question, so ``swin_diff_rec`` and
    ``swin_diff_rec_kan`` -- image-domain DC, zero ``fft2c``/``torch.fft`` in
    either module -- went unchecked (CLAUDE.md #17: one owner per invariant).

    These construct nothing: the guard fires while only a ``UNetConfig``
    dataclass exists, before ``FourierBridgeNetwork`` is built.
    """

    @staticmethod
    def _kwargs(backbone_type: str) -> dict:
        return dict(
            in_channels=8,
            out_channels=8,
            base_channels=16,
            num_res_blocks=2,
            attention_type="none",
            backbone={"type": backbone_type},
            force_pure_kspace=True,
            activation="complex",
            time_embedding_dim=64,
            timesteps=28,
        )

    # One case per SHAPE the rule takes (CLAUDE.md #15): the newly-covered swin
    # backbone, its KAN sibling, and the varnet case that was already covered
    # and must not regress.
    @pytest.mark.parametrize(
        "backbone_type",
        ["swin_diff_rec", "swin_diff_rec_kan", "diff_varnet", "diff_varnet_kan"],
    )
    def test_image_domain_dc_backbone_rejects_force_pure_kspace(
        self, backbone_type: str
    ) -> None:
        with pytest.raises(ValueError, match="wrong domain"):
            KSpaceColdDiffusionGenerator(**self._kwargs(backbone_type))

    def test_domain_set_is_a_strict_superset_of_the_width_set(self) -> None:
        """The two sets answer different questions and must not be collapsed.

        If a later change makes them equal, one of the two invariants has
        silently lost its owner -- which is the state this fix repaired.
        """
        width = KSpaceColdDiffusionGenerator._INTERNAL_DC_BACKBONES
        domain = KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES
        assert width < domain
        assert {"swin_diff_rec", "swin_diff_rec_kan"} <= domain - width

    def test_kspace_native_backbone_stays_out_of_the_domain_set(self) -> None:
        """``complex_unet`` has no internal DC, so force_pure_kspace is a
        legitimate configuration for it and must not be swept up."""
        assert (
            "complex_unet"
            not in KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES
        )


class TestRepetitionFusionCapabilityProbes:
    """The two capability probes must be able to return False (#1173).

    ``rep_fusion`` used to be built unconditionally on every instance, so
    ``hasattr(gen, "rep_fusion")`` -- the test two ``diffusion.py`` call sites
    used -- was a constant ``True``. A probe that cannot fail is a facade, not a
    check (CLAUDE.md pitfall #16).

    These tests invoke the REAL property objects off the class via ``.fget``
    against a stub state, so they exercise production code without constructing
    the generator (which is heavy). The property function under test is the one
    that ships.
    """

    def test_supports_repetition_fusion_is_false_when_not_built(self) -> None:
        from types import SimpleNamespace

        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        prop = KSpaceColdDiffusionGenerator.supports_repetition_fusion
        assert prop.fget(SimpleNamespace(rep_fusion=None)) is False

    def test_supports_repetition_fusion_is_true_when_built(self) -> None:
        """PLANT: the other polarity. A probe pinned only on its False leg would
        pass against a property hardwired to return False."""
        from types import SimpleNamespace

        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        prop = KSpaceColdDiffusionGenerator.supports_repetition_fusion
        assert prop.fget(SimpleNamespace(rep_fusion=object())) is True

    def test_supports_5d_input_does_not_depend_on_rep_fusion(self) -> None:
        """The invariant the old predicate conflated (non-negotiable 17).

        5D consumption is provided by the ``FourierBridgeNetwork`` backbone and
        has nothing to do with NEX fusion, so the answer must not move when
        ``rep_fusion`` does.
        """
        from types import SimpleNamespace

        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        prop = KSpaceColdDiffusionGenerator.supports_5d_input
        without = prop.fget(SimpleNamespace(rep_fusion=None))
        with_ = prop.fget(SimpleNamespace(rep_fusion=object()))
        assert without is with_ is True

    def test_rep_fusion_is_built_only_under_a_conditional(self) -> None:
        """Structural gate: the construction must stay inside an ``if``.

        This is the regression that #1173 is: an unconditional build makes both
        probes above unanswerable no matter how they are written. Checked on the
        AST rather than by constructing the model, which the local machine
        cannot afford.
        """
        import ast
        import inspect

        from spectramr.models.generators.kspace_cold_diffusion.init_stages import process

        init = ast.parse(inspect.getsource(process.build_process)).body[0]

        # Every ComplexRepetitionFusion(...) call inside __init__ must sit under
        # an `if` that tests num_repetitions.
        guarded_calls = 0
        total_calls = 0
        for node in ast.walk(init):
            if isinstance(node, ast.If):
                cond = ast.unparse(node.test)
                if "num_repetitions" not in cond:
                    continue
                for inner in ast.walk(node):
                    if (
                        isinstance(inner, ast.Call)
                        and getattr(inner.func, "id", None) == "ComplexRepetitionFusion"
                    ):
                        guarded_calls += 1
        for node in ast.walk(init):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "ComplexRepetitionFusion"
            ):
                total_calls += 1

        assert total_calls >= 1, "construction site vanished; update this gate"
        assert guarded_calls == total_calls, (
            f"{total_calls - guarded_calls} ComplexRepetitionFusion construction(s) "
            "are not guarded by a num_repetitions conditional -- the capability "
            "probes become constants again (#1173)."
        )


class TestDeviceForwardedToUndersamplingProcess:
    """``device`` is declared, not swallowed by ``**kwargs`` (#1508).

    The parameter exists so ``resolve_generator_kwargs`` step 3d can inject the
    run's resolved device: that injection is gated on EXPLICIT acceptance
    precisely because almost every other generator declares ``**kwargs``, and
    injecting into all of them would leak an unexpected key into strict
    sub-configs. Declaring it here is what makes this the one class in the
    registry the injection reaches.
    """

    @staticmethod
    def _model(**kwargs) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="none",
            num_timesteps=8,
            **kwargs,
        )

    def test_named_explicitly_in_the_signature(self) -> None:
        """Pinned on the signature, not on behaviour: dropping the parameter
        would let ``device`` fall into ``**kwargs`` -- still constructing fine,
        still never reaching the process -- and step 3d would stop injecting it
        because the contract is read off this signature."""
        import inspect

        params = inspect.signature(KSpaceColdDiffusionGenerator.__init__).parameters
        assert "device" in params

    def test_declared_device_reaches_the_process(self) -> None:
        model = self._model(device="cuda")
        assert model.kspace_process.mask_device == torch.device("cuda")
        assert model.kspace_process.mask_generator.device.type == "cuda"

    def test_default_leaves_the_process_on_cpu(self) -> None:
        model = self._model()
        assert model.kspace_process.mask_device is None
        assert model.kspace_process.mask_generator.device.type == "cpu"


# ---------------------------------------------------------------------------
# DC noise levels are wired; dc_weight is inert under hard (#1525)
# ---------------------------------------------------------------------------


def _dc_generator(**dc_kwargs):
    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=16,
        num_layers=2,
        attention_type="none",
        **dc_kwargs,
    )


def test_hard_dc_layer_receives_the_declared_noise_levels():
    """Before #1525 these never arrived: the layer was built with a bare ``()``."""
    from spectramr.infrastructure.physics.data_consistency import HardDataConsistency

    model = _dc_generator(
        dc_method="hard", train_noise_level=0.077, eval_noise_level=0.033
    )
    assert isinstance(model.dc_layer, HardDataConsistency)
    assert model.dc_layer.train_noise_level == pytest.approx(0.077)
    assert model.dc_layer.eval_noise_level == pytest.approx(0.033)


def test_hard_dc_noise_levels_default_to_zero():
    """Hard DC holds the acquired lines as measured unless an arm asks for noise
    (``6a00bc55c``): an absolute level on log1p k-space randomises their phase."""
    model = _dc_generator(dc_method="hard")
    assert model.dc_layer.train_noise_level == 0.0
    assert model.dc_layer.eval_noise_level == 0.0


def test_hard_dc_ignores_dc_weight_by_construction():
    """``dc_weight`` is inert under ``hard`` -- and MUST stay that way.

    Honouring it would silently convert hard DC (which REPLACES the acquired
    bins) into soft DC (which blends toward them). The layer is asserted to be
    byte-identical across two very different declared weights.
    """
    import torch

    a = _dc_generator(dc_method="hard", dc_weight=0.5)
    b = _dc_generator(dc_method="hard", dc_weight=42.0)
    assert type(a.dc_layer) is type(b.dc_layer)
    assert not any(p.requires_grad for p in a.dc_layer.parameters())
    assert list(a.dc_layer.parameters()) == list(b.dc_layer.parameters()) == []

    recon = torch.randn(1, 2, 8, 8)
    obs = torch.randn(1, 2, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., ::2] = 1.0
    torch.manual_seed(0)
    out_a = a.dc_layer(recon, obs, mask, is_kspace_domain=True)
    torch.manual_seed(0)
    out_b = b.dc_layer(recon, obs, mask, is_kspace_domain=True)
    assert torch.equal(out_a, out_b), "dc_weight changed hard DC's output"


def test_unsupported_noise_type_raises_through_the_generator():
    """No silent fallback: an unreachable noise model must not degrade to Gaussian."""
    with pytest.raises(ValueError, match="unsupported noise_type"):
        _dc_generator(dc_method="hard", noise_type="rician")


# --------------------------------------------------------------------------
# `return_pre_dc`: exposing the pre-data-consistency proposal in eval mode.
#
# Under `dc_method: hard` the reverse process never evaluates the model at t=0,
# and after DC at t=0 every bin is acquired, so the output IS the measurement.
# The only measurable thing at the terminal rung is the proposal the network
# makes BEFORE data consistency overwrites it -- which is also the only place a
# gradient exists there (`lambda_pre_dc_kspace`). These pin that the flag hands
# back that proposal and not the post-DC output, because the post-DC output
# would score as a flawless reconstruction while measuring nothing.
#
# `eval_noise_level=0.0` throughout: hard DC otherwise adds N(0, 0.005) to the
# measurement in eval, which makes these comparisons non-deterministic (#1689).
# --------------------------------------------------------------------------


def _pre_dc_generator():
    # The forward passes sensitivity maps, so the coil projection needs the k-space
    # domain (#2488); these tests feed linear k-space.
    return _dc_generator(dc_method="hard", eval_noise_level=0.0, kspace_log_scaled=False).eval()


def _pre_dc_forward_kwargs(x: torch.Tensor) -> dict:
    kwargs = _measurement_kwargs(x)
    kwargs["mask"] = torch.ones_like(kwargs["mask"])  # t=0: every bin acquired
    kwargs["kspace_measured"] = torch.randn_like(x)
    kwargs["sensitivity_maps"] = torch.randn_like(x)
    return kwargs


def test_return_pre_dc_is_keyword_only_so_a_typo_cannot_vanish_into_kwargs():
    import inspect

    param = inspect.signature(KSpaceColdDiffusionGenerator.forward).parameters[
        "return_pre_dc"
    ]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is False


def test_generator_declares_that_it_exposes_pre_dc():
    # The probe reads this off the CLASS to decide whether to emit its metric
    # keys; `train.py:_all_reduce_val_metrics` packs sorted keys positionally,
    # so that decision has to be rank-invariant.
    assert KSpaceColdDiffusionGenerator.exposes_pre_dc is True


class _ZeroBackbone(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return x.new_zeros(x.shape[0], self.channels, *x.shape[2:])


@pytest.mark.parametrize(("backbone_type", "pure"), [("unet", False), ("complex_unet", True)])
def test_output_residual_input_returns_the_measured_coils_when_the_backbone_is_silent(
    backbone_type: str, pure: bool
):
    model = _dc_generator(
        dc_method="hard",
        kspace_log_scaled=False,
        backbone={"type": backbone_type},
        force_pure_kspace=pure,
        output_residual="input",
    ).eval()
    bridge = model.backbone
    bridge.backbone = _ZeroBackbone(bridge.config.out_channels)
    x = torch.randn(2, bridge.config.in_channels, 16, 16)
    out = bridge(x)
    torch.testing.assert_close(out, x[:, : out.shape[1]], atol=1e-5, rtol=0)


def test_a_checkpoint_does_not_load_across_output_residual():
    from spectramr.domain.exceptions import ConfigurationError

    kwargs = {"dc_method": "hard", "kspace_log_scaled": False, "backbone": {"type": "complex_unet"}}
    plain = _dc_generator(**kwargs)
    residual = _dc_generator(**kwargs, output_residual="input")
    with pytest.raises(ConfigurationError, match="output_residual='none'"):
        residual.load_state_dict(plain.state_dict())
    with pytest.raises(ConfigurationError, match="output_residual='input'"):
        plain.load_state_dict(residual.state_dict())
    residual.load_state_dict(_dc_generator(**kwargs, output_residual="input").state_dict())


def test_eval_forward_without_the_flag_still_returns_a_bare_tensor():
    model = _pre_dc_generator()
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        out = model(x, torch.zeros(1, dtype=torch.long), **_pre_dc_forward_kwargs(x))
    assert isinstance(out, torch.Tensor)


def test_eval_forward_with_the_flag_returns_the_pair():
    model = _pre_dc_generator()
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        out = model(
            x,
            torch.zeros(1, dtype=torch.long),
            return_pre_dc=True,
            **_pre_dc_forward_kwargs(x),
        )
    assert isinstance(out, tuple) and len(out) == 2
    assert all(isinstance(t, torch.Tensor) for t in out)


def test_pre_dc_element_is_not_the_post_dc_output():
    """The pin that matters: element [1] must be the proposal, not the result.

    With every bin acquired, hard DC replaces the whole prediction, so the two
    are numerically far apart. Returning `x_out` twice -- the plausible wiring
    mistake -- makes this assertion fail.
    """
    model = _pre_dc_generator()
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        post_dc, pre_dc = model(
            x,
            torch.zeros(1, dtype=torch.long),
            return_pre_dc=True,
            **_pre_dc_forward_kwargs(x),
        )
    assert pre_dc is not post_dc
    assert not torch.allclose(pre_dc, post_dc), (
        "pre-DC and post-DC are identical; the probe would report the "
        "measurement back to itself as a perfect reconstruction"
    )


def test_post_dc_at_t0_reproduces_the_measurement_but_pre_dc_does_not():
    """Names what each element means, rather than only that they differ.

    At t=0 with a full mask, hard DC writes the measurement into every bin, so
    the post-DC output IS the measurement. The pre-DC proposal is the network's
    own answer and is not. This is what makes the terminal rung unmeasurable
    post-DC and measurable pre-DC.
    """
    model = _pre_dc_generator()
    x = torch.randn(1, 2, 16, 16)
    kwargs = _pre_dc_forward_kwargs(x)
    measured = kwargs["kspace_measured"]
    with torch.no_grad():
        post_dc, pre_dc = model(
            x, torch.zeros(1, dtype=torch.long), return_pre_dc=True, **kwargs
        )
    post_err = (post_dc - measured).abs().max()
    pre_err = (pre_dc - measured).abs().max()
    assert post_err < pre_err, (
        f"post-DC should track the measurement more closely than the raw "
        f"proposal does (post={post_err:.4g}, pre={pre_err:.4g})"
    )


def test_training_mode_still_returns_the_pair_without_the_flag():
    """The pre-existing training contract is unchanged by the new keyword."""
    model = _dc_generator(dc_method="hard", eval_noise_level=0.0, kspace_log_scaled=False).train()
    x = torch.randn(1, 2, 16, 16)
    out = model(x, torch.zeros(1, dtype=torch.long), **_pre_dc_forward_kwargs(x))
    assert isinstance(out, tuple) and len(out) == 2


class TestSamplerDeterminismKnobs:
    """``sampler_sigma`` / ``sampler_seed`` / ``selection_rule`` model_kwargs (issue #1286).

    Read, validated at BUILD, stamped on the generator, and -- the half that was
    missing -- forwarded to the ``cold_mri`` sampler so the reverse loop runs at
    the sigma the YAML declares. ``seed_offset`` (the validation ensemble's
    per-member stream) follows ``start_timestep``'s forwarding rule, except that a
    non-zero offset the sampler cannot take RAISES.
    """

    @staticmethod
    def _build(**kw) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            kspace_log_scaled=False,
            **kw,
        )

    @staticmethod
    def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
        measurement = torch.randn(1, 2, 16, 16)
        mask = torch.zeros(1, 1, 16, 16)
        mask[..., ::2] = 1.0
        return measurement * mask, mask

    def test_defaults_are_the_deterministic_sampler(self) -> None:
        model = self._build()
        assert model.sampler_sigma == 0.0
        assert model.sampler_seed is None
        assert model._selection_rule == "fixed"

    def test_knobs_are_read_and_stamped(self) -> None:
        model = self._build(sampler_sigma=0.2, sampler_seed=5)
        assert model.sampler_sigma == pytest.approx(0.2)
        assert model.sampler_seed == 5

    def test_negative_sigma_raises_at_build(self) -> None:
        with pytest.raises(ValueError, match="sampler_sigma"):
            self._build(sampler_sigma=-0.1)

    def test_unknown_selection_rule_raises_at_build(self) -> None:
        with pytest.raises(ValueError, match="selection_rule"):
            self._build(selection_rule="greedy")

    def test_knobs_reach_get_sampler_on_the_cold_mri_path(self, monkeypatch) -> None:
        """The planted #1286 shape: the values must be IN the kwargs the registry gets."""
        import spectramr.models.diffusion.samplers as samplers

        seen: dict = {}

        class _Sampler:
            def sample(self, measurement, mask, **kwargs):
                return measurement

        def _fake_get_sampler(name, **kwargs):
            seen["name"] = name
            seen.update(kwargs)
            return _Sampler()

        monkeypatch.setattr(samplers, "get_sampler", _fake_get_sampler)
        measurement, mask = self._inputs()

        self._build(sampler_sigma=0.3, sampler_seed=9).sample(measurement, mask=mask)

        assert seen["name"] == "cold_mri"
        assert seen["sampler_sigma"] == pytest.approx(0.3)
        assert seen["sampler_seed"] == 9
        assert seen["selection_rule"] == "fixed"

    def test_seed_offset_is_forwarded_when_the_sampler_declares_it(self, monkeypatch) -> None:
        import spectramr.models.diffusion.samplers as samplers

        received: list = []

        class Accepting:
            def sample(self, measurement, mask, seed_offset=0):
                received.append(seed_offset)
                return measurement

        monkeypatch.setattr(samplers, "get_sampler", lambda name, **kw: Accepting())
        measurement, mask = self._inputs()

        self._build().sample(measurement, mask=mask, seed_offset=2)

        assert received == [2]

    def test_a_zero_offset_is_never_forwarded(self, monkeypatch) -> None:
        """Member 0 and every single-sample call stay the legacy call, byte for byte."""
        import spectramr.models.diffusion.samplers as samplers

        seen: list = []

        class Strict:
            def sample(self, measurement, mask, **kwargs):
                seen.append(dict(kwargs))
                return measurement

        monkeypatch.setattr(samplers, "get_sampler", lambda name, **kw: Strict())
        measurement, mask = self._inputs()
        model = self._build()

        model.sample(measurement, mask=mask)
        model.sample(measurement, mask=mask, seed_offset=0)

        assert seen == [{}, {}]

    def test_a_nonzero_offset_the_sampler_cannot_take_raises(self, monkeypatch) -> None:
        """Warning here would make member 1 replay member 0's stream in silence."""
        import spectramr.models.diffusion.samplers as samplers

        class Legacy:
            def sample(self, measurement, mask, start_timestep=None):
                return measurement

        monkeypatch.setattr(samplers, "get_sampler", lambda name, **kw: Legacy())
        measurement, mask = self._inputs()

        with pytest.raises(ValueError, match="seed_offset"):
            self._build().sample(measurement, mask=mask, seed_offset=1)


# ─────────────────────────────────────────────────────────────────────────────
# Every attention_type the dispatch builds must be able to LEAVE its identity.
#
# The #471 wrapper made all eight blocks start at rho = 1.000; three of them
# (self / kernelized / sparse) already zero-initialised their own output
# projection, and the product of the two mechanisms is a fixed point with zero
# gradient everywhere. This test drives the production dispatch rather than a
# hand-composed wrapper, because that composition is what the arms build.
# ─────────────────────────────────────────────────────────────────────────────

# One case per attention_type the dispatch can build, not a sample: the saddle was
# a property of the COMPOSITION, so a type is only covered once it has been watched
# training off its own initialisation (non-negotiable 15).
_DISPATCH_ATTENTION_TYPES = [
    "self",
    "kernelized",
    "sparse",
    "channel",
    "dual_domain",
    "wavelet_freq",
    "kan_dual_domain",
    "null_space_dual_domain",
]


@pytest.mark.parametrize("attention_type", _DISPATCH_ATTENTION_TYPES)
def test_dispatch_attention_trains_off_its_identity_init(attention_type: str) -> None:
    """gamma must move on backward 1 and the inner block must train on backward 2."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceDownsampleBlock,
    )

    torch.manual_seed(0)
    block = KSpaceDownsampleBlock(
        64,
        64,
        attention_type=attention_type,
        time_embedding_dim=256,
        feature_domain="kspace",
    )
    attention = block.attention
    opt = torch.optim.AdamW(block.parameters(), lr=1e-2)
    target = torch.randn(1, 64, 16, 16)

    acquisition = torch.zeros(1, 1, 32, 32)
    acquisition[..., ::4] = 1.0
    acquisition[..., 14:18] = 1.0

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        out, _ = block(torch.randn(1, 64, 32, 32), torch.randn(1, 256), acquisition)
        ((out - target) ** 2).mean().backward()
        opt.step()

    step()
    assert attention.gamma.grad.abs().item() > 0.0, (
        f"attention_type={attention_type!r} gives gamma no gradient: the arm is "
        "bit-identical to attention_none for the whole run"
    )
    step()
    inner_grad = max(
        0.0 if p.grad is None else p.grad.abs().max().item()
        for p in attention.inner.parameters()
    )
    assert inner_grad > 0.0, (
        f"attention_type={attention_type!r} never delivers gradient to its own "
        "parameters, so the mechanism the arm varies is never learned"
    )


def test_dispatch_opts_the_three_blocks_out_of_their_own_zero_init() -> None:
    """The election itself (non-negotiable 17), not just its effect.

    Asserting only "gamma trains" would stay green if someone restored the
    second mechanism and compensated elsewhere; this pins which owner won.
    """
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceDownsampleBlock,
        KSpaceUpsampleBlock,
    )

    for attention_type, proj_attr in [
        ("self", "proj"),
        ("kernelized", "out_proj"),
        ("sparse", "proj"),
    ]:
        for builder, args in [(KSpaceDownsampleBlock, (64, 64)), (KSpaceUpsampleBlock, (64, 64))]:
            block = builder(
                *args,
                attention_type=attention_type,
                time_embedding_dim=256,
                feature_domain="kspace",
            )
            proj = getattr(block.attention.inner, proj_attr)
            # A real Linear holds `weight`; a ComplexConv2d holds `weight_real` and `weight_imag`.
            mass = sum(p.abs().sum().item() for p in proj.parameters() if p.dim() > 1)
            assert mass > 0.0, (
                f"{builder.__name__}/{attention_type}: the block still zero-inits its "
                "own output projection under IdentityAtInitAttention"
            )


# ─────────────────────────────────────────────────────────────────────────────
# null_space_dual_domain is REACHED and FED, not merely registered (#16)
#
# The block raises without a mask, and the reverse sampler re-enters
# ``forward(x_t, t)`` with no kwargs at all -- the same hole the S-map stash was
# opened for. Registering the type and threading the training forward would
# still leave every validation event dead, so both paths are observed here.
# ─────────────────────────────────────────────────────────────────────────────


def _null_space_generator(size: int = 32):
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=16,
        num_res_blocks=4,
        attention_type="null_space_dual_domain",
        backbone={"type": "complex_unet"},
        force_pure_kspace=True,
        activation="complex",
        time_embedding_dim=64,
        timesteps=8,
        sampling_steps=8,
        dc_method="hard",
        reverse_sampling_mode="replace_freeze_dc",
        kspace_log_scaled=False,
        base_acceleration=1.0,
        max_acceleration=8.0,
    ).eval()


def _spy_on_null_space_blocks(generator) -> list:
    """Record the (feature grid, mask) every null-space block is called with."""
    from spectramr.models.blocks.null_space_attention import NullSpaceDualDomainAttention

    calls: list = []
    for module in generator.modules():
        if isinstance(module, NullSpaceDualDomainAttention):
            module.register_forward_pre_hook(
                lambda mod, args, kwargs, sink=calls: sink.append(
                    (tuple(args[0].shape[-2:]), kwargs.get("mask"))
                ),
                with_kwargs=True,
            )
    return calls


def _acquisition(size: int):
    mask = torch.zeros(1, 1, size, size)
    mask[..., ::4] = 1.0
    mask[..., size // 2 - 2 : size // 2 + 2] = 1.0
    return mask, torch.randn(1, 4, size, size, dtype=torch.complex64)


def test_null_space_blocks_are_built_and_fed_on_the_training_forward() -> None:
    size = 32
    generator = _null_space_generator(size)
    calls = _spy_on_null_space_blocks(generator)
    mask, smaps = _acquisition(size)
    x = torch.randn(1, 8, size, size)

    with torch.no_grad():
        generator(
            x,
            timesteps=torch.full((1,), 3, dtype=torch.long),
            mask=mask,
            kspace_measured=x * mask,
            smaps=smaps,
        )

    assert calls, "no null-space block ran: the dispatch built something else"
    assert all(m is not None for _, m in calls), "a block ran without its mask"
    # The encoder downsamples by center-cropping k-space, so the blocks must see
    # more than one grid while the mask stays full-resolution for all of them.
    assert len({grid for grid, _ in calls}) > 1
    assert {tuple(m.shape[-2:]) for _, m in calls} == {(size, size)}


def test_the_reverse_sampler_still_feeds_the_mask_and_restores_the_stash() -> None:
    """The bare ``(x, t)`` re-entry is where a forward-signature-only route dies."""
    size = 32
    generator = _null_space_generator(size)
    calls = _spy_on_null_space_blocks(generator)
    mask, smaps = _acquisition(size)
    generator.set_current_smaps(smaps)

    with torch.no_grad():
        generator.sample(torch.randn(1, 8, size, size) * mask, mask=mask, inference_timesteps=3)

    assert calls, "no null-space block ran during reverse sampling"
    assert all(m is not None for _, m in calls), "a reverse step ran without the mask"
    assert generator._current_mask is None, "sample() must restore the previous stash"


#: The smallest arm that builds the ``complex_unet`` decoder these two classes
#: exercise. Module level rather than a class attribute so the two share one.
_BAND_BASE = {
    "in_channels": 4,
    "out_channels": 4,
    "base_channels": 8,
    "num_layers": 2,
    "attention_type": "none",
    "force_pure_kspace": True,
    "backbone": {"type": "complex_unet"},
    "condition_with_smaps": False,
    "use_dc": False,
    "kspace_log_scaled": False,
    "num_timesteps": 29,
}


class TestRadialBandTokensPlumbing:
    """The token bank reaches the decoder, and refuses a backbone without the seam.

    The reverse sampler calls ``model(x, t)`` bare, which is what leaves the
    generator's own DC layer inert at validation. This mechanism is rung-indexed
    rather than mask-indexed precisely so that call still carries what it needs,
    and that is asserted here rather than argued.
    """

    def _generator(self, **extra):
        torch.manual_seed(0)
        return KSpaceColdDiffusionGenerator(**_BAND_BASE, **extra).eval()

    def _tokens(self, model):
        return model.backbone.backbone.radial_band_tokens

    def test_the_knob_is_off_by_default(self):
        assert self._tokens(self._generator()) is None

    def test_the_rung_count_is_derived_from_the_process_not_declared(self):
        """One owner: ``training.diffusion.timesteps`` already states how many rungs exist."""
        assert self._tokens(self._generator(radial_band_tokens_bands=8)).n_rungs == 29

    def test_declaring_the_rung_count_raises(self):
        with pytest.raises(ValueError, match="derived from the process"):
            self._generator(radial_band_tokens_bands=8, radial_band_tokens_rungs=29)

    def test_a_misspelled_knob_raises_at_the_generator(self):
        """Planted: ``**kwargs`` plus no OPTION_SCHEMA means nothing else sees it."""
        with pytest.raises(ValueError, match="Unrecognised radial band token"):
            self._generator(radial_band_tokens_bnads=8)

    @pytest.mark.parametrize(
        "extra",
        [
            {"backbone": {"type": "unet"}, "attention_type": "none"},
            {"force_pure_kspace": False},
        ],
    )
    def test_a_backbone_without_the_seam_raises(self, extra):
        with pytest.raises(ValueError, match="radial_band_tokens_bands"):
            torch.manual_seed(0)
            KSpaceColdDiffusionGenerator(**{**_BAND_BASE, **extra}, radial_band_tokens_bands=8)

    def test_it_fires_on_the_bare_reverse_loop_call(self):
        """The reverse loop's call -- ``(x, t)`` plus only the current support --
        is where the reported numbers come from; no measurement reaches it."""
        model = self._generator(radial_band_tokens_bands=8)
        fired: list[int] = []
        self._tokens(model).register_forward_hook(lambda m, i, o: fired.append(int(i[1][0])))
        with torch.no_grad():
            model(
                torch.randn(1, 4, 32, 32),
                torch.full((1,), 22, dtype=torch.long),
                mask=torch.ones(1, 1, 32, 32),
            )
        assert len(fired) == len(model.backbone.backbone.ups)
        assert set(fired) == {22}, "the rung must be the timestep the sampler passed"

    def test_an_armed_arm_reproduces_its_control_at_initialisation(self):
        x, t = torch.randn(1, 4, 32, 32), torch.tensor([7])
        mask = torch.ones(1, 1, 32, 32)
        with torch.no_grad():
            control = self._generator()(x, t, mask=mask)
            armed = self._generator(radial_band_tokens_bands=8)(x, t, mask=mask)
        assert torch.equal(control, armed)


class TestRadialBandGainTimestepConditioning:
    """The gain's timestep half was declared by the class and never passed.

    ``RadialBandGain`` accepts ``time_embed_dim`` and ``band_gains`` consumes a
    ``time_embedding``, but the generator built it with neither, so the advertised
    ``[annulus x timestep]`` conditioning ran as ``[annulus]`` whatever an arm
    asked for.
    """

    def _generator(self, **extra):
        torch.manual_seed(0)
        return KSpaceColdDiffusionGenerator(**_BAND_BASE, **extra).eval()

    def test_the_width_is_zero_unless_an_arm_declares_it(self):
        """No existing arm moves: absent still means the per-annulus scalar."""
        assert self._generator(radial_band_gain_bands=8).radial_band_gain.time_embed_dim == 0

    def test_declaring_the_width_builds_a_time_conditioned_gain(self):
        model = self._generator(radial_band_gain_bands=8, radial_band_gain_time_embed_dim=32)
        assert model.radial_band_gain.time_embed_dim == 32

    def test_the_embedding_actually_reaches_band_gains(self):
        """Observed at the seam: the class already raises on a missing embedding,
        so the thing worth asserting is that one arrives at all."""
        model = self._generator(radial_band_gain_bands=8, radial_band_gain_time_embed_dim=32)
        seen: list[bool] = []
        inner = model.radial_band_gain.band_gains

        def spy(kspace, time_embedding=None):
            seen.append(time_embedding is not None and time_embedding.shape[-1] == 32)
            return inner(kspace, time_embedding)

        model.radial_band_gain.band_gains = spy
        with torch.no_grad():
            model(torch.randn(1, 4, 32, 32), torch.tensor([3]), mask=torch.ones(1, 1, 32, 32))
        assert seen == [True]

    def test_a_time_conditioned_gain_still_reproduces_its_control_at_init(self):
        """``gamma`` is still zero, so the A/B stays attributable."""
        x, t = torch.randn(1, 4, 32, 32), torch.tensor([3])
        mask = torch.ones(1, 1, 32, 32)
        with torch.no_grad():
            control = self._generator()(x, t, mask=mask)
            gained = self._generator(radial_band_gain_bands=8, radial_band_gain_time_embed_dim=32)(
                x, t, mask=mask
            )
        assert torch.allclose(control, gained, atol=1e-6)


# ── the phase-safe attention query must carry both halves ────────────────────
class TestPhaseSafeGuidanceLayout:
    """The bridge's guidance is interleaved, like everything else it feeds.

    It was built as a BLOCKED ``[Re...,Im...]`` stack while
    ``PhaseSafeDualAttention`` reads ``0::2``/``1::2``. With S-map conditioning
    the stack is twice the value width, so the truncation to the value's channel
    count kept exactly the real parts and dropped every imaginary one — the
    query was ``Re(ifft2c(x))`` and nothing else, with no shape error to show
    for it. All nine ``attention_type: dual_domain`` arms take this path.
    """

    @staticmethod
    def _query_on_the_control_arm():
        import contextlib

        import torch as _t

        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

        arm = "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml"
        cfg = TrainingSettings.from_yaml(arm)
        _t.manual_seed(0)
        gen = ModelBuilder(config=cfg, device="cpu").build_generator().validate().build()
        gen = gen["generator"].eval()
        attention = getattr(gen.backbone, "phase_safe_attention", None)
        assert attention is not None, "the dual_domain arm lost its bridge attention"
        captured: dict[str, object] = {}
        attention.register_forward_pre_hook(
            lambda m, i: captured.update(q=i[1].detach().clone())
        )
        channels = cfg.model.in_channels
        # The post-backbone DC guard fires later; the query is already captured.
        with _t.no_grad(), contextlib.suppress(Exception):
            gen(
                _t.randn(1, channels, 64, 64),
                _t.zeros(1, dtype=_t.long),
                sensitivity_maps=_t.randn(1, max(channels // 2, 1), 64, 64, dtype=_t.complex64),
                mask=_t.ones(1, 1, 64, 64),
                # The control arm is contrast-conditioned; without an index forward raises first.
                contrast_idx=_t.zeros(1, dtype=_t.long),
            )
        assert "q" in captured, "the attention never fired"
        return captured["q"]

    def test_the_query_carries_the_imaginary_half(self):
        query = self._query_on_the_control_arm()
        assert float(query[:, 1::2].abs().sum()) > 1.0, (
            "the odd (imaginary) channels are empty; the guidance is blocked again"
        )

    def test_the_query_still_carries_the_real_half(self):
        """Guards the check above from passing on a query that lost the real part."""
        query = self._query_on_the_control_arm()
        assert float(query[:, 0::2].abs().sum()) > 1.0

    def test_the_guidance_is_built_with_the_layout_ssot(self):
        import inspect

        from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge import (
            forward_backbone,
            forward_finish,
            forward_prepare,
        )

        src = "".join(
            inspect.getsource(f)
            for f in (
                forward_prepare.forward,
                forward_backbone.run_backbone,
                forward_finish.finish_forward,
            )
        )
        assert "complex_to_interleaved(spatial_complex)" in src
        assert "torch.cat([spatial_complex.real, spatial_complex.imag], dim=1)" not in src


_T_SCALES: list[str | None] = [None, "integer", "horizon_band"]


class TestTimestepScaleCheckpointGuard:
    """A checkpoint fitted to one timestep scale must not load under the other (#2315)."""

    @staticmethod
    def _build(scale=None):
        kwargs = {
            "in_channels": 2,
            "out_channels": 2,
            "base_channels": 8,
            "num_layers": 2,
            "attention_type": "none",
            "backbone": {"type": "complex_unet"},
        }
        if scale is not None:
            kwargs["timestep_embedding_scale"] = scale
        torch.manual_seed(0)
        return KSpaceColdDiffusionGenerator(**kwargs)

    @pytest.mark.parametrize("scale", _T_SCALES)
    def test_same_scale_round_trips(self, scale):
        state = self._build(scale).state_dict()
        self._build(scale).load_state_dict(state)

    @pytest.mark.parametrize(
        ("saved", "built"),
        [(a, b) for a in _T_SCALES for b in _T_SCALES if a != b],
    )
    def test_every_cross_scale_load_is_refused(self, saved, built):
        """All six ordered pairs, including the two a boolean marker cannot tell apart."""
        state = self._build(saved).state_dict()
        with pytest.raises(
            ValueError, match=f"trained with timestep_embedding_scale='{saved or 'unit_interval'}'"
        ):
            self._build(built).load_state_dict(state)

    def test_integer_checkpoints_keep_their_marker_name(self):
        """Checkpoints written before the third scale existed must still resolve."""
        assert "timestep_embedding_scale_integer" in self._build("integer").state_dict()

    def test_two_markers_in_one_checkpoint_raise(self):
        state = self._build("integer").state_dict()
        state["timestep_embedding_scale_horizon_band"] = torch.ones(1)
        with pytest.raises(ValueError, match="more than one timestep-scale marker"):
            self._build("integer").load_state_dict(state)

    def test_the_default_scale_is_marked_too(self):
        """Absence means a checkpoint saved before the marker, so the default is recorded."""
        keys = [k for k in self._build().state_dict() if "timestep_embedding_scale" in k]
        assert keys == ["timestep_embedding_scale_unit_interval"]

    def test_a_dotted_key_under_the_marker_prefix_is_not_a_marker(self):
        state = self._build("integer").state_dict()
        state["timestep_embedding_scale_horizon_band.weight"] = torch.ones(1)
        self._build("integer").load_state_dict(state, strict=False)


class TestFactMarkers:
    """One reader of a fact's markers, shared by the scale and units guards."""

    def test_dotted_remainders_are_not_markers(self):
        from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import fact_markers

        state = {"p.network_kspace_units_noise": 0, "p.network_kspace_units_x.weight": 0, "q": 0}
        assert fact_markers(state, "p.", "network_kspace_units_") == ["noise"]

    def test_both_residual_markers_are_refused(self):
        from spectramr.domain.exceptions import ConfigurationError

        gen = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            backbone={"type": "complex_unet"},
        )
        state = gen.state_dict()
        state["output_residual_input"] = torch.ones(1)
        state["output_residual_none"] = torch.ones(1)
        with pytest.raises(ConfigurationError, match="both output_residual markers"):
            gen.load_state_dict(state)


@pytest.mark.parametrize("log_scaled", [True, False])
def test_an_off_grid_process_is_told_whether_the_plane_is_compressed(log_scaled: bool):
    """#2341: NUFFT resampling does not commute with log1p, so the flag must arrive."""
    gen = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        features=(8, 16),
        force_pure_kspace=True,
        attention_type="none",
        use_dc=False,
        kspace_log_scaled=log_scaled,
        condition_with_smaps=False,
        timesteps=4,
        num_timesteps=4,
        process={
            "type": "golden_angle_spokes",
            "params": {"num_spokes": 128, "samples_per_spoke": 64},
        },
        image_size=32,
        **_NO_DC,
        acceleration_config={"acceleration_range": [1.0, 2.0, 4.0, 16.0]},
    )
    assert gen.kspace_process.kspace_log_scaled is log_scaled


class TestContrastStashScope:
    """A training forward's contrast must not condition a later call that carries none (#2435)."""

    _KW: ClassVar[dict] = {
        "in_channels": 4,
        "out_channels": 4,
        "features": (8, 16),
        "force_pure_kspace": True,
        "attention_type": "none",
        "use_dc": False,
        "kspace_log_scaled": False,
        "condition_with_smaps": False,
        "num_contrasts": 3,
        "timesteps": 4,
    }

    def _gen_and_spy(self):
        torch.manual_seed(0)
        gen = KSpaceColdDiffusionGenerator(**self._KW).eval()
        fired: list[tuple[int, ...]] = []
        gen.contrast_embedding.register_forward_hook(lambda m, i, o: fired.append(tuple(o.shape)))
        return gen, fired

    def test_a_contrasted_forward_leaves_no_stash_behind(self):
        gen, fired = self._gen_and_spy()
        x = torch.randn(1, 4, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        with torch.no_grad():
            gen(x, torch.zeros(1, dtype=torch.long), contrast_idx=torch.tensor([2]), mask=mask)
        assert len(fired) == 1
        assert getattr(gen, "_current_contrast_idx", None) is None

    def test_an_uncontrasted_sample_after_a_contrasted_forward_is_refused(self):
        """The last batch's contrast must not condition a sample that declared none: it raises."""
        from spectramr.domain.exceptions import ConfigurationError

        gen, fired = self._gen_and_spy()
        x = torch.randn(1, 4, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        with torch.no_grad():
            gen(x, torch.zeros(1, dtype=torch.long), contrast_idx=torch.tensor([2]), mask=mask)
            fired.clear()
            with pytest.raises(ConfigurationError, match="no contrast_idx"):
                gen.sample(measurement=x, mask=torch.ones_like(x), inference_timesteps=2)
        assert fired == []

    def test_sample_still_conditions_every_inner_forward_on_its_contrast(self):
        gen, fired = self._gen_and_spy()
        x = torch.randn(1, 4, 32, 32)
        with torch.no_grad():
            gen.sample(
                measurement=x,
                mask=torch.ones_like(x),
                inference_timesteps=2,
                contrast_idx=torch.tensor([1]),
            )
        assert len(fired) >= 1
        assert getattr(gen, "_current_contrast_idx", None) is None


class TestProbeSuppliesTheReference:
    """The audit probe must feed a reference arm its source contrast (#2452).

    Called on a stub so no network is built.
    """

    @staticmethod
    def _stub(reference_channels: int):
        from types import SimpleNamespace

        return SimpleNamespace(
            reference_channels=reference_channels,
            dc_layer=None,
            _output_kspace_clip_ratio=None,
            _dc_passthrough_size=None,
            # Not a cohort arm: no per-call operators in the training forward.
            _train_reverse_operators=False,
            kspace_geometry_channels=KSPACE_GEOMETRY_CHANNELS,
            _PROBE_MASK_STRIDE=KSpaceColdDiffusionGenerator._PROBE_MASK_STRIDE,
        )

    def test_reference_arm_gets_a_reference_of_its_declared_width(self) -> None:
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        x = torch.randn(2, 8, 16, 16)
        kwargs = KSpaceColdDiffusionGenerator.synthetic_forward_probe_kwargs(self._stub(8), x)
        assert kwargs["reference"].shape == (2, 8, 16, 16)
        assert not torch.equal(kwargs["reference"], x), "the probe must not feed x as its own reference"

    def test_arm_without_reference_gets_none(self) -> None:
        """No reference and no measurement mechanism: only the mask the geometry
        planes are built from."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        kwargs = KSpaceColdDiffusionGenerator.synthetic_forward_probe_kwargs(
            self._stub(0), torch.randn(1, 8, 16, 16)
        )
        assert set(kwargs) == {"mask"}
        assert kwargs["mask"].shape == (1, 1, 16, 16)
        assert 0.0 < float(kwargs["mask"].mean()) < 1.0, "an undersampled, not all-ones, mask"

    def test_contrast_conditioned_arm_gets_a_contrast_index(self) -> None:
        """PLANTED: without it the probe's forward raised on every arm with num_contrasts > 0."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        stub = self._stub(0)
        stub.contrast_embedding = torch.nn.Embedding(3, 4)
        kwargs = KSpaceColdDiffusionGenerator.synthetic_forward_probe_kwargs(
            stub, torch.randn(2, 8, 16, 16)
        )
        assert kwargs["contrast_idx"].dtype == torch.long
        assert kwargs["contrast_idx"].tolist() == [0, 0]

    def test_off_grid_arm_probes_through_the_process_measurement(self) -> None:
        """PLANTED: nufft_sample raised on the probe, which never published a sample measurement."""
        from spectramr.infrastructure.physics.nufft_process_dc import NUFFTSampleDataConsistency
        from spectramr.models.diffusion.noncartesian_spoke_process import (
            NonCartesianSpokeProcess,
        )
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        process = NonCartesianSpokeProcess(
            num_spokes=16,
            samples_per_spoke=32,
            im_size=(16, 16),
            num_timesteps=3,
            max_acceleration=4.0,
            schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0]},
        )
        stub = self._stub(0)
        stub.dc_layer = NUFFTSampleDataConsistency(process, iterations=1)
        stub.kspace_process, stub.num_timesteps, stub._process_off_grid = process, 3, True
        stub.dc_noise_sigma_source = "estimate"
        x = torch.randn(2, 4, 16, 16)
        kwargs = KSpaceColdDiffusionGenerator.synthetic_forward_probe_kwargs(stub, x)
        assert torch.equal(kwargs["mask"][:, 0], process.grid_coverage[1].expand(2, -1, -1))
        out = stub.dc_layer(x, kwargs["kspace_measured"], kwargs["mask"])
        assert out.shape == x.shape and torch.isfinite(out).all()


class TestContrastEmbeddingRows:
    """One contrast row per backbone row (#2055): never truncated, never broadcast."""

    def test_pure_kspace_unet_refuses_a_longer_contrast_batch(self) -> None:
        """The retired guard sliced three rows down to two and trained on."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import PureKSpaceUNet

        torch.manual_seed(0)
        net = PureKSpaceUNet(2, 2, features=(8, 16), time_embedding_dim=32).eval()
        x = torch.randn(2, 2, 16, 16)
        with pytest.raises(ValueError, match="contrast_emb batch 3"), torch.no_grad():
            net(x, torch.tensor([1, 2]), contrast_emb=torch.randn(3, 32))
        with torch.no_grad():
            assert net(x, torch.tensor([1, 2]), contrast_emb=torch.randn(2, 32)).shape == x.shape

    def test_a_volume_batch_conditions_each_slice_on_its_own_volume(self, monkeypatch) -> None:
        """A ``(B, D, C, H, W)`` input flattens to ``B*D`` rows after the contrast
        embedding is built per volume; the ids must follow the timesteps onto the
        slices, volume-major, or the backbone refuses the batch."""
        import spectramr.models.reconstruction.unet as unet_mod

        seen: list[torch.Tensor] = []
        real_fuse = unet_mod.fuse_contrast_embedding

        def spy(t_emb, contrast_emb, *, owner):
            seen.append(contrast_emb)
            return real_fuse(t_emb, contrast_emb, owner=owner)

        monkeypatch.setattr(unet_mod, "fuse_contrast_embedding", spy)
        torch.manual_seed(0)
        model = KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            condition_with_smaps=False,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            num_contrasts=3,
            **_NO_DC,
        ).eval()
        ids = torch.tensor([0, 2])
        with torch.no_grad():
            # A per-volume mask follows the slices onto the B*D rows like the ids.
            model(
                torch.randn(2, 3, 2, 32, 32),
                timesteps=torch.tensor([4, 5]),
                contrast_idx=ids,
                mask=torch.ones(2, 1, 32, 32),
            )
            expected = model.contrast_embedding(torch.tensor([0, 0, 0, 2, 2, 2]))
        assert seen and torch.equal(seen[0], expected)


def test_differential_lr_groups_route_through_the_spline_selector() -> None:
    """Wiring (#2105): the method the optimizer calls puts only spline coefficients on the KAN LR.

    Called unbound on a tiny module so no generator is built.
    """
    from spectramr.models.blocks.kan_layer import KANLayer

    tiny = nn.Sequential(KANLayer(3, 2), nn.Linear(2, 2))
    groups = KSpaceColdDiffusionGenerator.get_differential_lr_param_groups(
        tiny, base_lr=1e-3, weight_decay=0.01, kan_lr_ratio=0.1, kan_weight_decay_ratio=0.1
    )
    kan = next(g for g in groups if g.get("name") == "kan")
    assert [id(p) for p in kan["params"]] == [id(tiny[0].spline_weight)]
    assert kan["lr"] == pytest.approx(1e-4)
    record = tiny.kan_param_group_record
    assert record["n_params"] == tiny[0].spline_weight.numel()


# ── architecture v2: geometry planes on every backbone input, version guard ──────
_V2_KW: dict = {
    "in_channels": 4,
    "out_channels": 4,
    "base_channels": 8,
    "num_layers": 2,
    "attention_type": "none",
    "use_dc": False,
    "kspace_log_scaled": False,
    "condition_with_smaps": False,
    "timesteps": 4,
}


def _v2(**over) -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(**{**_V2_KW, **over}).eval()


def _column_mask(*cols: int, size: int = 32) -> torch.Tensor:
    mask = torch.zeros(1, 1, size, size)
    mask[..., list(cols)] = 1.0
    return mask


def _trained_geometry_gain(model):
    """Move a zero-initialised geometry gain off the identity, as training would."""
    gain = getattr(getattr(model.backbone, "backbone", None), "geometry_gain", None)
    if gain is not None:
        torch.manual_seed(0)
        for p in gain.parameters():
            p.data.normal_(0, 0.5)
    return model


class TestGeometryPlanes:
    @pytest.mark.parametrize(
        "over",
        [
            {"backbone": {"type": "complex_unet"}, "force_pure_kspace": True},
            {"backbone": {"type": "complex_unet"}, "force_pure_kspace": False},
            {"backbone": {"type": "unet"}, "force_pure_kspace": True},
        ],
    )
    def test_the_output_depends_on_the_mask(self, over):
        """Same input, same t, different rung support: the backbone sees the difference."""
        model = _trained_geometry_gain(_v2(**over))
        x, t = torch.randn(1, 4, 32, 32), torch.tensor([2])
        with torch.no_grad():
            a = model(x, t, mask=_column_mask(14, 15, 16, 17))
            b = model(x, t, mask=_column_mask(*range(8, 24)))
        assert not torch.allclose(a, b)

    def test_the_output_depends_on_the_acquired_plane(self):
        model = _trained_geometry_gain(_v2(backbone={"type": "complex_unet"}, force_pure_kspace=True))
        x, t, mask = torch.randn(1, 4, 32, 32), torch.tensor([2]), _column_mask(16)
        with torch.no_grad():
            full = model(x, t, mask=mask)
            padded = model(x, t, mask=mask, acquired=_column_mask(*range(4, 28)))
        assert not torch.allclose(full, padded)

    def test_a_forward_without_a_mask_raises(self):
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        with pytest.raises(ValueError, match="forward needs mask="):
            model(torch.randn(1, 4, 32, 32), torch.tensor([1]))

    def test_the_bridge_appends_the_planes_after_its_entry_transform(self):
        """Image-domain bridge: the last channels the backbone sees are the planes
        themselves, as (plane, 0) pairs, not their inverse FFT."""
        from spectramr.models.blocks.kspace_geometry_encoding import (
            as_interleaved_complex,
            kspace_geometry_channels,
        )

        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=False)
        seen: list[torch.Tensor] = []
        model.backbone.backbone.register_forward_pre_hook(lambda m, i: seen.append(i[0]))
        mask = _column_mask(3, 16, 29)
        with torch.no_grad():
            model(torch.randn(1, 4, 32, 32), torch.tensor([1]), mask=mask)
        assert model._geometry_line_dim is None  # variable_density: a 2-D point family
        expected = as_interleaved_complex(
            kspace_geometry_channels(mask, None, (32, 32), batch=1, line_dim=None)
        )
        assert seen[0].shape[1] == 4 + _GEOMETRY_WIDTH
        torch.testing.assert_close(seen[0][:, 4:], expected)

    def test_a_pure_kspace_complex_unet_takes_the_planes_as_a_gain(self):
        """Not as input channels: those are a k-space term independent of the measurement."""
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        bridge = model.backbone
        assert bridge.config.in_channels == model.in_channels
        assert bridge.backbone.geometry_gain.num_planes == model.kspace_geometry_channels
        seen: list[dict] = []
        bridge.backbone.register_forward_pre_hook(
            lambda m, a, kw: seen.append(kw), with_kwargs=True
        )
        mask = _column_mask(3, 16, 29)
        with torch.no_grad():
            model(torch.randn(1, 4, 32, 32), torch.tensor([1]), mask=mask)
        assert seen[0]["geometry"].shape == (1, model.kspace_geometry_channels, 32, 32)

    def test_the_derived_gain_width_is_not_a_knob(self):
        with pytest.raises(ValueError, match="declare kspace_geometry_planes instead"):
            _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True, kspace_geometry_gain_planes=6)

    @pytest.mark.parametrize("backbone_type", ["diff_varnet", "diff_varnet_kan"])
    def test_the_internal_dc_backbones_are_built_without_planes(self, backbone_type):
        model = _v2(backbone={"type": backbone_type}, force_pure_kspace=False)
        assert model.kspace_geometry_channels == 0
        assert model.backbone.config.in_channels == model.in_channels

    def test_the_probe_supplies_the_mask_the_planes_need(self):
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        x = torch.randn(1, 4, 32, 32)
        kwargs = model.synthetic_forward_probe_kwargs(x)
        with torch.no_grad():
            assert model(x, torch.tensor([1]), **kwargs).shape == x.shape


class TestMaskScope:
    """The stashed mask conditions a bare forward only inside ``mask_scope``."""

    def test_a_masked_call_leaves_nothing_for_a_later_bare_call(self):
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        x, t = torch.randn(1, 4, 32, 32), torch.tensor([1])
        with torch.no_grad():
            model(x, t, mask=_column_mask(3, 16))
            with pytest.raises(ValueError, match="forward needs mask="):
                model(x, t)

    def test_a_set_stash_alone_does_not_condition_a_bare_call(self):
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        model.set_current_mask(_column_mask(16))
        with torch.no_grad(), pytest.raises(ValueError, match="mask_scope"):
            model(torch.randn(1, 4, 32, 32), torch.tensor([1]))

    def test_inside_the_scope_a_bare_call_reads_the_stash_and_exit_restores(self):
        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        x, t, mask = torch.randn(1, 4, 32, 32), torch.tensor([1]), _column_mask(5, 16)
        outer = _column_mask(1)
        with torch.no_grad():
            explicit = model(x, t, mask=mask)
            with model.mask_scope(outer):
                with model.mask_scope(mask):
                    torch.testing.assert_close(model(x, t), explicit)
                assert model._current_mask is outer
            assert model._current_mask is None
            with pytest.raises(ValueError, match="forward needs mask="):
                model(x, t)

    def test_a_sampler_calling_forward_bare_inside_sample_still_works(self, monkeypatch):
        """Non-cold samplers re-enter ``forward(x, t)`` with no kwargs."""
        import spectramr.models.diffusion.samplers as samplers

        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        mask = _column_mask(*range(12, 20))
        seen: list[torch.Tensor] = []

        class _BareSampler:
            def sample(self, measurement, mask):
                seen.append(model(measurement, torch.tensor([1])))
                return seen[-1]

        monkeypatch.setattr(samplers, "get_sampler", lambda name, **_: _BareSampler())
        y = torch.randn(1, 4, 32, 32) * mask
        with torch.no_grad():
            out = model.sample(y, mask=mask, inference_timesteps=2)
            torch.testing.assert_close(out, model(y, torch.tensor([1]), mask=mask))
            with pytest.raises(ValueError, match="forward needs mask="):
                model(y, torch.tensor([1]))
        assert seen


class TestArchitectureVersionGuard:
    def test_the_version_travels_in_the_state_dict(self):
        from spectramr.models.generators.kspace_cold_diffusion.constants import (
            KSPACE_GENERATOR_ARCH_VERSION_KEY,
        )

        state = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True).state_dict()
        assert int(state[KSPACE_GENERATOR_ARCH_VERSION_KEY]) == 2
        _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True).load_state_dict(state)

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_v1_state_dict_raises_naming_the_change(self, strict):
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.models.generators.kspace_cold_diffusion.constants import (
            KSPACE_GENERATOR_ARCH_VERSION_KEY,
        )

        model = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        state = model.state_dict()
        del state[KSPACE_GENERATOR_ARCH_VERSION_KEY]
        with pytest.raises(ConfigurationError, match=r"no arch_version marker.*before that marker existed"):
            model.load_state_dict(state, strict=strict)

    def test_a_prefixed_v1_state_dict_raises_too(self):
        """A wrapper (DDP ``module.``) loads the generator under a prefix."""
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.models.generators.kspace_cold_diffusion.constants import (
            KSPACE_GENERATOR_ARCH_VERSION_KEY,
        )

        wrapper = nn.Module()
        wrapper.module = _v2(backbone={"type": "complex_unet"}, force_pure_kspace=True)
        state = wrapper.state_dict()
        assert f"module.{KSPACE_GENERATOR_ARCH_VERSION_KEY}" in state
        del state[f"module.{KSPACE_GENERATOR_ARCH_VERSION_KEY}"]
        with pytest.raises(ConfigurationError, match="no arch_version marker"):
            wrapper.load_state_dict(state)
def test_dc_trust_scalars_are_excluded_from_weight_decay() -> None:
    """Planted: soft-DC lambda under AdamW decay drifts towards ignoring the measurement."""
    from spectramr.infrastructure.physics.data_consistency import SoftDataConsistency

    tiny = nn.Module()
    tiny.body = nn.Linear(2, 2)
    tiny.dc_layer = SoftDataConsistency(lambda_init=1.0)
    groups = KSpaceColdDiffusionGenerator.get_differential_lr_param_groups(
        tiny, base_lr=1e-3, weight_decay=0.01, kan_lr_ratio=0.1, kan_weight_decay_ratio=0.1
    )
    trust = next(g for g in groups if g.get("name") == "dc_trust")
    assert [id(p) for p in trust["params"]] == [id(tiny.dc_layer.lambda_param)]
    assert trust["weight_decay"] == 0.0
    others = [id(p) for g in groups if g is not trust for p in g["params"]]
    assert id(tiny.dc_layer.lambda_param) not in others
    assert {id(p) for p in tiny.body.parameters()} <= set(others)
    # A call that passes no attention-gamma ratio builds no group for it.
    assert not any(g.get("name") == "attention_gamma" for g in groups)


@pytest.mark.parametrize("method", ["soft", "noise_adaptive", "noise_adjusted", "target_aware_fsdc"])
def test_blend_dc_refuses_an_undeclared_compression(method: str) -> None:
    """A blend computed on log1p values is a different operator, so the flag is required."""
    with pytest.raises(ValueError, match="kspace_log_scaled was never declared"):
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=16,
            num_layers=2,
            attention_type="none",
            dc_method=method,
        )


def _contrast_model(**extra):
    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        num_contrasts=3,
        **extra,
    )


def test_forward_without_a_contrast_id_raises_on_a_contrast_model():
    from spectramr.domain.exceptions import ConfigurationError

    model = _contrast_model()
    x = torch.randn(2, 2, 32, 32)
    with pytest.raises(ConfigurationError, match="contrast_idx"):
        model(x, timesteps=torch.zeros(2, dtype=torch.long), **_measurement_kwargs(x))


def test_forward_with_a_contrast_id_runs_on_a_contrast_model():
    model = _contrast_model()
    x = torch.randn(2, 2, 32, 32)
    out = model(
        x,
        timesteps=torch.zeros(2, dtype=torch.long),
        contrast_idx=torch.tensor([0, 2]),
        **_measurement_kwargs(x),
    )
    assert (out[0] if isinstance(out, tuple) else out).shape[0] == 2


@pytest.mark.parametrize("backbone", ["unet", "nafnet"])
def test_a_declared_scale_these_backbones_ignore_is_refused(backbone):
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="ignores"):
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            backbone={"type": backbone},
            timestep_embedding_scale="horizon_band",
        )


class TestForwardNoiseKnob:
    """``forward_noise_sigma`` / ``forward_noise_schedule`` model_kwargs (hot forward noise).

    Read at build into the forward process, refused beside ``sampler_sigma > 0``, and
    reached on the production ``sample()`` path: the reverse denoiser input is re-noised
    there, which the spy observes.
    """

    @staticmethod
    def _build(**kw) -> KSpaceColdDiffusionGenerator:
        return KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            kspace_log_scaled=False,
            **kw,
        )

    @staticmethod
    def _noise(**params) -> dict:
        """The process node that carries the forward-noise knobs (they left ``model_kwargs``)."""
        return {"process": {"type": "cartesian_mask", "params": params}}

    def test_defaults_are_off(self) -> None:
        model = self._build()
        assert model.kspace_process.forward_noise_sigma == 0.0
        assert model.kspace_process.forward_noise_schedule == "linear_t"

    def test_knobs_are_read_into_the_forward_process(self) -> None:
        model = self._build(**self._noise(forward_noise_sigma=0.3, forward_noise_schedule="sqrt_t"))
        assert model.kspace_process.forward_noise_sigma == pytest.approx(0.3)
        assert model.kspace_process.forward_noise_schedule == "sqrt_t"
        assert model.kspace_process.forward_noise_record() == {"sigma": 0.3, "schedule": "sqrt_t"}

    def test_unknown_schedule_raises_at_build(self) -> None:
        with pytest.raises(ValueError, match="forward_noise_schedule"):
            self._build(**self._noise(forward_noise_sigma=0.3, forward_noise_schedule="cosine_t"))

    def test_forward_noise_beside_sampler_sigma_raises_at_build(self) -> None:
        with pytest.raises(ValueError, match="one"):
            self._build(**self._noise(forward_noise_sigma=0.3), sampler_sigma=0.1)

    def test_sample_path_re_noises_the_denoiser_input(self, monkeypatch) -> None:
        from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion

        calls = {"n": 0}
        original = PhysicsInformedColdDiffusion._renoise_unmeasured

        def _spy(self, x, t, support):
            calls["n"] += 1
            return original(self, x, t, support)

        monkeypatch.setattr(PhysicsInformedColdDiffusion, "_renoise_unmeasured", _spy)
        model = self._build(
            **self._noise(forward_noise_sigma=0.3),
            sampling_steps=3,
            timesteps=10,
            condition_with_smaps=False,
        )
        measurement = torch.randn(1, 2, 16, 16)
        mask = torch.zeros(1, 1, 16, 16)
        mask[..., ::2] = 1.0
        model.sample(measurement * mask, mask)
        assert calls["n"] > 0, "the reverse loop never re-noised its denoiser input"


class TestBackboneKwargsDefectsReachability:
    """Pure-function planted violations for the #1461 and #1463 rules (CLAUDE.md #15)."""

    @staticmethod
    def _defects(**kw) -> list[str]:
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
            backbone_kwargs_defects,
        )

        return backbone_kwargs_defects(kw)

    @pytest.mark.parametrize(
        ("backbone", "fpk", "declared", "fires"),
        [
            ("unet", False, True, False),  # declared complex: ComplexUNet in the bridge (#1359)
            ("unet", True, False, True),  # PureKSpaceUNet is complex, no real-valued path
            ("unet", False, False, False),  # real bridge UNet, the flag is honoured
            ("unet", True, True, False),  # PureKSpaceUNet, complex as declared
            ("complex_unet", True, False, True),  # complex blocks regardless of the flag
            ("complex_unet", True, True, True),
            ("complex_unet", False, True, True),
            ("swin_diff_rec", False, True, False),  # SwinDiffRec reads the flag
            ("swin_diff_rec", False, False, True),  # and has no real-valued path
            ("swin_diff_rec_kan", True, False, True),
            ("diff_varnet", False, True, True),  # absorbs **kwargs
            ("nafnet", False, True, False),  # reads the flag
            ("vision_mamba", True, False, False),
        ],
    )
    def test_use_complex_conv_must_match_the_backbone(
        self, backbone: str, fpk: bool, declared: bool, fires: bool
    ) -> None:
        defects = self._defects(
            backbone={"type": backbone}, force_pure_kspace=fpk, use_complex_conv=declared
        )
        assert bool(
            [d for d in defects if "use_complex_conv" in d]
        ) is fires, defects

    def test_unset_use_complex_conv_is_never_a_defect(self) -> None:
        assert not [d for d in self._defects(backbone={"type": "diff_varnet"}) if "use_complex_conv" in d]

    def test_num_repetitions_is_a_defect_until_the_layout_is_decided(self) -> None:
        defects = self._defects(backbone={"type": "unet"}, num_repetitions=3)
        assert [d for d in defects if "num_repetitions" in d and "#1463" in d]
        assert not self._defects(backbone={"type": "unet"})


class TestRealChannelLiftAndDeclaredBridge:
    """#1359: a single real channel is lifted, a declared complex conv runs, and the
    unused repetition fusion is built only when declared."""

    @staticmethod
    def _tiny(**kw):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        base = {
            "in_channels": 1,
            "out_channels": 1,
            "timesteps": 4,
            "features": [8, 16],
            "image_size": 32,
        }
        base.update(kw)
        return KSpaceColdDiffusionGenerator(**base)

    def test_single_real_channel_builds_and_returns_the_declared_width(self) -> None:
        model = self._tiny()
        x = torch.randn(1, 1, 32, 32)
        out = model(
            x,
            timesteps=torch.zeros(1, dtype=torch.long),
            mask=torch.ones(1, 1, 32, 32),
            kspace_measured=x,
        )
        out = out[0] if isinstance(out, tuple) else out
        assert tuple(out.shape) == (1, 1, 32, 32)
        assert torch.isfinite(out).all()

    def test_declared_complex_unet_runs_the_complex_backbone(self) -> None:
        from spectramr.models.generators.complex_unet import ComplexUNet
        from spectramr.models.reconstruction.unet import UNet

        complex_model = self._tiny(in_channels=2, out_channels=2, use_complex_conv=True)
        real_model = self._tiny(in_channels=2, out_channels=2, use_complex_conv=False)
        assert isinstance(complex_model.backbone.backbone, ComplexUNet)
        assert isinstance(real_model.backbone.backbone, UNet)

    def test_default_bridge_builds_no_repetition_fusion(self) -> None:
        model = self._tiny(in_channels=2, out_channels=2)
        assert model.backbone.rep_fusion is None
        assert not [k for k in model.state_dict() if "rep_fusion" in k]

    def test_declared_repetitions_build_the_fusion_at_the_declared_width(self) -> None:
        from spectramr.models.blocks.pseudo_3d_kspace import RepetitionFusion
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            FourierBridgeNetwork,
        )
        from spectramr.models.reconstruction.unet import UNetConfig

        config = UNetConfig(in_channels=2, out_channels=2, features=(8, 16), depth=2)
        bridge = FourierBridgeNetwork(config, backbone_type="unet", num_repetitions=3)
        assert isinstance(bridge.rep_fusion, RepetitionFusion)
        assert bridge.rep_fusion.num_reps == 3
        assert bridge.rep_fusion.fusion_blocks[0].conv.in_channels == 2

    def test_stale_rep_fusion_keys_load_with_a_named_warning(self, caplog) -> None:
        model = self._tiny(in_channels=2, out_channels=2)
        state = model.state_dict()
        stale_key = "backbone.rep_fusion.fusion_blocks.0.conv.weight"
        state[stale_key] = torch.zeros(2, 2, 3, 1, 1)
        with caplog.at_level("WARNING"):
            model.load_state_dict(state, strict=True)
        assert stale_key in caplog.text

    def test_legacy_layout_rebuilds_the_pre_3363_fusion_in_its_slot(self) -> None:
        """A pre-#3363 checkpoint resumes under ZeRO only if the parameter list matches:
        same module, same shape, registered before the backbone."""
        from spectramr.models.blocks.pseudo_3d_kspace import RepetitionFusion

        model = self._tiny(in_channels=2, out_channels=2, legacy_rep_fusion=True)
        bridge = model.backbone
        assert isinstance(bridge.rep_fusion, RepetitionFusion)
        assert bridge.rep_fusion.num_reps == 18
        assert bridge.rep_fusion_declared is False
        names = [n for n, _ in bridge.named_parameters()]
        first_fusion = next(i for i, n in enumerate(names) if n.startswith("rep_fusion."))
        first_backbone = next(i for i, n in enumerate(names) if n.startswith("backbone."))
        assert first_fusion < first_backbone

    def test_legacy_layout_matches_the_pre_3363_parameter_list(self) -> None:
        """Pinned from c911f2a (the build job 8961744's checkpoints were written by): the
        legacy layout is the current one with these six tensors first, nothing else."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        kw = {
            "in_channels": 8,
            "out_channels": 8,
            "timesteps": 4,
            "image_size": 32,
            "base_channels": 8,
            "num_layers": 2,
            "backbone": {"type": "complex_unet"},
            "condition_with_smaps": False,
        }
        legacy = [
            (n, tuple(p.shape))
            for n, p in KSpaceColdDiffusionGenerator(**kw, legacy_rep_fusion=True).named_parameters()
        ]
        current = [(n, tuple(p.shape)) for n, p in KSpaceColdDiffusionGenerator(**kw).named_parameters()]
        assert legacy[:6] == [
            ("backbone.rep_fusion.fusion_blocks.0.conv.weight", (20, 20, 3, 1, 1)),
            ("backbone.rep_fusion.fusion_blocks.1.conv.weight", (20, 20, 3, 1, 1)),
            ("backbone.rep_fusion.rep_attention_scorer.1.weight", (10, 20, 1, 1, 1)),
            ("backbone.rep_fusion.rep_attention_scorer.1.bias", (10,)),
            ("backbone.rep_fusion.rep_attention_scorer.3.weight", (1, 10, 1, 1, 1)),
            ("backbone.rep_fusion.rep_attention_scorer.3.bias", (1,)),
        ]
        assert legacy[6:] == current

    def test_legacy_layout_loads_the_old_keys_instead_of_dropping_them(self, caplog) -> None:
        old = self._tiny(in_channels=2, out_channels=2, legacy_rep_fusion=True)
        model = self._tiny(in_channels=2, out_channels=2, legacy_rep_fusion=True)
        with caplog.at_level("WARNING"):
            model.load_state_dict(old.state_dict(), strict=True)
        assert "ignoring" not in caplog.text

    def test_unet_self_attention_needs_the_complex_bridge(self) -> None:
        with pytest.raises(ValueError, match="ConfigurableResidualBlock"):
            self._tiny(in_channels=2, out_channels=2, attention_type="self")
        model = self._tiny(
            in_channels=2,
            out_channels=2,
            attention_type="self",
            use_complex_conv=True,
            condition_with_smaps=False,
        )
        assert model.backbone.backbone.__class__.__name__ == "ComplexUNet"


class TestInternalDCMeasurementAtEvaluation:
    """An internal-DC backbone skipped its own DC whenever an evaluation forward lacked
    ``kspace_measured`` (audit F2); the guard now raises instead. Stubs, no model build."""

    _guard = staticmethod(KSpaceColdDiffusionGenerator._assert_measurement_reaches_declared_mechanisms)

    @staticmethod
    def _stub(backbone_type: str, dc_layer=None) -> SimpleNamespace:
        stub = SimpleNamespace(
            backbone_type=backbone_type,
            dc_layer=dc_layer,
            dc_method="hard",
            _IMAGE_DOMAIN_DC_BACKBONES=KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES,
            training=False,
        )
        stub.consumes_measurement = KSpaceColdDiffusionGenerator.consumes_measurement.fget(stub)
        return stub

    @pytest.mark.parametrize("backbone", ["swin_diff_rec", "swin_diff_rec_kan", "diff_varnet", "diff_varnet_kan"])
    def test_eval_forward_without_measurement_raises(self, backbone):
        stub = self._stub(backbone)
        assert stub.consumes_measurement
        with pytest.raises(ValueError, match="runs its own data consistency"):
            self._guard(stub, {"mask": torch.ones(1, 1, 4, 4)}, torch.zeros(1, 2, 4, 4))

    @pytest.mark.parametrize("backbone", ["swin_diff_rec", "diff_varnet"])
    def test_eval_forward_with_measurement_passes(self, backbone):
        x = torch.zeros(1, 2, 4, 4)
        self._guard(self._stub(backbone), {"kspace_measured": x, "mask": torch.ones(1, 1, 4, 4)}, x)

    @pytest.mark.parametrize("backbone", ["complex_unet", "dit", "nafnet"])
    def test_other_backbones_still_sample_without_it(self, backbone):
        stub = self._stub(backbone)
        assert not stub.consumes_measurement
        self._guard(stub, {"mask": torch.ones(1, 1, 4, 4)}, torch.zeros(1, 2, 4, 4))

    def test_a_built_dc_layer_refuses_a_bare_evaluation_forward(self):
        stub = self._stub("complex_unet", dc_layer=object())
        x = torch.zeros(1, 2, 4, 4)
        mask = torch.ones(1, 1, 4, 4)
        with pytest.raises(ValueError, match=r"no `kspace_measured`"):
            self._guard(stub, {"mask": mask}, x)
        with pytest.raises(ValueError, match=r"no `mask`"):
            self._guard(stub, {"kspace_measured": x}, x)
        with pytest.raises(ValueError, match=r"no `mask` and no `kspace_measured`|no `kspace_measured` and no `mask`"):
            self._guard(stub, {}, x)

    def test_generator_dc_off_or_both_inputs_pass(self):
        stub = self._stub("complex_unet", dc_layer=object())
        x = torch.zeros(1, 2, 4, 4)
        mask = torch.ones(1, 1, 4, 4)
        self._guard(stub, {}, x, generator_dc=False)
        self._guard(stub, {"kspace_measured": x, "mask": mask}, x)


class TestDCNoiseKwargs:
    """``_dc_noise_kwargs``: the committed noise level reaches a Wiener layer or the call raises."""

    @staticmethod
    def _gen(source: str, layer):
        from types import SimpleNamespace

        return SimpleNamespace(dc_noise_sigma_source=source, dc_layer=layer)

    @staticmethod
    def _call(gen, sigma, batch):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        return KSpaceColdDiffusionGenerator._dc_noise_kwargs(gen, sigma, batch)

    def test_estimate_passes_nothing(self) -> None:
        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

        gen = self._gen("estimate", WienerGainDataConsistency(log_scaled=True))
        assert self._call(gen, torch.ones(2), 2) == {}

    def test_committed_forwards_sigma_to_a_wiener_layer(self) -> None:
        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

        gen = self._gen("committed", WienerGainDataConsistency(log_scaled=True))
        sigma = torch.tensor([0.1, 0.2])
        assert self._call(gen, sigma, 2)["noise_sigma"] is not None

    def test_committed_without_sigma_raises(self) -> None:
        """PLANTED: falling back to the rim estimate is what the knob exists to stop."""
        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

        gen = self._gen("committed", WienerGainDataConsistency(log_scaled=True))
        with pytest.raises(ValueError, match="no measurement_noise_sigma"):
            self._call(gen, None, 2)

    def test_committed_with_a_misaligned_sigma_raises(self) -> None:
        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

        gen = self._gen("committed", WienerGainDataConsistency(log_scaled=True))
        with pytest.raises(ValueError, match="3 entries for a DC batch of 2"):
            self._call(gen, torch.ones(3), 2)

    def test_whitened_forwards_sigma_to_the_guard(self) -> None:
        from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency

        layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False, noise_basis="identity")
        sigma = torch.tensor([0.1, 0.2])
        assert torch.equal(self._call(self._gen("whitened", layer), sigma, 2)["noise_sigma"], sigma)
        with pytest.raises(ValueError, match="'whitened', but this DC call received no"):
            self._call(self._gen("whitened", layer), None, 2)

    def test_a_layer_without_a_noise_level_takes_nothing(self) -> None:
        from spectramr.infrastructure.physics.data_consistency import HardDataConsistency

        assert self._call(self._gen("committed", HardDataConsistency()), None, 2) == {}


class TestProbeSuppliesTheCommittedNoiseLevel:
    """``audit --probe`` on a committed Wiener arm: the probe kwargs must carry a noise level."""

    @staticmethod
    def _stub(source: str):
        from types import SimpleNamespace

        from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator as G,
        )

        return SimpleNamespace(
            reference_channels=0,
            kspace_geometry_channels=0,
            dc_layer=WienerGainDataConsistency(log_scaled=False),
            _output_kspace_clip_ratio=None,
            _dc_passthrough_size=None,
            _train_reverse_operators=False,
            _PROBE_MASK_STRIDE=G._PROBE_MASK_STRIDE,
            dc_noise_sigma_source=source,
        )

    def test_committed_probe_kwargs_satisfy_the_forward_dc_call(self) -> None:
        """PLANTED: without a noise level the forward DC call raised and the probe failed every committed arm."""
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator as G,
        )

        stub = self._stub("committed")
        x = torch.randn(2, 8, 16, 16)
        kwargs = G.synthetic_forward_probe_kwargs(stub, x)
        assert kwargs["measurement_noise_sigma"].shape == (2,)
        assert G._dc_noise_kwargs(stub, kwargs["measurement_noise_sigma"], 2)["noise_sigma"].shape == (2,)

    def test_whitened_probe_kwargs_carry_unit_noise(self) -> None:
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator as G,
        )

        kwargs = G.synthetic_forward_probe_kwargs(self._stub("whitened"), torch.randn(2, 8, 16, 16))
        assert torch.equal(kwargs["measurement_noise_sigma"], torch.ones(2))

    def test_estimate_probe_kwargs_carry_no_noise_level(self) -> None:
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator as G,
        )

        assert "measurement_noise_sigma" not in G.synthetic_forward_probe_kwargs(
            self._stub("estimate"), torch.randn(2, 8, 16, 16)
        )


class TestFourierBridgeLinearKspace:
    """An image-domain bridge must FFT linear k-space, not ``log1p``-compressed k-space."""

    @staticmethod
    def _bridge(
        log_scaled: bool,
        input_channels: int = 4,
        backbone_type: str = "swin_diff_rec",
        reference_channels: int = 0,
    ):
        from spectramr.models.generators.kspace_cold_diffusion_generator import FourierBridgeNetwork

        bridge = FourierBridgeNetwork.__new__(FourierBridgeNetwork)  # no backbone build
        bridge.kspace_log_scaled = log_scaled
        bridge.input_channels = input_channels
        bridge.reference_channels = reference_channels
        bridge.backbone_type = backbone_type
        return bridge

    def test_a_prepended_reference_and_the_target_are_both_decompressed(self):
        """PLANTED: with a 4-channel reference prepended, the old slice decompressed only the
        reference coils and handed the target to ifft2c still log-compressed (refenc arm)."""
        from spectramr.data.normalization.kspace_log import compress_kspace_log

        _img, k_lin, k_log = self._kspace()
        ref_lin = k_lin.flip(-1) * 2.0
        smap_spectra = torch.randn(1, 2, 16, 16, dtype=torch.complex64)
        stack = torch.cat([compress_kspace_log(ref_lin), k_log, smap_spectra], dim=1)
        out = self._bridge(True, input_channels=4, reference_channels=4)._linear_kspace(stack)
        torch.testing.assert_close(out[:, :2], ref_lin, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out[:, 2:4], k_lin, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out[:, 4:], smap_spectra)
        old_slice = self._bridge(True, input_channels=4)._linear_kspace(stack)
        assert not torch.allclose(old_slice[:, 2:4], k_lin, atol=1e-2)

    @staticmethod
    def _kspace(n: int = 16):
        from spectramr.data.normalization.kspace_log import compress_kspace_log
        from spectramr.infrastructure.physics.fft_ops import fft2c

        g = torch.Generator().manual_seed(0)
        img = torch.randn(1, 2, n, n, dtype=torch.complex64, generator=g)
        k_lin = fft2c(img)
        return img, k_lin, compress_kspace_log(k_lin)

    def test_backbone_sees_the_image_of_linear_kspace(self):
        """PLANTED: ifft2c of the compressed k-space is not the image (the pre-fix input)."""
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        img, _k_lin, k_log = self._kspace()
        seen = ifft2c(self._bridge(True)._linear_kspace(k_log))
        torch.testing.assert_close(seen, img, rtol=1e-4, atol=1e-4)
        assert not torch.allclose(ifft2c(k_log), img, atol=1e-2)

    def test_identity_backbone_round_trips_the_compressed_input(self):
        from spectramr.data.normalization.kspace_log import compress_kspace_log
        from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

        _img, _k_lin, k_log = self._kspace()
        image = ifft2c(self._bridge(True)._linear_kspace(k_log))
        torch.testing.assert_close(compress_kspace_log(fft2c(image)), k_log, rtol=1e-4, atol=1e-4)

    def test_smap_channels_beyond_the_kspace_width_are_left_alone(self):
        _img, _k_lin, k_log = self._kspace()
        smap_spectra = torch.randn(1, 2, 16, 16, dtype=torch.complex64)
        stack = torch.cat([k_log, smap_spectra], dim=1)
        out = self._bridge(True, input_channels=4)._linear_kspace(stack)
        torch.testing.assert_close(out[:, 2:], smap_spectra)

    def test_linear_arms_are_unchanged(self):
        _img, _k_lin, k_log = self._kspace()
        assert self._bridge(False)._linear_kspace(k_log) is k_log

    def test_internal_dc_backbones_get_the_measurement_in_the_linear_domain(self):
        """PLANTED: their DC compares fft2c(linear image) with the measurement, so a compressed one mismatches."""
        from spectramr.data.normalization.kspace_log import compress_kspace_log

        stacked = torch.randn(1, 4, 16, 16)
        compressed = compress_kspace_log(stacked, channel_dim=1)
        bridge = self._bridge(True)
        bridge.force_pure_kspace = False
        out = bridge._linear_measurement({"kspace_measured": compressed, "mask": "m"})
        torch.testing.assert_close(out["kspace_measured"], stacked, rtol=1e-4, atol=1e-5)
        assert out["mask"] == "m"
        bridge.force_pure_kspace = True
        assert bridge._linear_measurement({"kspace_measured": compressed})["kspace_measured"] is compressed

    def test_backbones_without_internal_dc_skip_the_measurement_decompress(self):
        compressed = torch.randn(1, 4, 16, 16)
        bridge = self._bridge(True, backbone_type="unet")
        bridge.force_pure_kspace = False
        out = bridge._linear_measurement({"kspace_measured": compressed})
        assert out["kspace_measured"] is compressed

    def test_fewer_coils_than_the_declared_kspace_width_raises(self):
        _img, _k_lin, k_log = self._kspace()  # 2 complex coils
        with pytest.raises(ValueError, match="at least 3 complex k-space coils"):
            self._bridge(True, input_channels=6)._linear_kspace(k_log)


class TestGeneratorDCSwitch:
    """``generator_dc=False`` turns off the generator's own DC and clip; training keeps them."""

    @staticmethod
    def _generator(**extra):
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
            dc_method="hard",
            kspace_log_scaled=False,
            force_pure_kspace=True,
            condition_with_smaps=False,
            acceleration_type="equispaced",
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
            **extra,
        )

    @staticmethod
    def _spy(gen):
        calls = []
        inner = gen.dc_layer.forward

        def spy(*a, **k):
            calls.append(1)
            return inner(*a, **k)

        gen.dc_layer.forward = spy
        return calls

    @staticmethod
    def _inputs():
        torch.manual_seed(0)
        x = torch.randn(1, 2, 16, 16)
        mask = torch.zeros(1, 1, 16, 16)
        mask[..., ::2] = 1.0
        return x, mask

    def test_training_forward_runs_the_dc_layer(self):
        gen = self._generator().train()
        calls = self._spy(gen)
        x, mask = self._inputs()
        gen(x, torch.tensor([3]), mask=mask, kspace_measured=x * mask)
        assert calls == [1]

    def test_the_switch_skips_the_dc_layer(self):
        """PLANTED: without the switch the reverse sampler's state reached this layer as data."""
        gen = self._generator().eval()
        calls = self._spy(gen)
        x, mask = self._inputs()
        with torch.no_grad():
            gen(x, torch.tensor([3]), mask=mask, kspace_measured=x * mask, generator_dc=False)
        assert calls == []


class TestBridgeAttentionEqualised:
    """The bridge-level phase-safe attention is built for every attention arm, and queries linear k-space."""

    @staticmethod
    def _gen(attention_type: str, channels: int = 8, **extra):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        return KSpaceColdDiffusionGenerator(
            in_channels=channels,
            out_channels=channels,
            base_channels=8,
            num_res_blocks=1,
            backbone={"type": "complex_unet"},
            attention_type=attention_type,
            timesteps=8,
            sampling_steps=4,
            dc_method="hard",
            kspace_log_scaled=extra.pop("kspace_log_scaled", False),
            force_pure_kspace=True,
            condition_with_smaps=False,
            acceleration_type="equispaced",
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
            **extra,
        )

    @pytest.mark.parametrize("attention_type", ["dual_domain", "channel", "self", "wavelet_freq"])
    def test_every_attention_arm_builds_it(self, attention_type):
        """PLANTED: only dual_domain built it, so the shootout compared two knobs at once."""
        bridge = self._gen(attention_type).backbone
        assert bridge.phase_safe_attention is not None
        assert bridge.phase_safe_attention_record["built"] is True

    def test_no_attention_builds_none(self):
        bridge = self._gen("none").backbone
        assert bridge.phase_safe_attention is None
        assert bridge.phase_safe_attention_record == {
            "attention_type": "none",
            "source": "declared",
            "built": False,
            "reason": "attention_type is none",
        }

    def test_one_complex_coil_does_not_build_a_module_it_cannot_run(self):
        """PLANTED: a single-coil arm used to build it and skip it in silence every forward."""
        bridge = self._gen("dual_domain", channels=2).backbone
        assert bridge.phase_safe_attention is None
        assert "out_channels=2" in bridge.phase_safe_attention_record["reason"]

    def test_a_checkpoint_from_the_skipping_era_still_loads(self):
        built = self._gen("dual_domain", channels=8).backbone.phase_safe_attention.state_dict()
        gen = self._gen("dual_domain", channels=2)
        state = gen.state_dict()
        state.update({f"backbone.phase_safe_attention.{k}": v for k, v in built.items()})
        gen.load_state_dict(state, strict=True)

    def test_a_checkpoint_predating_the_bridge_attention_is_refused_by_name(self):
        """PLANTED: a pre-#3579 channel-attention checkpoint has no bridge attention keys; a
        strict load must not start that module untrained inside the trained arm."""
        gen = self._gen("channel")
        old = {k: v for k, v in gen.state_dict().items() if "backbone.phase_safe_attention." not in k}
        with pytest.raises(RuntimeError, match=r"predates it; retrain the arm"):
            gen.load_state_dict(old, strict=True)

    def test_a_non_strict_load_leaves_the_missing_bridge_attention_to_the_caller(self):
        gen = self._gen("channel")
        old = {k: v for k, v in gen.state_dict().items() if "backbone.phase_safe_attention." not in k}
        result = gen.load_state_dict(old, strict=False)
        assert any("phase_safe_attention" in k for k in result.missing_keys)

    def test_the_query_is_the_image_of_linear_kspace(self):
        """PLANTED: under force_pure_kspace the query was ifft2c of log-compressed k-space."""
        from spectramr.data.normalization.kspace_log import (
            compress_kspace_log,
            decompress_kspace_log,
        )
        from spectramr.infrastructure.physics.fft_ops import ifft2c
        from spectramr.models.blocks.attention_domains import complex_to_interleaved

        gen = self._gen("dual_domain", kspace_log_scaled=True).eval()
        seen = {}

        class _Recorder(torch.nn.Module):
            def forward(self, value, guidance):
                seen["guidance"] = guidance
                return value

        gen.backbone.phase_safe_attention = _Recorder()
        torch.manual_seed(0)
        k_lin = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
        x = complex_to_interleaved(compress_kspace_log(k_lin))
        with torch.no_grad():
            gen(x, torch.tensor([3]), mask=torch.ones(1, 1, 16, 16), generator_dc=False)
        expected = complex_to_interleaved(ifft2c(decompress_kspace_log(compress_kspace_log(k_lin))))
        torch.testing.assert_close(seen["guidance"], expected, rtol=1e-4, atol=1e-4)


def test_contrast_idx_without_an_embedding_raises():
    """PLANTED: a generator with num_contrasts=0 used to drop contrast_idx in silence."""
    gen = TestBridgeAttentionEqualised._gen("none").eval()
    with pytest.raises(Exception, match="num_contrasts=0"):
        gen(torch.randn(1, 8, 16, 16), torch.tensor([3]), mask=torch.ones(1, 1, 16, 16), contrast_idx=torch.tensor([1]))


class TestInternalDCBackboneOwnsDC:
    """swin_diff_rec / diff_varnet pin measured bins themselves; the generator builds no DC layer."""

    @staticmethod
    def _gen(dc_method: str):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            KSpaceColdDiffusionGenerator,
        )

        return KSpaceColdDiffusionGenerator(
            in_channels=8,
            out_channels=8,
            base_channels=8,
            num_res_blocks=1,
            backbone={"type": "diff_varnet"},
            attention_type="none",
            timesteps=8,
            sampling_steps=4,
            dc_method=dc_method,
            kspace_log_scaled=False,
            force_pure_kspace=False,
            condition_with_smaps=False,
            acceleration_type="equispaced",
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
        )

    def test_hard_builds_no_second_layer(self):
        assert self._gen("hard").dc_layer is None

    def test_a_non_hard_method_is_refused(self):
        """PLANTED: a Wiener layer on top of the backbone's pin acted a second time."""
        with pytest.raises(Exception, match="runs its own hard data consistency"):
            self._gen("wiener_gain")


class TestConditioningDefects:
    """A cold-diffusion backbone must read t, and the contrast when contrasts are declared."""

    @staticmethod
    def _defects(**kw):
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
            backbone_kwargs_defects,
        )

        return backbone_kwargs_defects(kw)

    @pytest.mark.parametrize("backbone", ["swinir", "restormer", "swin_transformer", "vision_transformer"])
    def test_a_backbone_that_never_reads_t_is_refused(self, backbone):
        """PLANTED: these forwards drop ``timesteps``, so every rung looks the same to them."""
        assert any("never reads the diffusion timestep" in d for d in self._defects(backbone={"type": backbone}))

    @pytest.mark.parametrize("backbone", ["swin_diff_rec_kan", "diff_varnet_kan"])
    def test_declared_contrasts_on_a_contrast_blind_backbone_are_refused(self, backbone):
        """PLANTED: the KAN variants drop ``contrast_idx`` (probe |d out / d contrast| = 0)."""
        assert any("ignores the contrast embedding" in d for d in self._defects(backbone={"type": backbone}, num_contrasts=3))
        assert not any("contrast" in d for d in self._defects(backbone={"type": backbone}, num_contrasts=0))

    @pytest.mark.parametrize(
        "backbone", ["complex_unet", "unet", "nafnet", "swin_diff_rec", "diff_varnet", "vision_mamba"]
    )
    def test_conditioned_backbones_pass(self, backbone):
        defects = self._defects(backbone={"type": backbone}, num_contrasts=3)
        assert not any("timestep" in d or "contrast embedding" in d for d in defects)

    def test_every_chain_backbone_is_classified(self):
        from spectramr.models.generators.backbone_capabilities import (
            BACKBONE_CAPABILITIES,
            backbone_reads_timestep,
        )
        from spectramr.models.generators.kspace_cold_diffusion.constants import (
            CONTRAST_CONDITIONED_CHAIN_BACKBONES,
        )

        chain = {n for n, c in BACKBONE_CAPABILITIES.items() if c.refuses_ignored_contrast}
        timed = {n for n in chain if backbone_reads_timestep(n)}
        assert timed >= CONTRAST_CONDITIONED_CHAIN_BACKBONES
        # Exact sets, so a backbone added to the chain is classified on purpose, not by omission.
        time_blind = {"restormer", "swin_transformer", "swinir", "vision_transformer"}
        assert chain - timed == time_blind
        contrast_blind = {"diff_varnet_kan", "swin_diff_rec_kan"}
        assert chain - CONTRAST_CONDITIONED_CHAIN_BACKBONES == time_blind | contrast_blind

    def test_the_contrast_index_route_refuses_a_missing_or_stray_index(self):
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.conditioning import (
            contrast_index_route,
        )

        assert contrast_index_route("embedding", True, 3) == "embed"
        assert contrast_index_route("ignored_by_backbone", True, 3) == "none"
        assert contrast_index_route("off", False, 0) == "none"
        with pytest.raises(ConfigurationError, match="received no contrast_idx"):
            contrast_index_route("embedding", False, 3)
        with pytest.raises(ConfigurationError, match="num_contrasts=0"):
            contrast_index_route("off", True, 0)
        with pytest.raises(ValueError, match="unknown contrast_conditioning mode"):
            contrast_index_route("film", False, 0)

    def test_forward_without_timesteps_raises(self):
        """PLANTED: the real forward refuses a missing t instead of conditioning on t=0."""
        gen = object.__new__(KSpaceColdDiffusionGenerator)  # the method only, no model build
        assert KSpaceColdDiffusionGenerator.requires_timesteps is True
        with pytest.raises(ValueError, match="received no timesteps"):
            KSpaceColdDiffusionGenerator.forward(gen, torch.zeros(1, 2, 8, 8))

    def test_a_single_contrast_is_refused(self):
        """PLANTED: one contrast id is a learned constant, not conditioning."""
        assert any("at least two contrasts" in d for d in self._defects(backbone={"type": "unet"}, num_contrasts=1))


@requires_cuda_for_mamba
def test_a_vision_mamba_generator_conditions_on_the_contrast(monkeypatch) -> None:
    """PLANTED: the generator built a contrast embedding that MambaUNet dropped in **kwargs."""
    from spectramr.models.blocks.kspace_geometry_encoding import support_forward_kwargs

    # The Gated-Conv fallback stands in for the CUDA SSM kernel; only the conditioning is under test.
    monkeypatch.setenv("SPECTRAMR_ALLOW_MAMBA_FALLBACK", "1")
    torch.manual_seed(0)
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="hard",
        kspace_log_scaled=True,
        backbone={
            "type": "vision_mamba",
            "params": {"mamba_config": {"d_state": 4, "d_conv": 2, "linearization_mode": "raster"}},
        },
        num_contrasts=2,
        condition_with_smaps=False,
        use_dc=False,
    ).eval()
    x = torch.randn(1, 2, 16, 16)
    x[..., ::2, :] = 0
    t = torch.tensor([3])
    support = support_forward_kwargs(model, x)
    with torch.no_grad():
        first = model(x, t, contrast_idx=torch.tensor([0]), **support)
        second = model(x, t, contrast_idx=torch.tensor([1]), **support)
    first = first[0] if isinstance(first, tuple) else first
    second = second[0] if isinstance(second, tuple) else second
    assert (first - second).abs().max() > 1e-6


def test_the_adaptive_dc_layers_are_linear_domain_methods() -> None:
    """adaptive/kan_adaptive blend on linear k-space, so an arm must declare its log scaling."""
    from spectramr.infrastructure.physics.dc_plan import LINEAR_DOMAIN_DC_METHODS

    assert {"adaptive", "kan_adaptive"} <= LINEAR_DOMAIN_DC_METHODS


class TestBuildDCLayer:
    """``build_dc_layer`` is the one constructor of the generator's DC layer."""

    def test_an_arms_ta_fsdc_taper_reaches_the_layer(self):
        """PLANTED: the stress harness built TA-FSDC without the arm's declared ACS taper."""
        from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
            build_dc_layer,
            dc_layer_model_kwargs,
        )

        kw = dc_layer_model_kwargs({"ta_fsdc_acs_taper": "hann", "kan_dc_kwargs": None})
        assert kw == {
            "kan_dc_kwargs": {},
            "ta_fsdc_acs_taper": "hann",
            "wiener_learnable_beta": None,
            "wiener_floor": None,
        }
        layer = build_dc_layer(
            DCPlan("target_aware_fsdc", None), dc_weight=1.0, log_scaled=True, target_channels=8, **kw
        )
        assert layer.acs_taper == "hann"

    @pytest.mark.parametrize(
        ("method", "cls_name"),
        [
            ("soft", "SoftDataConsistency"),
            ("noise_adjusted", "NoiseAdjustedDataConsistency"),
            ("adaptive", "AdaptiveDataConsistency"),
            ("kan_adaptive", "KANAdaptiveDataConsistency"),
            ("noise_adaptive", "NoiseAdaptiveDataConsistency"),
            ("wiener_gain", "WienerGainDataConsistency"),
            ("hard", "HardDataConsistency"),
            ("target_aware_fsdc", "TargetAwareFSDC"),
        ],
    )
    def test_each_method_builds_its_layer_with_the_log_flag(self, method, cls_name):
        from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
            build_dc_layer,
        )

        layer = build_dc_layer(DCPlan(method, None), dc_weight=1.0, log_scaled=True, target_channels=8)
        assert type(layer).__name__ == cls_name
        if method != "hard":  # replacement commutes with log1p and takes no flag
            assert layer.log_scaled is True

    def test_an_unknown_method_raises(self):
        from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
            build_dc_layer,
        )

        with pytest.raises(ValueError, match="no DC layer"):
            build_dc_layer(DCPlan("simple", None), dc_weight=1.0, log_scaled=False)

    def test_the_wiener_trust_is_frozen_when_declared(self):
        from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
            build_dc_layer,
            dc_layer_model_kwargs,
        )

        kw = dc_layer_model_kwargs({"wiener_learnable_beta": False})
        frozen = build_dc_layer(DCPlan("wiener_gain", None), dc_weight=1.0, log_scaled=True, **kw)
        default = build_dc_layer(DCPlan("wiener_gain", None), dc_weight=1.0, log_scaled=True)
        assert not any(p.requires_grad for p in frozen.parameters())
        assert any(p.requires_grad for p in default.parameters())

    @pytest.mark.parametrize("basis", ["committed", "identity"])
    def test_the_guard_is_built_in_the_planned_basis(self, basis):
        from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
            build_dc_layer,
        )

        layer = build_dc_layer(
            DCPlan("whitened_guard", basis), dc_weight=1.0, log_scaled=False, guard_radius=3.0
        )
        assert layer.noise_basis == basis


def test_wiener_gain_telemetry_carries_the_gain_spread_and_bound_fraction():
    """No generator build: the telemetry method reads only ``self.dc_layer``."""
    from types import SimpleNamespace

    from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    layer = WienerGainDataConsistency(log_scaled=False)
    layer._last_gain_stats = torch.tensor([1.5, 1.0, 2.0, 0.25])
    out = KSpaceColdDiffusionGenerator.get_kan_trust_map_telemetry(SimpleNamespace(dc_layer=layer))
    assert float(out["wiener_gain/alpha_min"]) == 1.0
    assert float(out["wiener_gain/alpha_max"]) == 2.0
    assert float(out["wiener_gain/alpha_bound_frac"]) == 0.25


def test_a_prepended_reference_is_decompressed_by_a_transformer_stem():
    """PLANTED: the stem was told only the target width, so with a prepended reference it
    decompressed the reference coils and left the target compressed."""
    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=16,
        num_layers=2,
        backbone={"type": "dit", "params": {"num_layers": 1, "num_heads": 2, "patch_size": 8}},
        attention_type="none",
        image_size=32,
        timesteps=4,
        sampling_steps=2,
        dc_method="hard",
        kspace_log_scaled=True,
        force_pure_kspace=True,
        reference_channels=8,
        condition_with_smaps=False,
    )
    assert gen.backbone.backbone.stem.lift.log_scaled_channels == 16


def test_the_geometry_planes_reach_a_transformer_stem_as_geometry():
    """PLANTED: a stem that took the appended planes for field would inverse-FFT them."""
    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=16,
        num_layers=2,
        backbone={"type": "dit", "params": {"num_layers": 1, "num_heads": 2, "patch_size": 8}},
        attention_type="none",
        image_size=32,
        timesteps=4,
        sampling_steps=2,
        dc_method="hard",
        kspace_log_scaled=False,
        force_pure_kspace=True,
        condition_with_smaps=False,
    )
    lift = gen.backbone.backbone.stem.lift
    assert lift.geometry_channels == 2 * gen.kspace_geometry_channels > 0


def test_a_generator_that_owns_dc_exposes_pre_dc():
    assert _pre_dc_generator().exposes_pre_dc is True


def test_a_backbone_with_internal_dc_does_not_expose_pre_dc():
    """Its ``x_pre_dc`` is already pinned to the measurement, which at t=0 is the input."""
    model = _dc_generator(
        dc_method="hard", backbone={"type": "diff_varnet"}, kspace_log_scaled=False
    )
    assert model.dc_layer is None
    assert model.exposes_pre_dc is False


@pytest.mark.parametrize("n", [6, 8, 10, 12, 14])
def test_kspace_crop_and_pad_keep_dc_on_the_fft2c_centre(n):
    """A constant image is a delta at ``N // 2``; crop and pad must keep it at the centre bin."""
    from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
    from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import KSpacePad
    from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceCrop

    k = fft2c(torch.ones(1, 1, n, n, dtype=torch.complex64))
    assert k.abs()[0, 0, n // 2, n // 2] > 1.0

    small = KSpaceCrop(2)(k)
    m = n // 2
    assert small.abs().argmax().item() == (m // 2) * m + m // 2
    # Centred DC transforms back to a constant image with no phase ramp.
    img = ifft2c(small)
    assert torch.allclose(img, img[..., :1, :1].expand_as(img), atol=1e-5)

    big = KSpacePad(2, taper_fraction=0.0)(small)
    assert big.abs().argmax().item() == (n // 2) * n + n // 2


def test_smaps_coil_mismatch_bypass_is_logged_once_and_recorded(caplog):
    """The SENSE bypass on a coil-count mismatch stays tolerated but is no longer silent."""
    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        kspace_log_scaled=False,
    )
    x = torch.randn(1, 8, 16, 16)
    smaps = torch.randn(1, 4, 16, 16)  # 2 complex coils against 4 predicted
    assert model.sense_projection_bypassed is False
    with caplog.at_level("WARNING"):
        model(x, timesteps=torch.tensor([10]), smaps=smaps, **_measurement_kwargs(x))
        model(x, timesteps=torch.tensor([10]), smaps=smaps, **_measurement_kwargs(x))
    assert model.sense_projection_bypassed is True
    assert sum("SENSE projection NOT applied" in r.getMessage() for r in caplog.records) == 1


def test_odd_channel_kspace_raises_instead_of_zero_padding():
    """An odd real-stacked channel count must raise, not be zero-padded into fake coils."""
    model = KSpaceColdDiffusionGenerator(
        in_channels=4,
        out_channels=4,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        kspace_log_scaled=False,
        dc_method="none",
        reverse_dc="unconstrained",
        reverse_sampling_mode="replace_freeze_dc",
    )
    x = torch.randn(1, 3, 16, 16)
    with pytest.raises(ValueError, match="odd channel count"):
        model(x, timesteps=torch.tensor([10]), **_measurement_kwargs(x))


@pytest.mark.parametrize("n", [8, 9, 12, 16])
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_kspace_pad_taper_is_centred_on_dc(n, alpha):
    """A window symmetric about ``N // 2`` keeps a real image real through the pad."""
    from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
    from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import KSpacePad

    window = KSpacePad._tukey_1d(n, alpha, torch.device("cpu"), torch.float32)
    offsets = torch.arange(1, (n - 1) // 2 + 1)
    assert torch.allclose(window[n // 2 + offsets], window[n // 2 - offsets])

    torch.manual_seed(0)
    k = fft2c(torch.randn(1, 1, n, n).to(torch.complex64))
    pad = KSpacePad(2, taper_fraction=alpha)
    upsampled = ifft2c(torch.complex(pad(k.real), pad(k.imag)))
    assert upsampled.imag.abs().max() < 1e-5 * upsampled.real.abs().max()


# ---------------------------------------------------------------------------
# Registered capabilities the generator reads: coil maps, contrast, provenance.
# ---------------------------------------------------------------------------

_COILS, _SIDE = 4, 16


def _unrolled_generator(backbone_type: str, **knobs) -> KSpaceColdDiffusionGenerator:
    declared = {**_SEAMLESS_KWARGS[backbone_type], **knobs}
    return KSpaceColdDiffusionGenerator(
        in_channels=2 * _COILS,
        out_channels=2 * _COILS,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        timesteps=8,
        sampling_steps=8,
        dc_method="hard",
        reverse_sampling_mode="single_call_dc",
        num_contrasts=3,
        **to_node({"backbone_type": backbone_type, **declared}),
    )


def _unrolled_batch() -> dict:
    torch.manual_seed(0)
    maps = torch.randn(1, _COILS, _SIDE, _SIDE, dtype=torch.complex64)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = torch.zeros(1, 1, _SIDE, _SIDE)
    mask[..., ::2] = 1
    mask[..., 6:10] = 1
    measured = torch.randn(1, 2 * _COILS, _SIDE, _SIDE) * mask
    return {
        "x": measured,
        "timesteps": torch.tensor([3]),
        "mask": mask,
        "kspace_measured": measured,
        "smaps": maps,
        "contrast_idx": torch.tensor([1]),
    }


def _spy_on_backbone(model: KSpaceColdDiffusionGenerator) -> dict:
    """Record what reaches the inner backbone, keeping its keyword-only signature."""
    inner = model.backbone.backbone
    original = inner.forward
    seen: dict = {}

    def spy(x, *, mask=None, smaps=None):
        seen.update(mask=mask, smaps=smaps)
        return original(x, mask=mask, smaps=smaps)

    inner.forward = spy
    return seen


_PROVIDED = {
    "e2e_varnet_sens_maps": "provided",
    "e2e_varnet_sens_chans": None,
    "e2e_varnet_sens_pools": None,
}


@pytest.mark.parametrize(
    ("backbone_type", "knobs", "reaches"),
    [
        ("modl", {}, True),
        ("e2e_varnet", _PROVIDED, True),
        ("e2e_varnet", {}, False),
    ],
)
def test_smaps_reach_only_a_backbone_declaring_it_reads_them(backbone_type, knobs, reaches):
    model = _unrolled_generator(backbone_type, **knobs)
    seen = _spy_on_backbone(model)
    batch = _unrolled_batch()
    model(batch.pop("x"), **batch)
    assert seen["mask"] is not None
    assert (seen["smaps"] is not None) is reaches


@pytest.mark.parametrize("backbone_type", ["e2e_varnet", "modl"])
def test_a_backbone_that_ignores_contrast_gets_no_embedding(backbone_type):
    model = _unrolled_generator(backbone_type)
    assert not hasattr(model, "contrast_embedding")
    assert model.contrast_conditioning == "ignored_by_backbone"
    assert model.mechanism_record["contrast_conditioning"] == "ignored_by_backbone"


def test_a_contrast_reading_backbone_keeps_its_embedding():
    model = KSpaceColdDiffusionGenerator(
        in_channels=2, out_channels=2, base_channels=8, num_layers=2, num_contrasts=3
    )
    assert model.contrast_conditioning == "embedding" and hasattr(model, "contrast_embedding")
    assert model.mechanism_record is None


@pytest.mark.parametrize("backbone_type", ["e2e_varnet", "modl"])
def test_the_mechanism_record_stamps_every_knob(backbone_type):
    record = _unrolled_generator(backbone_type).mechanism_record
    for key, value in _SEAMLESS_KWARGS[backbone_type].items():
        if key.startswith(f"{backbone_type}_"):
            assert record[key] == value
    assert record["timestep"] == "ignored (rung read from mask)"
    assert "pre_dc" in record
    if backbone_type == "e2e_varnet":
        assert "phase-encode" in record["acs"]
    else:
        assert record["denoiser_bn_momentum"] == pytest.approx(0.1)
        assert record["deviations"] and all(isinstance(d, str) for d in record["deviations"])
    # The projection is the generator's, so the backbone no longer asserts it.
    assert "sense_projection" not in record
    assert "sense_projection" in record["generator"]


@pytest.mark.parametrize("backbone_type", ["e2e_varnet", "modl"])
def test_an_unrolled_backbone_runs_end_to_end_through_the_generator(backbone_type):
    model = _unrolled_generator(backbone_type).train()
    batch = _unrolled_batch()
    x = batch.pop("x")
    out = model(x, **batch)
    assert isinstance(out, tuple) and len(out) == 2
    x_out, x_pre_dc = out
    assert x_out.shape == x_pre_dc.shape == x.shape
    assert model.exposes_pre_dc


def _score_mri_generator() -> KSpaceColdDiffusionGenerator:
    return KSpaceColdDiffusionGenerator(
        in_channels=2 * _COILS,
        out_channels=2 * _COILS,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        force_pure_kspace=True,
        timesteps=8,
        sampling_steps=8,
        dc_method="hard",
        reverse_sampling_mode="single_call_dc",
        num_contrasts=3,
        **to_node({"backbone_type": "score_mri", **_SEAMLESS_KWARGS["score_mri"], "kspace_log_scaled": True}),
    )


def test_a_score_prior_backbone_is_exposed_and_declines_the_pre_dc_probe():
    model = _score_mri_generator()
    inner = model.backbone.backbone
    assert model.score_prior is inner and model.exposes_pre_dc is False
    assert model.contrast_conditioning == "ignored_by_backbone"
    assert model.mechanism_record["backbone"] == "score_mri"
    # The prior is reached through the property, never registered a second time.
    assert not any(k.startswith("score_prior") for k in model.state_dict())
    assert _unrolled_generator("modl").score_prior is None


def test_a_score_prior_runs_through_the_generator_and_keeps_the_measured_bins():
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    model = _score_mri_generator().eval()
    batch = _unrolled_batch()
    batch["x"] = batch["kspace_measured"] = compress_kspace_log(batch["x"], channel_dim=1)
    x = batch.pop("x")
    with torch.no_grad():
        out = model(x, **batch)
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == x.shape and torch.isfinite(out).all()
    measured = batch["mask"].expand_as(out).bool()
    assert torch.equal(out[measured], x[measured])


def _attention_generator(
    attention_type: str, *, kspace: bool, backbone_type: str = "complex_unet", **extra
):
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        attention_type=attention_type,
        backbone={"type": backbone_type},
        force_pure_kspace=kspace,
        timesteps=8,
        sampling_steps=8,
        **extra,
    )


def _set_attention_blocks(model: nn.Module) -> list[nn.Module]:
    from spectramr.models.blocks.attention import KernelizedAttention, LinearAttention

    return [m for m in model.modules() if isinstance(m, (LinearAttention, KernelizedAttention))]


def _block_permutation_error(block: nn.Module, x: torch.Tensor) -> float:
    perm = torch.randperm(x.shape[-2] * x.shape[-1], generator=torch.Generator().manual_seed(1))
    inv = torch.argsort(perm)
    with torch.no_grad():
        ref = block(x)
        out = block(x.flatten(2)[:, :, perm].reshape(x.shape)).flatten(2)[:, :, inv]
    return float((out.reshape(x.shape) - ref).norm() / ref.norm())


@pytest.mark.parametrize("attention_type", ["self", "kernelized"])
def test_kspace_set_attention_carries_the_grid_code(attention_type):
    blocks = _set_attention_blocks(_attention_generator(attention_type, kspace=True))
    assert blocks and all(b.positional == "kspace_grid" for b in blocks)
    block = blocks[0].eval()
    torch.manual_seed(0)
    x = torch.randn(2, block.channels, 8, 8)
    assert _block_permutation_error(block, x) > 1e-4


@pytest.mark.parametrize(
    ("backbone_type", "extra"), [("complex_unet", {}), ("unet", {"use_complex_conv": True})]
)
@pytest.mark.parametrize("attention_type", ["self", "kernelized"])
def test_image_domain_set_attention_state_is_unchanged(
    attention_type, backbone_type, extra, monkeypatch
):
    """The pre-change build (no positional argument) and the current one share every key and value."""
    import spectramr.models.blocks.kspace_attention_registry as kcg

    now = _attention_generator(attention_type, kspace=False, backbone_type=backbone_type, **extra)
    blocks = _set_attention_blocks(now)
    assert blocks and all(b.positional == "none" for b in blocks)
    for name in ("LinearAttention", "KernelizedAttention"):
        cls = getattr(kcg, name)
        monkeypatch.setattr(
            kcg, name, lambda *a, _cls=cls, positional="none", **k: _cls(*a, **k)
        )
    before = _attention_generator(
        attention_type, kspace=False, backbone_type=backbone_type, **extra
    )
    ref, cur = before.state_dict(), now.state_dict()
    assert list(ref) == list(cur)
    assert all(torch.equal(ref[k], cur[k]) for k in ref)


@pytest.mark.parametrize("attention_type", ["self", "kernelized"])
def test_a_position_blind_kspace_attention_checkpoint_is_refused(attention_type):
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.models.blocks.kspace_grid_positions import ATTENTION_ARCH_VERSION_KEY

    model = _attention_generator(attention_type, kspace=True)
    old = {
        k: v
        for k, v in model.state_dict().items()
        if ATTENTION_ARCH_VERSION_KEY not in k and "positional_code" not in k
    }
    with pytest.raises(ConfigurationError, match="attention architecture v1"):
        model.load_state_dict(old, strict=False)


@pytest.mark.parametrize("backbone_type", ["e2e_varnet", "modl"])
def test_the_mechanism_record_states_the_generator_dc_and_projection(backbone_type):
    gen = _unrolled_generator(backbone_type).mechanism_record["generator"]
    assert gen["use_dc"] is True and gen["dc_method"] == "hard"
    assert gen["dc_layer"] is not None and gen["dc_owner"] == "generator"
    assert gen["sense_projection_bypassed_observed"] is False
    assert gen["num_timesteps"] == 8


def test_the_mechanism_record_reflects_use_dc_false():
    """The unrolled seats refuse use_dc: false, so a recording stub stands in for one."""
    model = _attention_generator("none", kspace=True, use_dc=False)
    model.backbone.backbone.mechanism_record = {"backbone": "stub"}
    off = model.mechanism_record["generator"]
    assert off["use_dc"] is False and off["dc_method"] is None
    assert off["dc_layer"] is None and off["dc_owner"] is None


def test_the_score_prior_record_carries_the_generator_state():
    gen = _score_mri_generator().mechanism_record["generator"]
    assert gen["use_dc"] is True and gen["dc_method"] == "hard"


def test_a_backbone_without_a_record_still_records_none():
    model = _attention_generator("none", kspace=True)
    assert model.mechanism_record is None


class TestNetworkKspaceUnits:
    """``network_kspace_units``: the bridge's backbone reads k / sigma, and sigma reaches every call."""

    _KW: ClassVar[dict] = {
        "in_channels": 2,
        "out_channels": 2,
        "base_channels": 8,
        "num_layers": 2,
        "attention_type": "none",
        "backbone": {"type": "complex_unet"},
        "force_pure_kspace": True,
        "condition_with_smaps": False,
        "timesteps": 8,
        "dc_method": "none",
        "reverse_dc": "unconstrained",
        "reverse_sampling_mode": "replace_freeze_dc",
        "kspace_log_scaled": False,
        "dc_noise_sigma_source": "whitened",
    }
    _SIGMA = torch.tensor([0.5, 4.0])

    def _gen(self, **extra) -> KSpaceColdDiffusionGenerator:
        torch.manual_seed(0)
        return KSpaceColdDiffusionGenerator(**{**self._KW, **extra}).eval()

    @staticmethod
    def _x() -> torch.Tensor:
        return 5.0 * torch.randn(2, 2, 16, 16, generator=torch.Generator().manual_seed(1))

    def _forward(self, gen, x, **kw):
        with torch.no_grad():
            out = gen(x, timesteps=torch.tensor([3, 3]), mask=torch.ones(2, 1, 16, 16), **kw)
        return out[0] if isinstance(out, tuple) else out

    def test_every_sample_reverse_step_hands_the_bridge_sigma(self) -> None:
        """PLANTED: without the sample() stash the bare reverse calls carry no sigma and raise."""
        gen = self._gen(network_kspace_units="noise_log1p")
        seen: list[torch.Tensor | None] = []
        gen.backbone.register_forward_pre_hook(
            lambda _m, _a, kw: seen.append(kw.get("measurement_noise_sigma")), with_kwargs=True
        )
        x = self._x()
        with torch.no_grad():
            gen.sample(
                measurement=x,
                mask=torch.ones_like(x),
                inference_timesteps=3,
                measurement_noise_sigma=self._SIGMA,
            )
        assert len(seen) >= 2
        for sigma in seen:
            assert sigma is not None
            torch.testing.assert_close(sigma, self._SIGMA)
        assert gen._current_noise_sigma is None, "the stash outlived its reverse loop"

    def test_a_forward_without_sigma_raises(self) -> None:
        gen = self._gen(network_kspace_units="noise")
        with pytest.raises(ValueError, match="needs measurement_noise_sigma"):
            self._forward(gen, self._x())

    def test_the_backbone_reads_log1p_noise_units_and_its_output_is_expanded(self) -> None:
        gen = self._gen(network_kspace_units="noise_log1p")
        seen: dict[str, torch.Tensor] = {}
        gen.backbone.backbone.register_forward_hook(
            lambda _m, args, out: seen.update(inp=args[0].detach(), out=out.detach())
        )
        x = self._x()
        out = self._forward(gen, x, measurement_noise_sigma=self._SIGMA)
        sigma = self._SIGMA.reshape(-1, 1, 1)

        def modulus(t: torch.Tensor) -> torch.Tensor:
            return torch.sqrt(t[:, 0] ** 2 + t[:, 1] ** 2)

        torch.testing.assert_close(
            modulus(seen["inp"]), torch.log1p(modulus(x) / sigma), atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            modulus(out), sigma * torch.expm1(modulus(seen["out"])), atol=1e-4, rtol=1e-4
        )

    def test_output_residual_adds_the_input_in_the_prediction_units(self) -> None:
        """PLANTED: a residual added outside the encode/decode pair would return x * sigma-ish, not x."""
        gen = self._gen(network_kspace_units="noise_log1p", output_residual="input")
        gen.backbone.backbone.register_forward_hook(lambda _m, _a, out: torch.zeros_like(out))
        x = self._x()
        out = self._forward(gen, x, measurement_noise_sigma=self._SIGMA)
        torch.testing.assert_close(out, x, atol=1e-5 * float(x.abs().max()), rtol=1e-6)

    def test_none_builds_the_same_model_and_output(self) -> None:
        bare, declared = self._gen(), self._gen(network_kspace_units="none")
        assert list(bare.state_dict()) == list(declared.state_dict())
        assert [k for k in bare.state_dict() if k.startswith("network_kspace_units")] == [
            "network_kspace_units_none"
        ]
        seen: list[dict] = []
        declared.backbone.register_forward_pre_hook(
            lambda _m, _a, kw: seen.append(dict(kw)), with_kwargs=True
        )
        x = self._x()
        reference = self._forward(bare, x)
        torch.testing.assert_close(
            self._forward(declared, x, measurement_noise_sigma=self._SIGMA), reference, rtol=0, atol=0
        )
        assert "measurement_noise_sigma" not in seen[0]

    def test_s_map_spectra_stay_unencoded(self) -> None:
        """PLANTED: encoding every channel would divide the S-map spectra by sigma too."""
        x = self._x()
        smaps = torch.randn(2, 1, 16, 16, dtype=torch.complex64, generator=torch.Generator().manual_seed(2))
        inputs: dict[str, torch.Tensor] = {}
        for units in ("none", "noise"):
            gen = self._gen(condition_with_smaps=True, network_kspace_units=units)
            gen.backbone.backbone.register_forward_pre_hook(
                lambda _m, args, units=units: inputs.update({units: args[0].detach()})
            )
            self._forward(gen, x, smaps=smaps, measurement_noise_sigma=self._SIGMA)
        sigma = self._SIGMA.reshape(-1, 1, 1, 1)
        torch.testing.assert_close(inputs["noise"][:, :2], inputs["none"][:, :2] / sigma)
        torch.testing.assert_close(inputs["noise"][:, 2:4], inputs["none"][:, 2:4], rtol=0, atol=0)

    def test_a_volume_repeats_each_sigma_over_its_slices(self) -> None:
        """PLANTED: without the depth repeat, 2 sigmas meet 6 slices and the seat raises."""
        gen = self._gen(network_kspace_units="noise_log1p")
        x = 5.0 * torch.randn(2, 3, 2, 16, 16, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            out = gen(
                x,
                timesteps=torch.tensor([3, 3]),
                mask=torch.ones(2, 1, 16, 16, 3),
                measurement_noise_sigma=self._SIGMA,
            )
        out = out[0] if isinstance(out, tuple) else out
        for d in range(3):
            torch.testing.assert_close(
                out[..., d], self._forward(gen, x[:, d], measurement_noise_sigma=self._SIGMA)
            )

    def test_the_bridge_repeats_sigma_over_a_trailing_depth(self) -> None:
        """PLANTED: the bridge's own [B, C, H, W, D] flatten needs the same per-slice repeat."""
        gen = self._gen(network_kspace_units="noise_log1p", kspace_geometry_planes=[])
        bridge = gen.backbone
        x = 5.0 * torch.randn(2, 2, 16, 16, 3, generator=torch.Generator().manual_seed(4))
        extra = {"max_timesteps": 8.0, "timestep_scale": gen._timestep_embedding_scale}
        with torch.no_grad():
            out = bridge(x, torch.full((6,), 3), measurement_noise_sigma=self._SIGMA, **extra)
            for d in range(3):
                torch.testing.assert_close(
                    out[..., d],
                    bridge(x[..., d], torch.full((2,), 3), measurement_noise_sigma=self._SIGMA, **extra),
                )

    def test_a_checkpoint_loads_only_into_its_own_units(self) -> None:
        from spectramr.domain.exceptions import ConfigurationError

        none, log1p = self._gen(), self._gen(network_kspace_units="noise_log1p")
        assert "network_kspace_units_noise_log1p" in log1p.state_dict()
        log1p.load_state_dict(self._gen(network_kspace_units="noise_log1p").state_dict())
        with pytest.raises(ConfigurationError, match="network_kspace_units='noise_log1p'"):
            none.load_state_dict(log1p.state_dict())
        with pytest.raises(ConfigurationError, match="network_kspace_units='none'"):
            log1p.load_state_dict(none.state_dict())

    def test_the_audit_probe_supplies_sigma(self) -> None:
        gen = self._gen(network_kspace_units="noise")
        kwargs = gen.synthetic_forward_probe_kwargs(self._x())
        torch.testing.assert_close(kwargs["measurement_noise_sigma"], torch.ones(2))
        assert "measurement_noise_sigma" not in self._gen().synthetic_forward_probe_kwargs(self._x())

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"network_kspace_units": "noise_log"}, "unknown"),
            ({"force_pure_kspace": False}, "force_pure_kspace"),
            ({"dc_noise_sigma_source": "estimate"}, "noise_sigma_source"),
            ({"network_log_compress": True}, "network_log_compress"),
            ({"kspace_log_scaled": True}, "enable_log_scaling"),
            ({"backbone": {"type": "unet"}}, "PureKSpaceUNet"),
            ({"backbone": {"type": "diff_varnet"}, "force_pure_kspace": False, "network_kspace_units": "noise"}, "raw units"),
            ({"backbone": {"type": "sense_combined_unet"}}, "raw units"),
            ({"backbone": {"type": "classical_sense"}}, "solver"),
            ({"backbone": {"type": "score_mri"}}, "DSM"),
            ({"backbone": {"type": "score_mri"}, "force_pure_kspace": False, "network_kspace_units": "noise"}, "DSM"),
            ({"backbone": {"type": "dit"}}, "read their input as features"),
            ({"backbone": {"type": "kspace_former"}}, "read their input as features"),
            ({"backbone": {"type": "a_backbone_nobody_listed"}}, "read their input as features"),
        ],
    )
    def test_each_illegal_declaration_is_a_defect(self, change: dict, match: str) -> None:
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
            backbone_kwargs_defects,
        )

        kw = {**self._KW, "network_kspace_units": "noise_log1p", **change}
        defects = backbone_kwargs_defects(kw)
        assert any(match in d for d in defects), defects

    @pytest.mark.parametrize(
        "kw",
        [
            {"backbone": {"type": "dit"}, "force_pure_kspace": False, "network_kspace_units": "noise"},
            {"backbone": {"type": "kspace_masked"}, "network_kspace_units": "noise_log1p"},
            {"backbone": {"type": "kspace_ar"}, "network_kspace_units": "noise_asinh"},
            {"backbone": {"type": "dit"}, "network_kspace_units": "noise"},
            {"backbone": {"type": "e2e_varnet"}, "force_pure_kspace": False, "network_kspace_units": "noise"},
            {"network_kspace_units": "noise_asinh"},
        ],
    )
    def test_the_phase5_arm_declarations_are_legal(self, kw: dict) -> None:
        from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
            backbone_kwargs_defects,
        )

        defects = backbone_kwargs_defects({**self._KW, **kw})
        # e2e_varnet carries rules of its own; only this knob's verdict is asserted.
        assert not [d for d in defects if "network_kspace_units" in d], defects
        if kw.get("backbone", {}).get("type") != "e2e_varnet":
            assert defects == []


def test_sense_combined_probe_kwargs_supply_unit_rss_coil_maps() -> None:
    """PLANTED: the Tier-2 probe gave sense_combined_unet the anchor but no smaps, and forward raised."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        timesteps=8,
        sampling_steps=8,
        dc_method="hard",
        kspace_log_scaled=False,
        backbone={"type": "sense_combined_unet"},
        force_pure_kspace=False,
        condition_with_smaps=False,
        kspace_geometry_planes=[],
        acceleration_type="density_nested",
        mask_direction="phase",
        phase_encode_axis=-1,
        max_acceleration=4.0,
        center_fraction=0.25,
    )
    x = torch.randn(2, 8, 16, 16)
    kwargs = gen.synthetic_forward_probe_kwargs(x)
    smaps = kwargs["smaps"]
    assert smaps.shape == (2, 4, 16, 16) and smaps.is_complex()
    assert torch.allclose(smaps.abs().pow(2).sum(1), torch.ones(2, 16, 16), atol=1e-5)
    assert not torch.allclose(smaps[:, 0], smaps[:, 1]), "maps must differ per coil"
    assert torch.equal(smaps, gen.synthetic_forward_probe_kwargs(x)["smaps"])
    # The Tier-2 probe runs in train mode with a backward pass.
    out = gen.train()(x, timesteps=torch.tensor([3, 3]), **kwargs)
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.abs().mean().backward()


def test_an_unmeasured_acs_core_raises_value_error_like_the_process_check() -> None:
    """``kspace_process._check_core_fits`` raises ValueError for this failure; so does the anchor."""
    core = torch.zeros(1, 1, 8, 8)
    core[..., 3:5] = 1.0
    host = SimpleNamespace(
        _current_anchor=None,
        backbone_type="sense_combined",
        _anchor_core=lambda shape, device: core,
    )
    measured = torch.ones(1, 2, 8, 8, dtype=torch.complex64)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., 3] = 1.0
    with pytest.raises(ValueError, match="ACS core is not measured"):
        KSpaceColdDiffusionGenerator._anchor_kspace(
            host, {"kspace_measured": measured, "mask": mask}
        )
    mask[..., 4] = 1.0
    out = KSpaceColdDiffusionGenerator._anchor_kspace(
        host, {"kspace_measured": measured, "mask": mask}
    )
    torch.testing.assert_close(out, measured * core)


class TestBackboneKwargFilterCache:
    """The bridge reads the backbone's forward signature once, not every forward."""

    @staticmethod
    def _bridge(backbone: nn.Module):
        from spectramr.models.generators.kspace_cold_diffusion_generator import (
            FourierBridgeNetwork,
        )

        bridge = FourierBridgeNetwork.__new__(FourierBridgeNetwork)
        nn.Module.__init__(bridge)
        bridge.backbone = backbone
        return bridge

    class _Named(nn.Module):
        def forward(self, x, time=None, smaps=None):
            return x

    class _VarKw(nn.Module):
        def forward(self, x, **kwargs):
            return x

    def test_named_and_var_keyword_backbones(self) -> None:
        assert self._bridge(self._Named())._backbone_named_kwargs() == frozenset({"x", "time", "smaps"})
        assert self._bridge(self._VarKw())._backbone_named_kwargs() is None

    def test_signature_read_once_per_backbone(self, monkeypatch) -> None:
        import spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.measurement as kcg

        calls = []
        real = kcg.inspect.signature
        monkeypatch.setattr(kcg.inspect, "signature", lambda f: calls.append(f) or real(f))
        bridge = self._bridge(self._Named())
        for _ in range(5):
            bridge._backbone_named_kwargs()
        assert len(calls) == 1

    def test_reassigned_backbone_is_reread(self) -> None:
        bridge = self._bridge(self._Named())
        assert bridge._backbone_named_kwargs() is not None
        bridge.backbone = self._VarKw()
        assert bridge._backbone_named_kwargs() is None

    def test_interleave_is_a_view_of_the_stack(self) -> None:
        z = torch.randn(2, 3, 4, 5, dtype=torch.complex64)
        stacked = torch.stack([z.real, z.imag], dim=2)
        old = stacked.permute(0, 1, 2, 3, 4).contiguous().view(2, 6, 4, 5)
        new = stacked.view(2, 6, 4, 5)
        assert old.data_ptr() == new.data_ptr() == stacked.data_ptr()
        assert torch.equal(old, new)


def test_kan_kwargs_on_bridge_only_are_judged_without_the_bridge_width() -> None:
    """The kwargs check reads attention_sites: bridge_only's no-bridge refusal does not hide them."""
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.attention_defects import (
        generator_attention_kwargs_defects,
    )

    kw = {"attention_type": "bridge_only", "kan_dual_domain_kwargs": {"num_heads": 2}}
    defects = generator_attention_kwargs_defects("complex_unet", kw)
    assert defects and "not read by attention_type='none'" in defects[0]


def test_the_process_measurement_estimate_reaches_the_provenance_record() -> None:
    """The off-grid process's least-squares step count is stamped beside the residual."""
    record = {"method": "least_squares_cg", "iterations": 8}
    from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics

    stub = SimpleNamespace(
        output_residual="none",
        dc_layer=None,
        kspace_process=SimpleNamespace(measurement_estimate_record=lambda: record),
        # The operator record the provenance carries beside the residual.
        _train_reverse_operators=False,
        _sampler_name="cold_mri",
        _reverse_physics=resolve_reverse_physics("replace_freeze_dc", "hard"),
        _dc_method="hard",
        _sampler_sigma=0.0,
    )
    assert KSpaceColdDiffusionGenerator.provenance_record(stub)["measurement_estimate"] == record
    stub.kspace_process = SimpleNamespace()
    assert "measurement_estimate" not in KSpaceColdDiffusionGenerator.provenance_record(stub)


class TestInferenceOnlyOperators:
    """Which sampler operators the training forward never applies (no model is built)."""

    @staticmethod
    def _stub(sampler: str = "cold_mri", sigma: float = 0.0, train_ops: bool = False, **knobs):
        from types import SimpleNamespace

        from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics

        return SimpleNamespace(
            _sampler_name=sampler,
            _reverse_physics=resolve_reverse_physics("replace_freeze_dc", "hard", **knobs),
            _dc_method="hard",
            _sampler_sigma=sigma,
            _train_reverse_operators=train_ops,
        )

    def test_the_default_sampler_applies_none(self):
        assert KSpaceColdDiffusionGenerator.inference_only_operators(self._stub()) == frozenset()

    def test_the_decay_envelope_and_step_noise_are_inference_only(self):
        stub = self._stub(sigma=0.05, decay_envelope="per_sample")
        got = KSpaceColdDiffusionGenerator.inference_only_operators(stub)
        assert got == {"decay_envelope", "step_noise"}

    def test_a_generator_training_its_operators_leaves_only_step_noise(self):
        stub = self._stub(sigma=0.05, train_ops=True, decay_envelope="per_sample")
        assert KSpaceColdDiffusionGenerator.inference_only_operators(stub) == {"step_noise"}

    def test_another_sampler_reads_no_reverse_physics(self):
        stub = self._stub(sampler="dps_posterior", decay_envelope="per_sample")
        assert KSpaceColdDiffusionGenerator.inference_only_operators(stub) == frozenset()


def test_generator_has_no_p_losses_surface() -> None:
    # Training owns the loss; a generator-side p_losses was dead and could not run.
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    assert not hasattr(KSpaceColdDiffusionGenerator, "p_losses")
