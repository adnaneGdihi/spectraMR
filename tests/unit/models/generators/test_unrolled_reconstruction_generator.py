"""Regression tests for ``RegularizationBlock`` activation dispatch.

Pitfall #9/#10: ``RegularizationBlock`` previously appended a nonlinearity only
for ``activation in {'relu', 'leaky_relu'}`` with no else branch, so any other
value (typo 'gelu'/'silu') silently produced a purely-linear Conv2d+BatchNorm2d
stack with ZERO nonlinearity — a catastrophic silent degradation that still
passes smoke. Post-fix: an unknown activation RAISES, and the two valid values
still insert exactly one nonlinearity per layer (byte-identical numerics).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest
import torch
import torch.nn as nn

from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer
from spectramr.models.generators.unrolled_reconstruction_generator import (
    RegularizationBlock,
    UnrolledReconstructionGenerator,
)


def test_regularization_block_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="Unknown activation"):
        RegularizationBlock(activation="gelu")


def test_unrolled_generator_rejects_unknown_activation() -> None:
    # The bad activation propagates through to RegularizationBlock construction.
    with pytest.raises(ValueError, match="Unknown activation"):
        UnrolledReconstructionGenerator(activation="silu")


@pytest.mark.parametrize(
    "activation,expected",
    [("relu", nn.ReLU), ("leaky_relu", nn.LeakyReLU)],
)
def test_valid_activation_inserts_nonlinearity(activation, expected) -> None:
    block = RegularizationBlock(
        in_channels=1, out_channels=1, features=8, num_layers=3, activation=activation
    )
    modules = list(block.model)
    # Regression guard: a valid activation must yield a non-empty nonlinearity set
    # (the bug produced a purely-linear Conv+BN stack).
    acts = [m for m in modules if isinstance(m, (nn.ReLU, nn.LeakyReLU))]
    assert acts, "valid activation must insert a nonlinearity"
    assert all(isinstance(m, expected) for m in acts)


class TestVariationalNetworkOutputActivation:
    """Pitfall #9 for ``VariationalNetworkGenerator.output_activation``: the
    documented None/'none' -> Identity path stays, but an unrecognized STRING
    must raise instead of silently becoming Identity (a typo'd 'tanh' would
    otherwise ship an unbounded output while the YAML advertises a bounded
    one)."""

    @staticmethod
    def _build(output_activation):
        from spectramr.models.generators.unrolled_reconstruction_generator import (
            VariationalNetworkGenerator,
        )

        return VariationalNetworkGenerator(
            in_channels=2,
            out_channels=2,
            image_size=(16, 16),
            num_stages=1,
            features=8,
            output_activation=output_activation,
        )

    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, nn.Identity),
            ("none", nn.Identity),
            ("NONE", nn.Identity),
            ("tanh", nn.Tanh),
            ("Tanh", nn.Tanh),
            ("sigmoid", nn.Sigmoid),
            ("relu", nn.ReLU),
        ],
    )
    def test_valid_output_activation_resolves(self, value, expected):
        gen = self._build(value)
        assert isinstance(gen.output_activation, expected)

    @pytest.mark.parametrize("value", ["swish", "identity", "leaky_relu"])
    def test_unknown_output_activation_raises(self, value):
        with pytest.raises(ValueError, match="'none', 'tanh', 'sigmoid', 'relu'"):
            self._build(value)


class TestTheUnrolledModelCanRunDataConsistency:
    """#2327 blocker 2: DC returned complex, assumed unbatched maps, ignored num_coils."""

    @staticmethod
    def _inputs(batch: int = 2, coils: int = 4, size: int = 16):
        import torch

        torch.manual_seed(0)
        maps = torch.randn(batch, coils, size, size, dtype=torch.complex64)
        maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
        mask = torch.zeros(batch, 1, size, size)
        mask[..., ::2, :] = 1.0
        kspace = torch.randn(batch, coils, size, size, dtype=torch.complex64) * mask
        return torch.randn(batch, 2, size, size), kspace, mask, maps

    def test_a_multicoil_forward_runs_and_stays_real_interleaved(self) -> None:
        model = UnrolledReconstructionGenerator(
            in_channels=2,
            out_channels=2,
            image_size=(16, 16),
            num_cascades=2,
            features=8,
            num_coils=4,
            output_activation="none",
        )
        x, kspace, mask, maps = self._inputs()
        out = model(x, kspace_measured=kspace, mask=mask, sensitivity_maps=maps)
        assert out.shape == (2, 2, 16, 16) and not out.is_complex()

    def test_dc_mode_selects_the_step(self) -> None:
        """Hard is A^H(My + (1-M)FSx); soft at 0.5 is another step."""
        import torch

        from spectramr.infrastructure.physics.fft_ops import sense_forward

        _, _, mask, maps = self._inputs()
        truth = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
        kspace = sense_forward(truth, maps, mask)
        dc = {}
        for mode in ("soft", "hard"):
            torch.manual_seed(0)
            model = UnrolledReconstructionGenerator(
                in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=1, features=8,
                num_coils=4, output_activation="none", lambda_dc=0.5, dc_mode=mode,
            )
            layer: Any = model.dc_layers[0]
            layer.A.set_coil_sensitivities(maps)
            layer.A.set_mask(mask)
            dc[mode] = layer(truth + 1.0, kspace)
        assert not torch.allclose(dc["soft"], dc["hard"], atol=1e-3)
        # A^H(M y + (1 - M) F S x), from the definition.
        full = sense_forward(truth + 1.0, maps, None)
        from spectramr.infrastructure.physics.fft_ops import sense_adjoint

        expected = sense_adjoint(kspace * mask + full * (1 - mask), maps)
        torch.testing.assert_close(dc["hard"], expected, atol=1e-5, rtol=1e-5)

    def test_an_unknown_dc_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="'soft' or 'hard'"):
            UnrolledReconstructionGenerator(dc_mode="gradient_descent")

    def test_a_coil_count_the_model_was_not_built_for_raises(self) -> None:
        model = UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=1, features=8, num_coils=1
        )
        x, kspace, mask, maps = self._inputs()
        with pytest.raises(ValueError, match="num_coils=1"):
            model(x, kspace_measured=kspace, mask=mask, sensitivity_maps=maps)

    def test_multicoil_dc_without_maps_raises(self) -> None:
        model = UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=1, features=8, num_coils=4
        )
        x, kspace, mask, _ = self._inputs()
        with pytest.raises(ValueError, match="needs sensitivity_maps"):
            model(x, kspace_measured=kspace, mask=mask)

    @pytest.mark.parametrize("missing", ["kspace_measured", "mask"])
    def test_a_half_supplied_dc_pair_raises(self, missing) -> None:
        model = UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=1, features=8, num_coils=4
        )
        x, kspace, mask, maps = self._inputs()
        given = {"kspace_measured": kspace, "mask": mask}
        given.pop(missing)
        with pytest.raises(ValueError, match="needs both kspace_measured and mask"):
            model(x, sensitivity_maps=maps, **given)

    def test_image_only_forward_still_runs(self) -> None:
        model = UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=1, features=8, num_coils=1
        )
        out = model(self._inputs()[0])
        assert out.shape == (2, 2, 16, 16)

    @pytest.mark.parametrize(("name", "expected"), [("tanh", nn.Tanh), ("none", nn.Identity)])
    def test_the_output_activation_is_declared(self, name, expected) -> None:
        model = UnrolledReconstructionGenerator(num_cascades=1, features=8, output_activation=name)
        assert isinstance(model.output_activation, expected)

    def test_the_default_keeps_what_every_existing_arm_ran(self) -> None:
        assert isinstance(UnrolledReconstructionGenerator(num_cascades=1).output_activation, nn.Tanh)

    def test_an_unknown_output_activation_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown output_activation"):
            UnrolledReconstructionGenerator(num_cascades=1, output_activation="softplus")


class TestResidualAndLearnableDC:
    """``residual`` refines instead of replacing; ``learnable_dc`` trains one step per unroll."""

    @staticmethod
    def _model(**kwargs):
        return UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(16, 16), num_cascades=2,
            features=8, num_coils=4, output_activation="none", **kwargs,
        )

    def test_the_defaults_keep_what_every_existing_arm_ran(self) -> None:
        model = self._model()
        assert model.residual is False
        assert not any("lambda_raw" in name for name, _ in model.named_parameters())

    def test_a_residual_cascade_starts_as_plain_dc_iterations(self) -> None:
        import torch

        model = self._model(residual=True).eval()
        x, kspace, mask, maps = TestTheUnrolledModelCanRunDataConsistency._inputs()
        out = model(x, kspace_measured=kspace, mask=mask, sensitivity_maps=maps)
        expected = model.initial_recon(x)
        for dc in model.dc_layers:
            dc.A.set_coil_sensitivities(maps)
            dc.A.set_mask(mask)
            expected = dc(expected, kspace)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_learnable_dc_trains_one_step_per_unroll(self) -> None:
        model = self._model(learnable_dc=True)
        x, kspace, mask, maps = TestTheUnrolledModelCanRunDataConsistency._inputs()
        model(x, kspace_measured=kspace, mask=mask, sensitivity_maps=maps).pow(2).sum().backward()
        steps = [dc.lambda_raw for dc in model.dc_layers]
        assert len(steps) == 2 and all(p.grad is not None for p in steps)

    def test_pipeline_stages_own_the_learned_steps_and_keep_the_residual(self) -> None:
        stages = self._model(residual=True, learnable_dc=True).pipeline_stages(2)
        assert all(stage.residual for stage in stages)
        owned = [name for stage in stages for name, _ in stage.named_parameters()]
        assert sum("lambda_raw" in name for name in owned) == 2


def test_varnet_does_not_turn_a_nan_input_into_zeros() -> None:
    import torch

    from spectramr.models.generators.unrolled_reconstruction_generator import (
        VariationalNetworkGenerator,
    )

    model = VariationalNetworkGenerator(
        in_channels=2, out_channels=2, image_size=(16, 16), num_stages=1, features=8
    ).eval()
    x = torch.randn(1, 2, 16, 16)
    x[0, 0, 0, 0] = float("nan")
    with torch.no_grad():
        out = model(x)
    assert torch.isnan(out).any()


def test_a_solver_layer_replaces_the_dc_steps() -> None:
    """One shared layer runs once per cascade; the options of the steps it replaces are refused."""
    layer = solver_layer("cg_sense", mu=MuSpec(0.05, learnable=True))
    calls: list[int] = []
    layer.register_forward_hook(lambda *_: calls.append(1))
    build = partial(
        UnrolledReconstructionGenerator,
        in_channels=2,
        out_channels=2,
        num_cascades=3,
        features=8,
        num_coils=4,
    )
    model = build(data_consistency=layer)
    added = set(model.state_dict()) - set(build().state_dict())
    assert added == {"data_consistency.log_mu"}
    maps = torch.full((1, 4, 16, 16), 0.5, dtype=torch.complex64)
    mask = torch.ones(1, 1, 16, 16)
    kspace = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
    out = model(
        torch.randn(1, 2, 16, 16), kspace_measured=kspace, mask=mask, sensitivity_maps=maps
    )
    out.square().sum().backward()
    assert len(calls) == 3
    assert layer.log_mu.grad.abs().item() > 0  # ty: ignore[missing-union-attribute]
    with pytest.raises(ValueError, match="replaces the steps"):
        build(data_consistency=layer, learnable_dc=True)
    with pytest.raises(ValueError, match="no stage can own it"):
        model.pipeline_stages(2)
    assert not build().state_dict().keys() ^ (model.state_dict().keys() - added)
