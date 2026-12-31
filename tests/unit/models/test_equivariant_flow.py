"""Unit tests for the C_n-equivariant normalizing flow.

Covers the group blocks (GroupConv2d, GroupActNorm2d, GroupCoupling) and
the :class:`spectramr.models.generative.equivariant_flow.EquivariantFlow`
model: registry resolution, default constructibility, channel-divisibility
guards, forward shape, log-prob finiteness, and the load-bearing
equivariance probe ``f(rho_g x) ~= rho_g f(x)``.

``rho_g`` for the cyclic group C_n acting on the regular representation is
a cyclic shift of the group axis combined with the corresponding spatial
rotation; the probes use the 90-degree elements, which are exact on a pixel grid.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.blocks.equivariant.group_actnorm import GroupActNorm2d
from spectramr.models.blocks.equivariant.group_conv import GroupConv2d, ring_rotation_index
from spectramr.models.blocks.equivariant.group_coupling import GroupCoupling
from spectramr.models.generative.equivariant_flow import EquivariantFlow
from spectramr.models.registry import MODEL_REGISTRY, get_model_class
from tests.unit.models._flow_base import assert_log_prob_finite


def _rotate_field(x: torch.Tensor, group_order: int, quarter_turns: int) -> torch.Tensor:
    """The group action: rotate every map by 90-degree steps and shift the group axis to match."""
    x = torch.rot90(x, quarter_turns, dims=(-2, -1))
    shift = quarter_turns * group_order // 4
    b, c, h, w = x.shape
    base = c // group_order
    xr = x.view(b, base, group_order, h, w)
    xr = torch.roll(xr, shifts=shift, dims=2)
    return xr.reshape(b, c, h, w)


class TestGroupConv2d:
    def test_channel_divisibility_raises(self):
        with pytest.raises(ValueError):
            GroupConv2d(7, 8, group_order=8)

    def test_forward_shape(self):
        conv = GroupConv2d(8, 16, kernel_size=3, group_order=8)
        x = torch.randn(2, 8, 6, 6)
        out = conv(x)
        assert out.shape == (2, 16, 6, 6)

    @pytest.mark.parametrize("order", [4, 8])
    @pytest.mark.parametrize("kernel_size", [3, 5])
    def test_kernel_rotation_is_a_group_action(self, order, kernel_size):
        index = ring_rotation_index(kernel_size, order)
        w = torch.randn(kernel_size, kernel_size)
        for r in range(order):
            assert torch.equal(index[r][index[1]], index[(r + 1) % order])
        for s in range(4):
            rotated = w.flatten()[index[s * order // 4]].view_as(w)
            assert torch.equal(rotated, torch.rot90(w, s))

    def test_order_without_a_kernel_action_is_refused(self):
        with pytest.raises(ValueError, match="C_16"):
            GroupConv2d(16, 16, group_order=16)

    @pytest.mark.parametrize("n", [4, 8])
    def test_equivariance(self, n):
        # Rotating the input field must rotate the output field (the
        # defining property of a C_n group convolution).
        conv = GroupConv2d(2 * n, 3 * n, kernel_size=3, group_order=n)
        x = torch.randn(1, 2 * n, 8, 8)
        for s in range(4):
            lhs = conv(_rotate_field(x, n, s))
            rhs = _rotate_field(conv(x), n, s)
            assert torch.allclose(lhs, rhs, atol=1e-4)


class TestGroupActNorm2d:
    def test_roundtrip(self):
        act = GroupActNorm2d(16, group_order=8)
        x = torch.randn(2, 16, 8, 8)
        z, ld = act(x, reverse=False)
        x_rec, ld_inv = act(z, reverse=True)
        assert torch.allclose(x, x_rec, atol=1e-5)
        assert torch.allclose(ld, -ld_inv, atol=1e-5)


class TestGroupCoupling:
    def test_roundtrip(self):
        cp = GroupCoupling(16, group_order=8, hidden_base=4)
        x = torch.randn(2, 16, 8, 8)
        z, ld = cp(x, reverse=False)
        x_rec, ld_inv = cp(z, reverse=True)
        assert torch.allclose(x, x_rec, atol=1e-4)
        assert torch.allclose(ld, -ld_inv, atol=1e-4)


class TestEquivariantFlow:
    def test_registered_name(self):
        assert "equivariant_flow" in MODEL_REGISTRY
        assert get_model_class("equivariant_flow") is EquivariantFlow
        assert MODEL_REGISTRY["equivariant_flow"]["mode"] == "generative"

    def test_constructible_with_no_args(self):
        assert isinstance(EquivariantFlow(), EquivariantFlow)

    def test_unsupported_group_raises(self):
        with pytest.raises(ValueError):
            EquivariantFlow(group_order=7)

    def test_channel_mismatch_raises(self):
        with pytest.raises(ValueError):
            EquivariantFlow(in_channels=1, out_channels=2)

    def test_forward_shape(self):
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        x = torch.randn(2, 1, 8, 8)
        z, log_det = model(x)
        assert z.shape[0] == 2
        assert log_det.shape == (2,)

    def test_log_prob_finite(self):
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        x = torch.randn(2, 1, 8, 8)
        assert_log_prob_finite(model, x)

    @pytest.mark.parametrize("n", [4, 8])
    def test_density_is_invariant_to_image_rotation(self, n):
        # log_det and |z| carry the density; the weights are perturbed because the
        # zero-initialised couplings make any flow invariant at construction.
        model = EquivariantFlow(group_order=n, num_steps=2, base_channels=4)
        x = torch.randn(1, 1, 8, 8)
        model.log_prob(x)  # data-dependent actnorm init, on a noise-filled lift
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        feat, log_det = model.forward_features(x)
        for s in range(1, 4):
            rotated, log_det_rot = model.forward_features(torch.rot90(x, s, dims=(-2, -1)))
            assert torch.allclose(rotated, _rotate_field(feat, n, s), atol=1e-4)
            assert torch.allclose(log_det_rot, log_det, atol=1e-2)

    def test_every_step_maps_onto_its_inverse(self):
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        h = torch.randn(2, 16, 8, 8)
        for step in model.steps:
            z, ld = step(h)
            back, ld_inv = step(z, reverse=True)
            assert torch.allclose(back, h, atol=1e-4)
            assert torch.allclose(ld, -ld_inv, atol=1e-3)

    def test_log_prob_is_the_gaussian_density_for_an_identity_flow(self):
        """With no transform the bound is tight: log_prob is log N(x), not a rescalable score."""
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        for step in model.steps:
            step.actnorm.initialized.fill_(True)  # ty: ignore[missing-union-attribute, not-callable]
        x = torch.randn(3, 1, 8, 8)
        expected = torch.distributions.Normal(0.0, 1.0).log_prob(x).flatten(1).sum(dim=1)
        assert torch.allclose(model.log_prob(x), expected, atol=1e-2)

    def test_no_parameter_lies_outside_the_counted_volume_change(self):
        """A trainable map before the first step would scale the likelihood for free."""
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        assert all(name.startswith("steps.") for name, _ in model.named_parameters())
        x = torch.randn(2, 1, 8, 8)
        assert torch.allclose(model._lift(x).square().sum(), x.square().sum())

    def test_both_orbit_halves_are_transformed(self):
        model = EquivariantFlow(group_order=4, num_steps=2, base_channels=4)
        conditioned = [step.coupling.net[-1].weight for step in model.steps]  # ty: ignore[missing-union-attribute, not-subscriptable]
        with torch.no_grad():
            for w in conditioned:
                w.normal_(std=0.1)
        h = torch.randn(1, 16, 8, 8, requires_grad=True)
        z, _ = model._flow(h)
        for half in z.chunk(2, dim=1):
            grad = torch.autograd.grad(half.sum(), h, retain_graph=True)[0]
            assert all(g.abs().sum() > 0 for g in grad.chunk(2, dim=1))
