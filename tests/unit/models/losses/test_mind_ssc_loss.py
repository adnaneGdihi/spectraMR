"""Unit tests for MIND-SSC Loss."""

import pytest
import torch

from spectramr.models.losses.mind_ssc_loss import MINDSSCLoss


class TestMINDSSCLoss:
    """Test MINDSSCLoss functionality."""

    def test_initialization(self):
        """Test initialization with default parameters."""
        loss_fn = MINDSSCLoss()
        assert loss_fn.patch_size == 7
        assert loss_fn.search_radius == 3
        assert loss_fn.gaussian_sigma == 1.0
        assert loss_fn.use_self_similarity is True

    def test_forward_pass_shapes(self):
        """Test forward pass output shape/type."""
        loss_fn = MINDSSCLoss()
        pred = torch.randn(2, 1, 64, 64)
        target = torch.randn(2, 1, 64, 64)
        loss = loss_fn(pred, target)
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0  # Scalar

    def test_gradient_stability_constant_input(self):
        """Test gradient stability with constant input (variance=0).

        This tests the fix for SqrtBackward0 NaN error when local variance is 0.
        """
        loss_fn = MINDSSCLoss()
        # Constant image -> local variance is 0
        pred = torch.ones(1, 1, 32, 32, requires_grad=True)
        target = torch.ones(1, 1, 32, 32)

        loss = loss_fn(pred, target)
        loss.backward()

        # Check for NaNs in gradient
        assert not torch.isnan(pred.grad).any(), "Gradient contains NaNs!"
        assert not torch.isinf(pred.grad).any(), "Gradient contains Infs!"

    def test_gradient_stability_random_input(self):
        """Test gradient stability with random input."""
        loss_fn = MINDSSCLoss()
        pred = torch.randn(1, 1, 32, 32, requires_grad=True)
        target = torch.randn(1, 1, 32, 32)

        loss = loss_fn(pred, target)
        loss.backward()

        assert not torch.isnan(pred.grad).any()

    def test_ssc_compares_the_four_neighbours_pairwise(self):
        """MIND-SSC: 4 neighbour pairs, each at distance sqrt(2) times the radius."""
        loss_fn = MINDSSCLoss()
        assert len(loss_fn.pairs) == 4
        for (ay, ax), (by, bx) in loss_fn.pairs:
            assert (ay - by) ** 2 + (ax - bx) ** 2 == 2
        assert loss_fn._compute_mind_descriptor(torch.rand(1, 3, 16, 16)).shape == (1, 12, 16, 16)

    def test_original_mind_compares_the_centre_with_a_symmetric_neighbourhood(self):
        loss_fn = MINDSSCLoss(use_self_similarity=False)
        offsets = {q for _, q in loss_fn.pairs}
        assert len(offsets) == 8
        assert all(p == (0, 0) for p, _ in loss_fn.pairs)
        for dy, dx in offsets:
            assert (-dy, -dx) in offsets
        assert loss_fn._compute_mind_descriptor(torch.rand(1, 1, 16, 16)).shape[1] == 8

    @pytest.mark.parametrize("bad", [{"patch_size": 4}, {"patch_size": 0}, {"search_radius": 0}])
    def test_an_unusable_geometry_raises(self, bad):
        with pytest.raises(ValueError, match="MINDSSCLoss"):
            MINDSSCLoss(**bad)


@pytest.mark.parametrize("ssc", [True, False])
def test_descriptor_is_invariant_to_an_affine_intensity_change(ssc: bool) -> None:
    """The property MIND is defined by: exp(-D/V) cancels a gain and ignores an offset."""
    loss_fn = MINDSSCLoss(use_self_similarity=ssc).double()
    img = torch.rand(2, 1, 24, 24, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(
        loss_fn._compute_mind_descriptor(3.5 * img + 0.7),
        loss_fn._compute_mind_descriptor(img),
        rtol=1e-6,
        atol=1e-8,
    )
    assert float(loss_fn(3.5 * img + 0.7, img)) < 1e-12


def test_descriptor_follows_the_published_definition() -> None:
    """exp(-(D - min D) / V) with V the mean patch distance, checked on one interior pixel."""
    loss_fn = MINDSSCLoss(patch_size=3, search_radius=2, use_self_similarity=False).double()
    img = torch.rand(1, 1, 21, 21, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    y = x = 10
    kernel = loss_fn.gaussian_kernel[0, 0]
    patch = lambda cy, cx: img[0, 0, cy - 1 : cy + 2, cx - 1 : cx + 2]  # noqa: E731
    dist = torch.stack(
        [(kernel * (patch(y, x) - patch(y + 2 * dy, x + 2 * dx)) ** 2).sum() for _, (dy, dx) in loss_fn.pairs]
    )
    dist = dist - dist.min()
    expected = torch.exp(-dist / dist.mean())
    got = loss_fn._compute_mind_descriptor(img)[0, :, y, x]
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-12)


def test_search_radius_is_read() -> None:
    img = torch.rand(1, 1, 24, 24, generator=torch.Generator().manual_seed(2))
    near = MINDSSCLoss(search_radius=1)._compute_mind_descriptor(img)
    far = MINDSSCLoss(search_radius=3)._compute_mind_descriptor(img)
    assert not torch.allclose(near, far)


def test_mind_kernels_are_buffers_that_follow_the_module() -> None:
    """The kernels are built once and move with ``.to()`` instead of per forward."""
    loss_fn = MINDSSCLoss(patch_size=5).double()
    assert loss_fn.gaussian_kernel.shape == (1, 1, 5, 5)
    assert loss_fn.gaussian_kernel.dtype == torch.float64
    assert "gaussian_kernel" not in loss_fn.state_dict()


def test_mind_module_left_on_cpu_still_scores_a_cuda_batch() -> None:
    """Callers such as the nr_cross metric never move the module; the kernels follow the input."""
    if not torch.cuda.is_available():
        pytest.skip("needs a second device")
    img = torch.rand(1, 1, 16, 16, device="cuda")
    assert torch.isfinite(MINDSSCLoss()(img, img.flip(-1)))


def test_descriptor_does_not_depend_on_the_intensity_scale_or_half_precision() -> None:
    img = torch.rand(1, 1, 24, 24, generator=torch.Generator().manual_seed(3))
    loss_fn = MINDSSCLoss()
    reference = loss_fn._compute_mind_descriptor(img)
    torch.testing.assert_close(loss_fn._compute_mind_descriptor(img * 1e-5), reference, rtol=1e-3, atol=1e-4)
    half = loss_fn._compute_mind_descriptor(img.half())
    assert half.dtype == torch.float32
    torch.testing.assert_close(half, reference, rtol=0.0, atol=2e-2)
