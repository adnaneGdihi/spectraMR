import torch

from spectramr.data.collation.strategies import ImageCollateStrategy


class TestFix5DCollation:
    """Regression tests for 5D tensor (singleton depth) collation issues."""

    def test_preserves_true_3d_volumes(self):
        """Test that TRUE 3D volumes (depth > 1) are NOT squeezed."""
        strategy = ImageCollateStrategy()

        # 3D volume patches (C, H, W, D) where D=16
        batch = [
            {"image": torch.randn(1, 64, 64, 16)},
            {"image": torch.randn(1, 64, 64, 16)},
        ]

        result = strategy.collate(batch)
        collated = result["image"]

        assert (
            collated.ndim == 5
        ), "True 3D volumes should remain 5D (Batch, C, H, W, D)"
        assert collated.shape[-1] == 16
