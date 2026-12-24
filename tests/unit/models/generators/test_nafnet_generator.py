"""NAFNetGenerator's conditioning contract; the embedding pathway itself is in test_backbone_conditioning."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.nafnet_generator import NAFNetGenerator


def _net() -> NAFNetGenerator:
    torch.manual_seed(0)
    return NAFNetGenerator(in_channels=8, out_channels=8, width=64, use_complex_conv=True).eval()


class TestContrastEmbeddingBatch:
    """Exactly one contrast row per sample; a truncated batch or a broadcast row raises."""

    def test_contrast_batch_larger_than_the_timestep_batch_raises(self) -> None:
        net = _net()
        with pytest.raises(ValueError, match="contrast_emb batch 3"), torch.no_grad():
            net(torch.randn(2, 8, 32, 32), torch.tensor([1, 2]), contrast_emb=torch.randn(3, 256))

    @pytest.mark.parametrize(("rows", "t_rows"), [(1, 2), (2, 3)])
    def test_a_broadcast_row_or_a_larger_timestep_batch_raises(self, rows, t_rows) -> None:
        """A single row used to broadcast onto every sample (#2055)."""
        net = _net()
        x = torch.randn(t_rows, 8, 32, 32)
        with pytest.raises(ValueError, match=f"contrast_emb batch {rows}"), torch.no_grad():
            net(x, torch.arange(1, t_rows + 1), contrast_emb=torch.randn(rows, 256))

    @pytest.mark.parametrize("rows", [2])
    def test_per_sample_rows_pass(self, rows) -> None:
        net = _net()
        x = torch.randn(2, 8, 32, 32)
        with torch.no_grad():
            out = net(x, torch.tensor([1, 2]), contrast_emb=torch.randn(rows, 256))
        assert out.shape == x.shape


def test_global_residual_adds_the_input() -> None:
    torch.manual_seed(0)
    plain = NAFNetGenerator(in_channels=1, out_channels=1, width=8, enc_blk_nums=[1, 1],
                            middle_blk_num=1, dec_blk_nums=[1, 1]).eval()
    skip = NAFNetGenerator(in_channels=1, out_channels=1, width=8, enc_blk_nums=[1, 1],
                           middle_blk_num=1, dec_blk_nums=[1, 1], global_residual=True).eval()
    skip.load_state_dict(plain.state_dict())
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        assert torch.allclose(skip(x), plain(x) + x, atol=1e-6)


def test_global_residual_refuses_channel_mismatch() -> None:
    with pytest.raises(ValueError, match="global_residual"):
        NAFNetGenerator(in_channels=1, out_channels=2, global_residual=True)
