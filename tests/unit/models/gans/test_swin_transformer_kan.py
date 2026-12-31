"""Regression tests for ``spectramr.models.gans.swin_transformer_kan``.

The registered ``swin_kan_transformer`` headline mechanisms are the KAN
feed-forward and the windowed attention. Both constructors used to wrap
the real component in ``try/except Exception`` that silently degraded to
a plain MLP (KAN FFN) or a single ``nn.Linear`` (attention, with no log
at all) — pitfall #9/#16. These tests are the mechanism-fires probe:
construction must succeed AND the real components must be present in the
module tree; any construction error must propagate.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.gans.swin_transformer_kan import (  # noqa: E402
    KANFeedForward,
    KanSwinBlock,
    SimpleWindowAttention,
    SwinKANGAN,
    get_generator,
)
from spectramr.models.layers.kan.kan_convs.kans.kan import KAN  # noqa: E402


class TestKANFeedForwardMechanismFires:
    def test_ffn_head_is_real_kan(self) -> None:
        """First stage of the FFN is the KAN, not a Linear/GELU MLP."""
        ffn = KANFeedForward(dim=16, hidden_dim=32)
        assert isinstance(ffn.net[0], KAN)

    def test_ffn_without_layer_norm_is_real_kan(self) -> None:
        ffn = KANFeedForward(dim=16, hidden_dim=32, use_layer_norm=False)
        assert isinstance(ffn.net[0], KAN)

    def test_forward_finite(self) -> None:
        torch.manual_seed(0)
        ffn = KANFeedForward(dim=16, hidden_dim=32)
        out = ffn(torch.randn(2, 8, 16))
        assert out.shape == (2, 8, 16)
        assert torch.isfinite(out).all()

    def test_construction_errors_propagate(self, monkeypatch) -> None:
        """A KAN construction failure must raise, not degrade (pitfall #9)."""

        def _boom(*args, **kwargs):
            raise RuntimeError("KAN construction failed")

        monkeypatch.setattr(
            "spectramr.models.gans.swin_transformer_kan.KAN",
            _boom,
        )
        with pytest.raises(RuntimeError, match="KAN construction failed"):
            KANFeedForward(dim=16, hidden_dim=32)


class TestKanSwinBlockAttentionMechanismFires:
    def test_attention_is_windowed_not_linear(self) -> None:
        """The block's attention is SimpleWindowAttention, never nn.Linear."""
        block = KanSwinBlock(
            dim=16, heads=2, head_dim=8, mlp_dim=32, shifted=False, window_size=4
        )
        assert isinstance(block.attention, SimpleWindowAttention)
        assert not isinstance(block.attention, torch.nn.Linear)
        assert block.use_windowed_attention is True
        assert isinstance(block.ffn.net[0], KAN)

    def test_forward_finite(self) -> None:
        torch.manual_seed(0)
        block = KanSwinBlock(
            dim=16, heads=2, head_dim=8, mlp_dim=32, shifted=False, window_size=4
        )
        out = block(torch.randn(1, 16, 16))
        assert out.shape == (1, 16, 16)
        assert torch.isfinite(out).all()


class TestKanSwinBlockRaisesOnOOM:
    """An OOM in attention or the FFN used to be swallowed and the block returned its
    input, or ran without attention; it must propagate (non-negotiable 3)."""

    @staticmethod
    def _block() -> KanSwinBlock:
        return KanSwinBlock(dim=16, heads=2, head_dim=8, mlp_dim=32, shifted=False, window_size=4)

    @pytest.mark.parametrize("part", ["attention", "ffn"])
    def test_oom_propagates(self, monkeypatch, part: str) -> None:
        block = self._block()

        def _oom(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (planted)")

        monkeypatch.setattr(getattr(block, part), "forward", _oom)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="planted"):
            block(torch.randn(1, 16, 16))

    def test_long_sequences_keep_attention(self) -> None:
        """The CUDA-only skip above 512 tokens is gone: attention runs at any length."""
        block = self._block().eval()
        calls: list[int] = []
        block.attention.register_forward_hook(lambda m, i, o: calls.append(i[0].shape[1]))
        block(torch.randn(1, 600, 16))
        assert calls == [600]


class TestSwinKANGANMechanismFires:
    def test_generator_tree_contains_real_components(self) -> None:
        model = SwinKANGAN(
            latent_dim=8,
            dim=8,
            depths=[1],
            num_heads=[2],
            window_size=2,
            mlp_dim=16,
            final_res=8,
            patch_size=2,
            channels=1,
        )
        attn = [m for m in model.modules() if isinstance(m, SimpleWindowAttention)]
        kans = [m for m in model.modules() if isinstance(m, KAN)]
        assert attn, "no SimpleWindowAttention in the module tree"
        assert kans, "no KAN in the module tree"

    def test_forward_finite(self) -> None:
        torch.manual_seed(0)
        model = SwinKANGAN(
            latent_dim=8,
            dim=8,
            depths=[1],
            num_heads=[2],
            window_size=2,
            mlp_dim=16,
            final_res=8,
            patch_size=2,
            channels=1,
        )
        out = model(torch.randn(1, 8))
        assert out.shape == (1, 1, 8, 8)
        assert torch.isfinite(out).all()

    def test_a_layer_error_propagates(self) -> None:
        """A failed layer used to be skipped, and a failed forward returned zeros."""
        model = get_generator(z_dim=8, dim=16, depths=[1, 1], heads=[2, 2], mlp_dim=16, final_res=32)
        assert model(torch.randn(1, 8)).shape == (1, 1, 32, 32)
        with pytest.raises(RuntimeError):
            model(torch.randn(1, 9))
        model.layers[1] = torch.nn.Conv2d(3, 16, 1)
        with pytest.raises(RuntimeError):
            model(torch.randn(1, 8))

    def test_the_feed_forward_does_not_return_its_input_on_error(self) -> None:
        with pytest.raises(ValueError, match="dimension mismatch"):
            KANFeedForward(dim=16, hidden_dim=32)(torch.randn(2, 8, 15))


@pytest.mark.parametrize("patch_size", [2, 4])
def test_the_swin_kan_generator_builds_its_declared_output_channels(patch_size: int) -> None:
    from spectramr.models.gans.swin_kan_gan import SwinKANGenerator

    model = SwinKANGenerator(
        image_size=32, patch_size=patch_size, num_classes=2, embedding_dim=8,
        depths=[1, 1], num_heads=[2, 2], window_size=4,
    )
    assert model(torch.rand(1, 1, 32, 32)).shape == (1, 2, 32, 32)
