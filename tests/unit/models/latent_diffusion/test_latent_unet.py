"""Shape-robustness guard for LatentUNet skip-connection alignment (2026-07).

The decoder floors odd sizes on downsample but Upsample doubles exactly, so a
latent whose in-plane size is not a multiple of 2**(len(channel_mult)-1) used to
crash at ``torch.cat([h, skip])`` ("Expected size 10 but got size 9"). The fix
interpolates ``h`` to the skip's spatial size before concatenation, so ANY input
size is accepted and the output keeps the input geometry.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.latent_diffusion.latent_unet import LatentUNet


def _net():
    # channel_mult=(1,2,4) → 2 downsamples, the config the LDM actually builds.
    return LatentUNet(
        in_channels=4,
        out_channels=4,
        time_emb_dim=128,
        cond_channels=0,
        base_channels=16,
        channel_mult=(1, 2, 4),
        num_res_blocks=2,
        attention_levels=(),
        dropout=0.0,
    )


@pytest.mark.parametrize("size", [16, 18, 9, 33])
def test_forward_accepts_non_divisible_latent_sizes(size: int) -> None:
    net = _net().eval()
    x = torch.randn(1, 4, size, size)
    t = torch.randint(0, 5, (1,))
    out = net(x, t)
    # Output must keep the input geometry (the skip-align fix, not a crash).
    assert tuple(out.shape) == (1, 4, size, size)


def test_odd_size_would_have_crashed_without_fix() -> None:
    """18→9→5 (floor) then 5→10 upsample vs skip 9 was the exact 10-vs-9 crash."""
    net = _net().eval()
    out = net(torch.randn(1, 4, 18, 18), torch.randint(0, 5, (1,)))
    assert tuple(out.shape[-2:]) == (18, 18)


def test_cross_attention_matches_the_explicit_softmax_form() -> None:
    """The fused kernel computes softmax(q k^T * scale) v + x, as the explicit form did."""
    from spectramr.models.latent_diffusion.latent_unet import CrossAttention

    torch.manual_seed(0)
    attn = CrossAttention(query_dim=16, context_dim=12, heads=2, dim_head=8)
    x, context = torch.randn(2, 16, 4, 4), torch.randn(2, 5, 12)
    b, c, h, w = x.shape
    q = attn.to_q(x.view(b, c, h * w).permute(0, 2, 1)).view(b, -1, 2, 8).permute(0, 2, 1, 3)
    k = attn.to_k(context).view(b, -1, 2, 8).permute(0, 2, 1, 3)
    v = attn.to_v(context).view(b, -1, 2, 8).permute(0, 2, 1, 3)
    out = (q @ k.transpose(-1, -2) * attn.scale).softmax(dim=-1) @ v
    out = out.permute(0, 2, 1, 3).reshape(b, -1, 16)
    expected = attn.to_out(out).permute(0, 2, 1).reshape(b, c, h, w) + x
    torch.testing.assert_close(attn(x, context), expected, rtol=1e-5, atol=1e-6)


def test_self_attention_does_not_ask_for_attention_weights(monkeypatch) -> None:
    """Asking for weights forces nn.MultiheadAttention off its fused path."""
    from spectramr.models.latent_diffusion.latent_unet import SelfAttention

    attn = SelfAttention(16)
    seen = {}
    real = attn.mha.forward

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(attn.mha, "forward", spy)
    out = attn(torch.randn(1, 16, 4, 4))
    assert out.shape == (1, 16, 4, 4)
    assert seen.get("need_weights") is False


def _attention_grids(levels: tuple[int, ...]) -> dict[str, set[int]]:
    """Spatial sizes the level attention blocks see, per side (meta device, no weights)."""
    seen: dict[str, set[int]] = {"encoder": set(), "decoder": set()}
    with torch.device("meta"):
        net = LatentUNet(
            in_channels=4, out_channels=4, time_emb_dim=16, cond_channels=0, base_channels=8,
            channel_mult=(1, 2, 4, 4), num_res_blocks=1, attention_levels=levels,
        )
    for name, mod in net.named_modules():
        side = name.split(".")[0]
        if name.endswith(".attention") and side in seen:
            mod.register_forward_pre_hook(lambda _m, a, side=side: seen[side].add(a[0].shape[-1]))
    net(torch.empty(1, 4, 32, 32, device="meta"), torch.zeros(1, device="meta"))
    return seen


@pytest.mark.parametrize("levels", [(1,), (1, 2), (0, 3), (2, 3)])
def test_a_level_index_is_the_same_resolution_in_encoder_and_decoder(levels) -> None:
    grids = _attention_grids(levels)
    assert grids["encoder"] == grids["decoder"] == {32 // 2**i for i in levels}
