"""``StructureTensorAttention``: the frozen-gamma knob makes gamma=0 an exact ablation.

Paired with ``src/spectramr/models/blocks/structure_tensor_attention.py``.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.blocks.structure_tensor_attention import StructureTensorAttention

_WINDOW = (1, 2, 2)


def _attn(**kw) -> StructureTensorAttention:
    torch.manual_seed(0)
    return StructureTensorAttention(8, window_size=_WINDOW, num_heads=2, **kw)


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    return torch.randn(3, 4, 8), torch.randn(3, 6, 4)


def test_a_trainable_gamma_is_a_parameter() -> None:
    attn = _attn(gamma=1.0)
    assert "gamma_param" in dict(attn.named_parameters())


def test_a_frozen_gamma_is_a_buffer_and_never_moves() -> None:
    attn = _attn(gamma=0.0, gamma_trainable=False)
    assert "gamma_param" not in dict(attn.named_parameters())
    assert "gamma_param" in dict(attn.named_buffers())
    x, s = _inputs()
    attn(x, s).sum().backward()
    assert float(attn.gamma_param) == 0.0


def test_frozen_zero_ignores_the_structure_tensor() -> None:
    """At gamma=0 frozen the block is plain window attention: S cannot change it."""
    attn = _attn(gamma=0.0, gamma_trainable=False)
    x, s = _inputs()
    with torch.no_grad():
        torch.testing.assert_close(attn(x, s), attn(x, s * 5.0 + 1.0))


def test_a_nonzero_gamma_reads_the_structure_tensor() -> None:
    attn = _attn(gamma=1.0, gamma_trainable=False)
    x, s = _inputs()
    with torch.no_grad():
        assert not torch.allclose(attn(x, s), attn(x, s * 5.0 + 1.0))


def test_a_non_bool_flag_raises() -> None:
    with pytest.raises(TypeError, match="gamma_trainable must be a bool"):
        _attn(gamma_trainable="false")


def test_fused_attention_matches_explicit_softmax():
    """SDPA with the structure-tensor mask equals the explicit softmax, values and gamma grads."""
    torch.manual_seed(0)
    block = StructureTensorAttention(dim=16, window_size=(2, 4, 4), num_heads=4)
    with torch.no_grad():
        block.gamma_param.fill_(0.7)
    n = 2 * 4 * 4
    x = torch.randn(3, n, 16)
    s = torch.randn(3, 6, n) * 0.1
    qkv = block.qkv(x).reshape(3, n, 3, 4, 4).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    dx, dy, dz = block.relative_coords[2], block.relative_coords[1], block.relative_coords[0]
    c = [s[:, i, :].unsqueeze(2) for i in range(6)]
    dist = c[0] * dx**2 + c[1] * dy**2 + c[2] * dz**2 + 2 * c[3] * dx * dy + 2 * c[4] * dx * dz
    dist = dist + 2 * c[5] * dy * dz
    mask = (-block.gamma_param.abs() * dist.unsqueeze(1))
    attn = ((q @ k.transpose(-2, -1)) * block.scale + mask).softmax(dim=-1)
    explicit = block.proj((attn @ v).transpose(1, 2).reshape(3, n, 16))
    assert torch.allclose(block(x, s), explicit, atol=1e-5, rtol=1e-4)
