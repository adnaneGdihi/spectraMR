"""The rotary frequency table is float32 math even when a CPU autocast region is active."""

import torch

from spectramr.models.layers.kan.kan_convs.attention_conv import (
    _compute_mixed_cis_2d,
    _init_2d_freqs_for_mixed_rope,
)


def test_mixed_cis_ignores_an_active_cpu_autocast() -> None:
    freqs = _init_2d_freqs_for_mixed_rope(dim=16, num_heads=2, rotate=False)
    t_x, t_y = torch.arange(6.0), torch.arange(6.0).flip(0)
    reference = _compute_mixed_cis_2d(freqs, t_x, t_y, num_heads=2)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = _compute_mixed_cis_2d(freqs, t_x, t_y, num_heads=2)
    assert under_autocast.dtype == torch.complex64
    assert torch.equal(under_autocast, reference)
