"""``data/normalization/kspace_log.py``: log compression and its clamped inverse."""

from __future__ import annotations

import torch

from spectramr.data.normalization.kspace_log import (
    DECOMPRESS_MAGNITUDE_CEILING,
    compress_kspace_log,
    compress_magnitude_log,
    decompress_kspace_log,
    decompress_magnitude_log,
)


def test_complex_kspace_round_trips_and_keeps_its_phase():
    g = torch.Generator().manual_seed(1)
    k = torch.complex(torch.randn(2, 8, 8, generator=g), torch.randn(2, 8, 8, generator=g)) * 50
    c = compress_kspace_log(k)
    assert torch.allclose(torch.angle(c), torch.angle(k), atol=1e-5)
    assert torch.allclose(decompress_kspace_log(c), k, rtol=1e-4, atol=1e-3)


def test_the_magnitude_inverse_is_clamped_at_the_ceiling():
    m = torch.tensor([0.0, 1.0, 100.0])
    assert torch.allclose(decompress_magnitude_log(compress_magnitude_log(m)), m, rtol=1e-5)
    huge = torch.tensor([DECOMPRESS_MAGNITUDE_CEILING * 10])
    assert torch.isfinite(decompress_magnitude_log(huge)).all()


def test_a_graph_free_magnitude_runs_the_unary_op_and_a_graph_keeps_torch(monkeypatch) -> None:
    from spectramr.data.normalization import kspace_log as kl

    seen: list[str] = []
    real = kl._dispatch.op
    monkeypatch.setattr(kl._dispatch, "op", lambda n, *t, **kw: seen.append(kw["op"]) or real(n, *t, **kw))
    m = torch.tensor([0.0, 0.5, 29.0, 40.0, float("nan")])
    up = kl.compress_magnitude_log(m)
    down = kl.decompress_magnitude_log(m)
    assert seen == ["log1p", "clamp", "expm1"]
    torch.testing.assert_close(up, torch.log1p(m), rtol=2e-7, atol=0, equal_nan=True)
    torch.testing.assert_close(
        down, torch.expm1(m.clamp(max=30.0)), rtol=2e-7, atol=0, equal_nan=True
    )
    g = m[:3].clone().requires_grad_()
    kl.compress_magnitude_log(g).sum().backward()
    assert seen == ["log1p", "clamp", "expm1"] and g.grad is not None
