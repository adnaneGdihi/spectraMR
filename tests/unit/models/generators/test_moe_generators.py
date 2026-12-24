"""Sparse MoE routing runs each selected expert once over the samples routed to it."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.generators.moe_generators import MoESparseRoutingGenerator  # noqa: E402


def test_sparse_routing_groups_samples_per_expert():
    torch.manual_seed(0)
    model = MoESparseRoutingGenerator(base_features=4, num_experts=3, top_k=2).eval()
    x = torch.randn(6, 2, 16, 16)
    calls = []
    for expert in model.experts:
        expert.register_forward_hook(lambda _m, inp, _out: calls.append(inp[0].shape[0]))
    with torch.no_grad():
        batched = model(x)
        # Six samples x two slots over three experts: at most three forwards, not twelve.
        assert len(calls) <= 3 and sum(calls) == 12
        single = torch.cat([model(x[b : b + 1]) for b in range(6)])
    assert torch.allclose(batched, single, atol=1e-5)
