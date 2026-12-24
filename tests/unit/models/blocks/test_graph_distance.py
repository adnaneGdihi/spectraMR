"""``GraphDistanceCalculator.get_edge_features`` gathers neighbours in one indexed read."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.blocks.graph_distance import GraphDistanceCalculator  # noqa: E402


def test_edge_features_match_per_sample_indexing():
    torch.manual_seed(0)
    b, c, n, k = 3, 5, 11, 4
    x = torch.randn(b, c, n)
    idx = torch.randint(0, n, (b, n, k))
    out = GraphDistanceCalculator.get_edge_features(x, idx)
    assert out.shape == (b, c, n, k)
    for i in range(b):
        assert torch.equal(out[i], x[i][:, idx[i].reshape(-1)].view(c, n, k))
