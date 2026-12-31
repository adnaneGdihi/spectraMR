"""GraphKAN: the batched neighbour read and the single graph build."""

import torch

from spectramr.models.topological import graph_kan
from spectramr.models.topological.graph_kan import GraphKAN, GraphKANLayer, knn_graph


def test_batched_neighbour_read_matches_a_per_sample_gather() -> None:
    torch.manual_seed(0)
    layer = GraphKANLayer(4, 4, k=3)
    h, pos = torch.randn(3, 12, 4), torch.randn(3, 12, 3)
    edge_index = knn_graph(pos, k=3)
    h_j = torch.stack([h[b][edge_index[b]] for b in range(3)])
    msg = torch.cat([h.unsqueeze(2).expand(-1, -1, 3, -1), h_j], dim=-1).reshape(-1, 8)
    aggr = layer.kan_msg(torch.tanh(msg)).view(3, 12, 3, 4).sum(dim=2)
    expected = layer.kan_update(torch.tanh(torch.cat([h, aggr], dim=-1).reshape(-1, 8))).view(3, 12, 4) + h
    torch.testing.assert_close(layer(h, pos, edge_index), expected)


def test_the_knn_graph_is_built_once_per_forward(monkeypatch) -> None:
    calls = []
    real = graph_kan.knn_graph

    def counting(pos, k=5):
        calls.append(k)
        return real(pos, k=k)

    monkeypatch.setattr(graph_kan, "knn_graph", counting)
    model = GraphKAN(in_features=2, hidden_dim=8, num_layers=3)
    out = model(torch.randn(2, 16, 2), torch.randn(2, 16, 3))
    assert out.shape == (2, 16, 2)
    assert calls == [5]


def test_stacked_layers_do_not_multiply_the_feature_scale() -> None:
    """Unbounded inputs doubled the scale at each layer (0.6 to 21 over five)."""
    torch.manual_seed(0)
    pos = torch.randn(2, 64, 3)
    h = torch.randn(2, 64, 32)
    edge_index = knn_graph(pos, k=5)
    with torch.no_grad():
        for _ in range(5):
            h = GraphKANLayer(32, 32, k=5)(h, pos, edge_index)
    assert float(h.std()) < 5.0
