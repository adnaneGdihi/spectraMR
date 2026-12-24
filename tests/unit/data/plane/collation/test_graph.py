"""Parity of the plane graph collate with ``GraphCollateStrategy`` (PyG ``Batch.from_data_list``)."""

from __future__ import annotations

import pytest
import torch

pyg = pytest.importorskip("torch_geometric")
from torch_geometric.data import Data  # noqa: E402

from spectramr.data.collation.strategies import GraphCollateStrategy as Owner  # noqa: E402
from spectramr.data.plane.collation.graph import GraphCollateStrategy  # noqa: E402
from tests.unit.data.plane.collation._same import assert_same  # noqa: E402


def _graph(n, e, seed):
    g = torch.Generator().manual_seed(seed)
    return Data(
        x=torch.randn(n, 3, generator=g),
        edge_index=torch.randint(0, n, (2, e), generator=g),
        edge_attr=torch.randn(e, 2, generator=g),
        y=torch.tensor([float(seed)]),
        label=torch.tensor(seed),
    )


@pytest.mark.parametrize("follow", [None, ["x", "edge_attr"]])
def test_batch_matches_pyg(follow):
    batch = [{"graph": _graph(n, e, k)} for k, (n, e) in enumerate([(4, 5), (1, 0), (6, 9)])]
    got, want = GraphCollateStrategy(follow).collate(batch), Owner(follow).collate(batch)
    assert (got["num_graphs"], got["original_sizes"]) == (
        want["num_graphs"],
        want["original_sizes"],
    )
    g, w = got["graph"], want["graph"]
    assert type(g) is type(w) and list(g.keys()) == list(w.keys())
    for key in w.keys():  # noqa: SIM118 - iterating a PyG Data yields (key, value) pairs
        assert_same(g[key], w[key], key)
    assert_same(g._slice_dict, w._slice_dict, "slice_dict")
    assert_same(g._inc_dict, w._inc_dict, "inc_dict")
    assert g.num_graphs == w.num_graphs
    for a, b in zip(g.to_data_list(), w.to_data_list(), strict=True):
        for key in b.keys():  # noqa: SIM118
            assert_same(a[key], b[key], key)


def test_non_tensor_attributes_are_refused():
    batch = [
        {"graph": Data(x=torch.zeros(2, 1), name="a")},
        {"graph": Data(x=torch.zeros(1, 1), name="b")},
    ]
    with pytest.raises(NotImplementedError, match="'name'"):
        GraphCollateStrategy().collate(batch)
