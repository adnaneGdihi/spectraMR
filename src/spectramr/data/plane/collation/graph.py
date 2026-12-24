"""``GraphCollateStrategy``: PyTorch Geometric's ``Batch.from_data_list`` with the flat arrays
from Rust (owner ruling): each tensor attribute concatenated along PyG's ``__cat_dim__`` with
its cumulated ``__inc__`` added (``native.graph_cat``) and the ``batch`` vectors
(``native.graph_batch_vector``). The ``Batch`` object, its slice and increment records are
built here as ``torch_geometric.data.collate`` builds them. Homogeneous ``Data`` with tensor
attributes only; anything else raises ``NotImplementedError``.
Equivalence: bitwise with PyG. Peak memory: the batch.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane._native import native


def _cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(x.numel() + 1, dtype=x.dtype)
    torch.cumsum(x, 0, out=out[1:])
    return out


def _attribute(data_list, stores, attr: str):
    values = [s[attr] for s in stores]
    elem = values[0]
    if not isinstance(elem, torch.Tensor) or elem.is_sparse:
        raise NotImplementedError(
            f"graph attribute {attr!r} ({type(elem).__name__}) is not collated natively"
        )
    cat_dim = data_list[0].__cat_dim__(attr, elem, stores[0])
    stacked = cat_dim is None or elem.dim() == 0
    dim = None if stacked else cat_dim % elem.dim()
    sizes = torch.tensor([1 if stacked else v.size(dim) for v in values])
    repeats = [d.__inc__(attr, v, s) for v, d, s in zip(values, data_list, stores, strict=True)]
    if isinstance(repeats[0], torch.Tensor):
        raise NotImplementedError(f"graph attribute {attr!r} has tensor increments")
    incs = _cumsum(torch.tensor(repeats)[:-1])
    return native.graph_cat(values, dim, incs.tolist()), _cumsum(sizes), incs


def batch_graphs(data_list: list[Any], follow_batch: list[str]) -> Any:
    from torch_geometric.data import Batch, Data
    from torch_geometric.data.storage import NodeStorage

    elem = data_list[0]
    if not isinstance(elem, Data) or isinstance(elem, Batch):
        raise NotImplementedError(f"{type(elem).__name__} graphs are not collated natively")
    out = Batch(_base_cls=elem.__class__)
    out.stores_as(elem)
    stores = [d._store for d in data_list]
    store, slice_dict, inc_dict = out._store, {}, {}
    for attr in stores[0]:
        if attr == "num_nodes":
            store._num_nodes = [s["num_nodes"] for s in stores]
            store.num_nodes = sum(store._num_nodes)
            continue
        if attr == "ptr":
            continue
        store[attr], slice_dict[attr], inc_dict[attr] = _attribute(data_list, stores, attr)
        if attr in follow_batch:
            repeats = slice_dict[attr][1:] - slice_dict[attr][:-1]
            store[f"{attr}_batch"] = native.graph_batch_vector(repeats.tolist())
            store[f"{attr}_ptr"] = _cumsum(repeats)
    if isinstance(stores[0], NodeStorage) and stores[0].can_infer_num_nodes:
        repeats = [s.num_nodes or 0 for s in stores]
        store.batch = native.graph_batch_vector(repeats)
        store.ptr = _cumsum(torch.tensor(repeats))
    out._num_graphs = len(data_list)
    out._slice_dict = slice_dict
    out._inc_dict = inc_dict
    return out


class GraphCollateStrategy:
    """``data/collation/strategies.py::GraphCollateStrategy``."""

    def __init__(self, follow_batch: list[str] | None = None) -> None:
        self.follow_batch = follow_batch or []
        try:
            import torch_geometric  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "PyTorch Geometric required for graph collation. "
                "Install with: pip install torch-geometric"
            ) from e

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Empty batch")
        graphs = [item["graph"] for item in batch]
        return {
            "graph": batch_graphs(graphs, self.follow_batch),
            "num_graphs": len(graphs),
            "original_sizes": [g.num_nodes for g in graphs],
        }


__all__ = ["GraphCollateStrategy", "batch_graphs"]
