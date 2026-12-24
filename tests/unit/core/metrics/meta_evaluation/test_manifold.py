"""kNN graph and diffusion eigen-order select through spectramr_io."""

from __future__ import annotations

import torch

from spectramr.core.metrics.meta_evaluation.manifold import (
    ManifoldConfig,
    build_knn_graph,
    diffusion_eigenstructure,
)
from tests.utils.select_spy import observe_select


def test_knn_graph_selects_through_spectramr_io_and_matches_torch() -> None:
    emb = torch.rand(12, 3, generator=torch.Generator().manual_seed(0))
    cfg = ManifoldConfig(k_neighbors=3)
    with observe_select() as calls:
        weights, sq, eps = build_knn_graph(emb, cfg)
    assert calls == ["select:topk"]
    vals, idx = torch.topk(-sq, k=4, dim=1)
    want = torch.zeros(12, 12, dtype=torch.float64)
    for i in range(12):
        for jpos in range(4):
            j = int(idx[i, jpos])
            if i != j:
                want[i, j] = max(float(want[i, j]), float(torch.exp(vals[i, jpos] / eps)))
    torch.testing.assert_close(weights, torch.maximum(want, want.t()))


def test_eigen_order_is_spectramr_io_argsort_descending() -> None:
    w = torch.ones(4, 4, dtype=torch.float64) - torch.eye(4, dtype=torch.float64)
    with observe_select() as calls:
        vals, _ = diffusion_eigenstructure(w, 4)
    assert calls == ["select:argsort"]
    want = torch.sort(torch.linalg.eigvalsh(w / 3.0), descending=True).values  # D^-1/2 W D^-1/2
    torch.testing.assert_close(vals, want)
