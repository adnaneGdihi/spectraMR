"""``image_to_graph`` and its grid edges: every slice of a volume becomes nodes, in loop order."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.enums import GraphRepresentation
from spectramr.data.preprocessed_graph import _grid_edges, image_to_graph


def test_image_to_graph_2d_grid_node_count() -> None:
    g = image_to_graph(torch.zeros(1, 4, 4), graph_type=GraphRepresentation.GRID_4)
    assert g["num_nodes"] == 16
    assert g["x"].shape[0] == 16


def test_image_to_graph_volume_covers_all_slices() -> None:
    c, h, w, d = 1, 4, 4, 3
    vol = torch.arange(c * h * w * d, dtype=torch.float32).reshape(c, h, w, d)
    g = image_to_graph(vol, graph_type=GraphRepresentation.GRID_4)
    assert g["num_nodes"] == d * h * w
    assert g["x"].shape[0] == d * h * w


def test_image_to_graph_volume_edges_stay_within_each_slice() -> None:
    h, w, d = 4, 4, 3
    g = image_to_graph(torch.zeros(1, h, w, d), graph_type=GraphRepresentation.GRID_4)
    per_slice = h * w
    assert torch.equal(g["edge_index"][0] // per_slice, g["edge_index"][1] // per_slice)


def _loop_grid_edges(height: int, width: int, diagonal: bool) -> torch.Tensor:
    edges = []
    for i in range(height):
        for j in range(width):
            node = i * width + j
            if j < width - 1:
                edges.append([node, node + 1])
            if i < height - 1:
                edges.append([node, node + width])
            if diagonal:
                if i < height - 1 and j < width - 1:
                    edges.append([node, node + width + 1])
                if i < height - 1 and j > 0:
                    edges.append([node, node + width - 1])
    return torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (2, 3), (7, 4)])
@pytest.mark.parametrize("diagonal", [False, True])
def test_grid_edges_equal_the_loop_in_order(shape: tuple[int, int], diagonal: bool) -> None:
    edges = _grid_edges(*shape, diagonal=diagonal)
    assert edges.dtype == torch.long
    assert torch.equal(edges, _loop_grid_edges(*shape, diagonal))
