"""Image to graph for ``output_domain: graph``: every slice of a volume as grid or patch nodes with
in-slice edges."""

from __future__ import annotations

import torch

from spectramr.config.schemas.enums import GraphRepresentation

__all__ = ["image_to_graph"]


def _grid_edges(height: int, width: int, *, diagonal: bool) -> torch.Tensor:
    """``(2, E)`` row-major grid edges per node: right, down, then down-right, down-left."""
    offsets = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if diagonal else [])
    row = torch.arange(height).view(-1, 1, 1)
    col = torch.arange(width).view(1, -1, 1)
    d_row = torch.tensor([o[0] for o in offsets]).view(1, 1, -1)
    d_col = torch.tensor([o[1] for o in offsets]).view(1, 1, -1)
    to_row, to_col = row + d_row, col + d_col
    valid = (to_row < height) & (to_col >= 0) & (to_col < width)
    source = (row * width + col).expand_as(valid)
    return torch.stack([source[valid], (to_row * width + to_col)[valid]])


def _slice_to_graph(
    image: torch.Tensor,
    graph_type: GraphRepresentation,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(x, edge_index)`` for a single 2-D ``(C, H, W)`` slice."""
    C, H, W = image.shape

    if graph_type == GraphRepresentation.GRID_8 or graph_type == GraphRepresentation.GRID_4:
        # Each pixel is a node
        x = image.view(C, -1).T  # (H*W, C)

        edge_index = _grid_edges(H, W, diagonal=graph_type == GraphRepresentation.GRID_8)

    elif graph_type == GraphRepresentation.PATCH_GRAPH:
        # Each patch is a supernode
        num_patches_h = H // patch_size
        num_patches_w = W // patch_size
        if num_patches_h == 0 or num_patches_w == 0:
            raise ValueError(
                f"patch_graph: a {H}x{W} slice is smaller than one {patch_size}-pixel patch."
            )

        # Extract patch features (mean pooling)
        patches = []
        for i in range(num_patches_h):
            for j in range(num_patches_w):
                patch = image[
                    :,
                    i * patch_size : (i + 1) * patch_size,
                    j * patch_size : (j + 1) * patch_size,
                ]
                patches.append(patch.mean(dim=(1, 2)))

        x = torch.stack(patches, dim=0)  # (num_nodes, C)

        # 4-connected patch graph
        edges = []
        for i in range(num_patches_h):
            for j in range(num_patches_w):
                node_id = i * num_patches_w + j
                if j < num_patches_w - 1:
                    edges.append([node_id, node_id + 1])
                if i < num_patches_h - 1:
                    edges.append([node_id, node_id + num_patches_w])

        edge_index = (
            torch.tensor(edges, dtype=torch.long).T
            if edges
            else torch.empty((2, 0), dtype=torch.long)
        )

    else:
        raise ValueError(f"Unsupported graph_type: {graph_type}")

    return x, edge_index


def image_to_graph(
    image: torch.Tensor,
    graph_type: GraphRepresentation = GraphRepresentation.GRID_8,
    patch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Convert image to graph representation for GNNs.

    A 3-D ``(C, H, W, D)`` volume contributes EVERY slice: one 2-D grid per
    slice, concatenated into a single graph whose per-slice sub-grids are
    disjoint (node indices offset per slice). This replaces the previous silent
    collapse to the central slice (CLAUDE.md #9), so no depth information is
    dropped on the way into a GNN.

    Args:
        image: Image tensor of shape (C, H, W) or (C, H, W, D)
        graph_type: How to construct the graph
        patch_size: Patch size for patch_graph mode

    Returns:
        Dict with 'x' (node features), 'edge_index' (connectivity),
        'num_nodes', and 'original_shape'.
    """
    if image.ndim == 4:
        depth = image.shape[-1]
        xs: list[torch.Tensor] = []
        edge_blocks: list[torch.Tensor] = []
        offset = 0
        for d in range(depth):
            x_d, edge_d = _slice_to_graph(image[..., d], graph_type, patch_size)
            xs.append(x_d)
            if edge_d.numel() > 0:
                edge_blocks.append(edge_d + offset)
            offset += x_d.shape[0]
        x = torch.cat(xs, dim=0)
        edge_index = (
            torch.cat(edge_blocks, dim=1) if edge_blocks else torch.empty((2, 0), dtype=torch.long)
        )
        return {
            "x": x,
            "edge_index": edge_index,
            "num_nodes": x.shape[0],
            "original_shape": tuple(image.shape),
        }

    x, edge_index = _slice_to_graph(image, graph_type, patch_size)
    return {
        "x": x,
        "edge_index": edge_index,
        "num_nodes": x.shape[0],
        "original_shape": tuple(image.shape),
    }
