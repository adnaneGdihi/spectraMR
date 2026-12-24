"""``GraphEncodingTransform`` as a Rust stage (``transforms::project::graph_encoding``). The output is flat: ``graph_nodes`` ``(D, N', 5)`` and
three ints, with no PyTorch Geometric object. The owner's node subsample is ``torch.randperm`` on a
torch generator; the native draw is a Philox permutation keyed as the owner's, so it matches in
distribution only. Without a subsample the output is bitwise the owner's."""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform


@register_transform(
    "graph_encoding",
    randomness="per_sample_seeded",
    placement="encode",
    produces=("graph_nodes", "graph_h", "graph_w", "graph_k_neighbors"),
    requires=("kspace",),
)
class GraphEncodingTransform(NativeStage, Transform):
    _plane_stage = "GraphEncodingTransform"

    def __init__(
        self,
        k_neighbors: int = 8,
        max_nodes: int = 4096,
        normalize_coords: bool = True,
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        for name, value in (("k_neighbors", k_neighbors), ("max_nodes", max_nodes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}.")
        self.k_neighbors = int(k_neighbors)
        self.max_nodes = int(max_nodes)
        self.normalize_coords = bool(normalize_coords)
        self.run_seed = run_seed
