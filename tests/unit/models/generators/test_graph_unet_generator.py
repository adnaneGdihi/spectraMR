"""graph_unet: exact kNN across chunks, intensity-preserving input, sparse full-res GAT."""

import pytest
import torch

from spectramr.models.generators.graph_unet_generator import (
    DensityAwareGraphConv,
    GraphAttentionLayer,
    GraphUNetGenerator,
    knn_adjacency,
    symmetric_degree_normalize,
)


def _lattice(h: int, w: int) -> torch.Tensor:
    ky, kx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.stack([kx, ky], dim=-1).reshape(-1, 2).float()


def _edges(adj: torch.Tensor) -> set[tuple[int, int]]:
    r, c = adj.coalesce().indices()
    return set(zip(r.tolist(), c.tolist(), strict=True))


class TestKnnAdjacency:
    def test_chunking_does_not_change_the_graph(self) -> None:
        pts = torch.rand(300, 2)
        assert _edges(knn_adjacency(pts, k=8, chunk_size=7)) == _edges(
            knn_adjacency(pts, k=8, chunk_size=10_000)
        )

    def test_edges_cross_chunk_boundaries(self) -> None:
        # #2389: the old builder kept every edge inside its 1024-node block.
        r, c = knn_adjacency(_lattice(16, 16), k=8, chunk_size=32).indices()
        assert ((r // 32) != (c // 32)).any()

    def test_a_lattice_interior_node_gets_whole_shells(self) -> None:
        adj = knn_adjacency(_lattice(16, 16), k=32, chunk_size=50)
        r, c = adj.indices()
        centre = 8 * 16 + 8
        # k + 1 = 33 falls inside the 8-point shell |z|^2 = 10; ties keep all 37 points.
        assert int((r == centre).sum()) == 37
        neighbours = set(c[r == centre].tolist())
        assert all(centre in set(c[r == n].tolist()) for n in neighbours)

    def test_complex_coordinates_raise(self) -> None:
        with pytest.raises(ValueError, match="real coordinates"):
            knn_adjacency(torch.rand(10, 2, dtype=torch.complex64), k=3)


def _model(**kw) -> GraphUNetGenerator:
    torch.manual_seed(0)
    base = {
        "in_channels": 1,
        "out_channels": 1,
        "hidden_dim": 8,
        "depth": 1,
        "k_neighbors": 8,
        "image_size": (16, 16),
        "time_embedding_dim": 0,
    }
    return GraphUNetGenerator(**{**base, **kw}).eval()


class TestDynamicBackbone:
    def test_contrast_reaches_the_output(self) -> None:
        # #2390: LayerNorm(2) on [a, 0] mapped every pixel above ~0.05 to one feature.
        m = _model()
        x = torch.full((1, 1, 16, 16), 0.5)
        y = x.clone()
        y[..., :, 8:] = 1.0
        with torch.no_grad():
            a, b = m(x), m(y)
        # The collapse made the two outputs equal; the degree-normalised sum sits near 1e-2.
        assert ((a - b).norm() / a.norm()) > 1e-3

    def test_receptive_field_crosses_a_chunk_boundary(self) -> None:
        m = _model(depth=2)
        x = torch.rand(1, 1, 48, 48, requires_grad=True)
        (g,) = torch.autograd.grad(m(x)[0, 0, 21, 24], x)
        rows = (g[0, 0].abs().sum(dim=1) > 0).nonzero().flatten()
        assert rows.min() < 21 < rows.max()

    def test_adjacency_is_cached_per_grid(self) -> None:
        m = _model()
        with torch.no_grad():
            m(torch.rand(1, 1, 16, 16))
            first = next(iter(m._grid_adjacency.values()))[0]
            m(torch.rand(1, 1, 16, 16))
        assert next(iter(m._grid_adjacency.values()))[0] is first

    def test_complex_graph_nodes_raise(self) -> None:
        with pytest.raises(ValueError, match="drop the phase"):
            _model()(torch.rand(1, 10, 5, dtype=torch.complex64))

    def test_more_than_two_grid_channels_raise(self) -> None:
        with pytest.raises(ValueError, match="Combine coils"):
            _model(in_channels=3)(torch.rand(1, 3, 8, 8))


class TestGraphAttention:
    def test_sparse_attention_matches_the_dense_mask(self) -> None:
        torch.manual_seed(0)
        layer = GraphAttentionLayer(6, 4, heads=2)
        x = torch.randn(2, 64, 6)
        adj = knn_adjacency(_lattice(8, 8), k=4)
        sparse = layer(x, adj)
        dense = layer(x, adj.to_dense())
        torch.testing.assert_close(sparse, dense, rtol=1e-5, atol=1e-5)

    def test_full_resolution_by_default(self) -> None:
        # #2391: no silent 64x64 pooling; every output pixel is computed at full res.
        m = _model(backbone_type="gat_unet", num_heads=2, image_size=(16, 16))
        assert m.gat_max_nodes is None
        x = torch.rand(1, 1, 16, 16, requires_grad=True)
        out = m(x)
        assert out.shape == (1, 1, 16, 16)
        out.sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

    @pytest.mark.parametrize("bad", [0, -4, 64.0, "4096", True])
    def test_an_invalid_cap_raises(self, bad) -> None:
        with pytest.raises(ValueError, match="gat_max_nodes"):
            _model(backbone_type="gat_unet", num_heads=2, gat_max_nodes=bad)

    def test_a_declared_cap_pools_and_restores_the_shape(self) -> None:
        m = _model(backbone_type="gat_unet", num_heads=2, gat_max_nodes=64)
        with torch.no_grad():
            assert m(torch.rand(1, 1, 16, 16)).shape == (1, 1, 16, 16)


class TestTrajectoryNodes:
    """node_source='trajectory': off-grid sample nodes in, one complex sample per node out."""

    def test_an_unknown_node_source_raises(self) -> None:
        with pytest.raises(ValueError, match="node_source"):
            _model(node_source="spiral")

    def test_image_channels_other_than_one_raise(self) -> None:
        with pytest.raises(ValueError, match="out_channels"):
            _model(node_source="trajectory", out_channels=2)

    def test_grid_input_raises(self) -> None:
        m = _model(node_source="trajectory")
        with pytest.raises(ValueError, match=r"\[B, N, 5\]"):
            m(torch.rand(1, 1, 8, 8))

    def test_nodes_return_complex_samples_on_a_cached_knn(self) -> None:
        m = _model(node_source="trajectory")
        nodes = torch.rand(2, 50, 5)
        assert m(nodes).shape == (2, 50, 2)
        first = m._node_adjacency[(50, nodes.device)]
        m(nodes)
        assert m._node_adjacency[(50, nodes.device)] is first

    def test_the_image_probe_and_predict_image_do_not_apply(self) -> None:
        m = _model(node_source="trajectory")
        assert m.synthetic_forward_probe_skip == {"forward"}
        with pytest.raises(NotImplementedError, match="OffGridGraphPath"):
            m.predict_image(torch.rand(1, 10, 2))


def test_batched_sparse_adjacency_above_four_matches_per_sample() -> None:
    # The block-diagonal branch runs only for B > 4; it must agree with the B=1 sparse path.
    torch.manual_seed(0)
    layer = DensityAwareGraphConv(6, 4)
    x = torch.randn(6, 16, 6)
    dense = torch.zeros(6, 16, 16)
    for i in range(6):
        for n in range(16):
            dense[i, n, torch.randperm(16)[:4]] = torch.rand(4)
    nz = dense.nonzero(as_tuple=False).t()
    adj_sparse = torch.sparse_coo_tensor(nz, dense[tuple(nz)], (6, 16, 16)).coalesce()
    batched = layer(x, adj_sparse)
    per_sample = torch.cat(
        [layer(x[i : i + 1], adj_sparse.index_select(0, torch.tensor([i]))) for i in range(6)]
    )
    torch.testing.assert_close(batched, per_sample, rtol=1e-5, atol=1e-5)


class TestPredictImageIsLoud:
    def test_a_grid_returns_its_magnitude_without_a_trajectory(self) -> None:
        m = _model()
        grid = torch.randn(1, 2, 8, 8)
        expected = torch.complex(grid[:, 0:1], grid[:, 1:2]).abs()
        torch.testing.assert_close(m.predict_image(grid), expected)

    def test_nodes_without_a_previous_forward_raise(self) -> None:
        m = _model()
        with pytest.raises(RuntimeError, match=r"last forward"):
            m.predict_image(torch.rand(1, 64, 2))

    def test_an_unsupported_shape_raises_instead_of_a_zero_image(self) -> None:
        with pytest.raises(ValueError, match="predict_image takes"):
            _model().predict_image(torch.rand(1, 64, 3))


def test_shared_sparse_adjacency_aggregates_the_batch_in_one_product() -> None:
    from spectramr.models.generators.graph_unet_generator import DensityAwareGraphConv

    torch.manual_seed(0)
    adj = knn_adjacency(_lattice(6, 6), k=4)
    x = torch.randn(3, 36, 5)
    expected = torch.stack([torch.sparse.mm(adj, x[i]) for i in range(3)])
    got = DensityAwareGraphConv(5, 5)._fast_sparse_aggregate(x, adj)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


class TestOutputLayerIsLinear:
    def test_the_correction_takes_both_signs(self) -> None:
        # A rectified output layer gave out - in >= 0 everywhere: the net could not remove signal.
        m = _model(in_channels=2, out_channels=2)
        x = torch.randn(2, 2, 16, 16)
        with torch.no_grad():
            correction = m(x) - x
            for p in m.backbone.final_layer.linear.parameters():
                p.neg_()
            flipped = m(x) - x
        assert correction.abs().max() > 0
        torch.testing.assert_close(flipped, -correction, rtol=1e-5, atol=1e-6)

    def test_hidden_layers_stay_rectified_and_parameters_are_unchanged(self) -> None:
        backbone = _model(in_channels=2, out_channels=2, depth=2).backbone
        assert not backbone.final_layer.activation
        assert all(layer.activation for layer in backbone.encoder_layers)
        assert all(layer.activation for layer in backbone.decoder_layers)
        assert backbone.middle_layer.activation
        assert set(DensityAwareGraphConv(4, 2, activation=False).state_dict()) == {
            "linear.weight",
            "linear.bias",
        }


class TestDegreeNormalisation:
    @staticmethod
    def _weighted(batch: int | None) -> torch.Tensor:
        torch.manual_seed(1)
        shape = (12, 12) if batch is None else (batch, 12, 12)
        dense = torch.rand(shape) * (torch.rand(shape) < 0.3)
        return dense + torch.eye(12)

    @pytest.mark.parametrize("batch", [None, 3, 6])
    def test_sparse_and_dense_adjacencies_aggregate_alike(self, batch: int | None) -> None:
        # The sparse path summed raw neighbours while the dense path used D^-1/2 A D^-1/2.
        dense = self._weighted(batch)
        layer = DensityAwareGraphConv(5, 4)
        x = torch.randn(batch or 2, 12, 5)
        torch.testing.assert_close(
            layer(x, dense.to_sparse()), layer(x, dense), rtol=1e-5, atol=1e-6
        )

    def test_the_owner_matches_the_closed_form_in_both_layouts(self) -> None:
        dense = self._weighted(None)
        inv_sqrt = dense.sum(-1).clamp(min=1.0).rsqrt()
        expected = inv_sqrt[:, None] * dense * inv_sqrt[None, :]
        torch.testing.assert_close(symmetric_degree_normalize(dense), expected)
        torch.testing.assert_close(
            symmetric_degree_normalize(dense.to_sparse()).to_dense(), expected
        )

    def test_a_pre_normalised_adjacency_is_not_normalised_twice(self) -> None:
        dense = self._weighted(None)
        layer = DensityAwareGraphConv(5, 4)
        x = torch.randn(2, 12, 5)
        once = layer(x, symmetric_degree_normalize(dense), adj_normalized=True)
        torch.testing.assert_close(once, layer(x, dense))

    def test_the_lattice_graph_is_normalised_once_and_the_model_still_copies(self) -> None:
        import copy

        m = _model()
        with torch.no_grad():
            m(torch.rand(1, 1, 16, 16))
            first = m.backbone._adjacency_cache[1]
            out = m(torch.rand(2, 1, 16, 16))
        assert m.backbone._adjacency_cache[1] is first
        assert "_adjacency_cache" not in "".join(m.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(
                copy.deepcopy(m)(torch.ones(2, 1, 16, 16)), m(torch.ones(2, 1, 16, 16))
            )
        assert out.shape == (2, 1, 16, 16)


class TestExplicitDensity:
    @staticmethod
    def _nodes() -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
        m = _model(in_channels=2, out_channels=2)
        nodes = m._grid_to_graph(torch.randn(2, 2, 8, 8))
        return m.backbone, nodes, knn_adjacency(nodes[0, :, 2:4].contiguous(), k=8)

    def test_a_passed_density_is_used_instead_of_the_node_channel(self) -> None:
        # The argument was overwritten by channel 4, so a caller's density never reached a layer.
        backbone, nodes, adj = self._nodes()
        density = torch.linspace(0.1, 3.0, nodes.shape[1])
        with torch.no_grad():
            default = backbone(nodes, adj)
            explicit = backbone(nodes, adj, dcf=density)
            batched = backbone(nodes, adj, dcf=density.expand(2, -1))
        assert (explicit - default).abs().max() > 1e-4
        torch.testing.assert_close(batched, explicit)

    def test_no_density_falls_back_to_the_node_channel(self) -> None:
        backbone, nodes, adj = self._nodes()
        with torch.no_grad():
            torch.testing.assert_close(
                backbone(nodes, adj), backbone(nodes, adj, dcf=nodes[..., 4])
            )


@pytest.mark.parametrize("dim", [8, 16, 33, 64, 128])
def test_timestep_embedding_bit_identical_to_pre_shared_ladder(dim):
    import torch

    from spectramr.models.generators.graph_unet_generator import _sinusoidal_timestep_embedding
    half = dim // 2
    t = torch.linspace(0.0, 999.0, 5)
    freqs = torch.exp(torch.arange(half) * -(torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None] * freqs[None, :]
    want = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    got = _sinusoidal_timestep_embedding(t, dim)
    assert torch.equal(got[:, : 2 * half], want)
