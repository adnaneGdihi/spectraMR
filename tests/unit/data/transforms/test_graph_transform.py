"""Registry wiring for ``GraphEncodingTransform`` (finding D9).

``graph_encoding`` was the ONE name the old ``data.processing.transforms``
consumer recognised -- it matched the literal string and ``break``ed, which is
why every other declaration was silently discarded. It now resolves through the
registry like everything else, so the special case is gone.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.registry import build_transform, get_transform
from spectramr.data.plane.project.graph_encoding import GraphEncodingTransform

pytestmark = pytest.mark.usefixtures("plane_draws")


def test_graph_encoding_is_registered() -> None:
    entry = get_transform("graph_encoding")
    from spectramr.data.plane import project as plane_project

    assert entry.cls is plane_project.GraphEncodingTransform


def test_graph_encoding_declares_the_keys_it_adds() -> None:
    """``produces`` is what lets an audit ask 'did the mechanism fire?'."""
    produces = get_transform("graph_encoding").produces
    assert "graph_nodes" in produces
    assert "graph_h" in produces and "graph_w" in produces


def test_graph_encoding_reads_kspace() -> None:
    assert get_transform("graph_encoding").requires == ("kspace",)


def test_declared_kwargs_reach_the_constructor() -> None:
    t = build_transform("graph_encoding", k_neighbors=12, max_nodes=1024)
    assert t.k_neighbors == 12
    assert t.max_nodes == 1024


def _kspace_subject(file_id: str | None = "vol_a") -> tio.Subject:
    meta = {} if file_id is None else {"file_id": file_id, "slice_index": 1}
    k = torch.rand(2, 8, 8, 2, generator=torch.Generator().manual_seed(0))
    return tio.Subject(kspace=tio.ScalarImage(tensor=k), **meta)


def test_node_subsample_is_a_function_of_the_sample() -> None:
    t = GraphEncodingTransform(k_neighbors=4, max_nodes=16, run_seed=42)
    first = t(_kspace_subject())["graph_nodes"]
    torch.testing.assert_close(first, t(_kspace_subject())["graph_nodes"], rtol=0, atol=0)
    assert not torch.equal(first, t(_kspace_subject("vol_b"))["graph_nodes"])


def test_node_subsample_without_file_id_raises() -> None:
    with pytest.raises(ValueError, match="file_id"):
        GraphEncodingTransform(max_nodes=16)(_kspace_subject(None))


def test_no_subsample_needs_no_file_id() -> None:
    out = GraphEncodingTransform(max_nodes=64)(_kspace_subject(None))
    assert out["graph_nodes"].shape == (2, 64, 5)
