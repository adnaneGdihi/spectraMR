"""Tests for :class:`spectramr.data.plane.datasets.preprocessed.PreprocessedMRIDataset`.

Regression coverage for DC-2: ``_apply_split`` used to return the *full*
sample list for any split string that was neither ``'train'`` nor ``'val'``
(the ``else`` branch). A typo such as ``split='test'`` would then silently
train on the entire dataset — a NN#3 / pitfall #9 silent fallback. The fix
raises ``ValueError`` for unknown split values.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.data.index.preprocessed_index import PreprocessedIndex
from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset


def _apply_split(split: str):
    """Invoke the (effectively static) ``_apply_split`` without full __init__.

    ``_apply_split`` only consumes its explicit arguments, so it is safe to
    call unbound on a bare instance created via ``__new__``.
    """
    samples = [f"s{i}" for i in range(10)]
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    return PreprocessedIndex._apply_split(
        inst, samples, split, validation_split=0.2, split_seed=0
    )


def test_apply_split_sides_are_a_disjoint_cover() -> None:
    train, val = _apply_split("train"), _apply_split("val")
    assert train and val
    assert sorted(train + val) == sorted(f"s{i}" for i in range(10))
    assert not set(train) & set(val)


def test_apply_split_unknown_value_raises() -> None:
    """An unknown split (e.g. 'test' or a typo) must raise, not return all."""
    with pytest.raises(ValueError, match="Unknown split value"):
        _apply_split("test")


def test_apply_split_without_a_seed_raises() -> None:
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    with pytest.raises(ValueError, match="split_seed"):
        PreprocessedIndex._apply_split(inst, ["s0", "s1"], "val", 0.5, None)


def test_apply_split_is_the_crate_partition() -> None:
    from spectramr.data.splits.resolve import identity_column, split_by_strategy
    from spectramr.data.splits.split_utils import record_split_key
    from spectramr.data.splits.strategy_table import random_strategy

    samples = [f"s{i}" for i in range(10)]
    columns = {"subject_id": identity_column(samples, record_split_key)}
    train, val, _, _ = split_by_strategy(samples, columns, random_strategy(0.2), 0, naming="release")
    assert (_apply_split("train"), _apply_split("val")) == (train, val)


def test_a_tiny_corpus_does_not_yield_an_empty_val_split() -> None:
    samples = [f"s{i}" for i in range(3)]
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    out = PreprocessedIndex._apply_split(
        inst, samples, "val", validation_split=0.1, split_seed=0
    )
    assert len(out) == 1


def test_single_sample_corpus_raises_instead_of_emptying_a_split() -> None:
    """One file cannot form a non-overlapping split; the resolver raises."""
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    with pytest.raises(ValueError):
        PreprocessedIndex._apply_split(
            inst, ["s0"], "train", validation_split=0.2, split_seed=0
        )


# ---------------------------------------------------------------------------
# image_to_graph — a 3-D volume must contribute EVERY slice, not the center one
# ---------------------------------------------------------------------------


def test_image_to_graph_2d_grid_node_count() -> None:
    """A 2-D (C, H, W) image maps to H*W grid nodes."""
    torch = pytest.importorskip("torch")
    from spectramr.data.plane.datasets.preprocessed import GraphRepresentation
    from spectramr.data.preprocessed_graph import image_to_graph

    g = image_to_graph(torch.zeros(1, 4, 4), graph_type=GraphRepresentation.GRID_4)
    assert g["num_nodes"] == 16
    assert g["x"].shape[0] == 16


def test_image_to_graph_volume_covers_all_slices() -> None:
    """A (C, H, W, D) volume yields D*H*W nodes — every slice, not the center."""
    torch = pytest.importorskip("torch")
    from spectramr.data.plane.datasets.preprocessed import GraphRepresentation
    from spectramr.data.preprocessed_graph import image_to_graph

    c, h, w, d = 1, 4, 4, 3
    vol = torch.arange(c * h * w * d, dtype=torch.float32).reshape(c, h, w, d)
    g = image_to_graph(vol, graph_type=GraphRepresentation.GRID_4)
    # All 3 slices become nodes, not silently collapsed to the central H*W=16.
    assert g["num_nodes"] == d * h * w
    assert g["x"].shape[0] == d * h * w


def test_image_to_graph_volume_edges_stay_within_each_slice() -> None:
    """Per-slice grids are disjoint: no edge crosses the slice boundary."""
    torch = pytest.importorskip("torch")
    from spectramr.data.plane.datasets.preprocessed import GraphRepresentation
    from spectramr.data.preprocessed_graph import image_to_graph

    h, w, d = 4, 4, 3
    vol = torch.zeros(1, h, w, d)
    g = image_to_graph(vol, graph_type=GraphRepresentation.GRID_4)
    nodes_per_slice = h * w
    src = g["edge_index"][0]
    dst = g["edge_index"][1]
    # Both endpoints of every edge fall in the same slice block.
    assert torch.equal(src // nodes_per_slice, dst // nodes_per_slice)


# ---------------------------------------------------------------------------
# __init__ must set each filter exactly once (issue #671)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attr", ["contrasts", "sessions"])
def test_init_assigns_each_filter_exactly_once(attr: str) -> None:
    """``__init__`` assigned ``contrasts``/``sessions`` twice, 45 lines apart.

    Both copies were byte-identical, so nothing misbehaved and no behavioural
    test could have caught it. The hazard is the next edit: normalising the
    first copy (a locale-aware ``upper()``, a dedupe, a validation raise) would
    be silently undone by the second, and the symptom would surface far from
    the change. Asserting the *count* is the only thing that pins it, so this
    reads the source rather than the object.
    """
    import ast
    import inspect
    import textwrap

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(PreprocessedIndex.__init__))
    )
    writes = [
        node
        for node in ast.walk(tree)
        for target in getattr(node, "targets", [])
        if isinstance(node, ast.Assign)
        and isinstance(target, ast.Attribute)
        and target.attr == attr
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ]
    assert len(writes) == 1, (
        f"self.{attr} is assigned {len(writes)}x in __init__; a second write "
        "silently discards whatever the first one computed"
    )


def test_apply_split_keeps_each_subject_on_one_side() -> None:
    """Two volumes per subject: a by-sample split put subject 2 on both sides."""
    from pathlib import Path

    from spectramr.data.index.preprocessed_artifacts import PreprocessedSample

    samples = [
        PreprocessedSample(f"subj{i // 2}", Path(f"in{i}.npy"), Path(f"tg{i}.npy"))
        for i in range(10)
    ]
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    train = PreprocessedIndex._apply_split(inst, samples, "train", validation_split=0.3, split_seed=0)
    val = PreprocessedIndex._apply_split(inst, samples, "val", validation_split=0.3, split_seed=0)
    assert {s.subject_id for s in train}.isdisjoint({s.subject_id for s in val})
    assert len(train) + len(val) == 10


def _loop_grid_edges(height: int, width: int, diagonal: bool) -> torch.Tensor:
    """The per-pixel loop ``_grid_edges`` replaced, kept as the reference order."""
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
    from spectramr.data.preprocessed_graph import _grid_edges

    edges = _grid_edges(*shape, diagonal=diagonal)

    assert edges.dtype == torch.long
    assert torch.equal(edges, _loop_grid_edges(*shape, diagonal))


@pytest.mark.parametrize("depth", [1, 3])
def test_kspace_2ch_output_matches_the_permuted_stack(depth: int) -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.enums import OutputDomain
    from spectramr.data import plane as tio

    kspace = torch.complex(torch.randn(4, 6, 5, depth), torch.randn(4, 6, 5, depth))
    inst = PreprocessedMRIDataset.__new__(PreprocessedMRIDataset)
    inst.output_domain = OutputDomain.KSPACE_2CH  # ty: ignore[missing-attribute]
    inst._kspace_keys = ("input",)  # ty: ignore[missing-attribute]
    subject = tio.Subject(input=tio.ScalarImage(tensor=kspace))
    sample = SimpleNamespace(input_path="in.pt", target_path="tgt.pt")

    out = inst._to_output_domain(subject, sample)["input"].data

    d = kspace.permute(3, 0, 1, 2)
    ref = torch.stack([d.real, d.imag], dim=-3).flatten(-4, -3).permute(1, 2, 3, 0)
    assert torch.equal(out, ref) and out.is_contiguous()
    assert out.data_ptr() != kspace.data_ptr()

def test_session_filters_are_refused_now_that_no_manifest_carries_a_session(tmp_path) -> None:
    """The .pkl manifests that carried a session are retired; the filter would match nothing."""
    import pytest

    from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset

    with pytest.raises(ValueError, match="sessions"):
        PreprocessedMRIDataset(tmp_path, sessions=["01"])
