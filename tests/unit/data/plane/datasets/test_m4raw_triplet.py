"""Parity of the plane ``M4RawTripletDataset`` with its owner on the owner tests' registered trees:
records, and per item the same keys in order, types, dtypes, shapes and values (allclose: an FFT
and an RSS root); fixed views exactly, drawn views given the plane's draw, their distribution, and
thread-count independence."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed
from spectramr.data.plane_spec.contrastive_views import ContrastiveViews
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.datasets.test_m4raw_triplet_dataset import _tree
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_universal import _same_batch

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw_triplet", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.draws import draw_scope  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_triplet_dataset")
ordered_pair_from_code = twin(
    __name__, "spectramr.data.m4raw.pair_draw"
).ordered_pair_from_code

ROOT = 3
IDS = {"T1": 4, "T2": 7, "FLAIR": 9}


def _views(deterministic: bool):
    return ContrastiveViews(
        IDS, positive="co_registered_subject", deterministic=deterministic
    )


def _close(g: torch.Tensor, w: torch.Tensor) -> bool:
    scale = max(float(w.abs().max()), 1.0) if w.numel() else 1.0
    return torch.allclose(g, w, rtol=0, atol=2e-5 * scale)


def assert_same(got, want) -> None:
    assert list(got.keys()) == list(want.keys())
    for k, w in want.items():
        g = got[k]
        if hasattr(w, "affine"):
            assert type(g).__name__ == type(w).__name__, k
            assert (g.data.dtype, tuple(g.data.shape)) == (w.data.dtype, tuple(w.data.shape)), k
            assert _close(g.data, w.data), k
            assert g.data.data_ptr() != got["input" if k == "target" else "target"].data.data_ptr()
        elif isinstance(w, torch.Tensor):
            assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape)), k
            assert _close(g.double(), w.double()) if w.is_floating_point() else torch.equal(g, w), k
        else:
            assert type(g) is type(w) and g == w, k


def plane_pair(pass_index: int, i: int) -> tuple[int, int]:
    token = f"plane|{pass_index}|{i}|m4raw_triplet.views|0"
    u = native.plane_below(derive_seed(ROOT, SeedStream.DATA_SAMPLE, (token,)), 6, 1)[0]
    return ordered_pair_from_code(3, int(u))


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("views", [None, True])
def test_items_match_the_owner(tmp_path, views, precision):
    configure_precision(PrecisionPlan(mode=precision))
    try:
        trees = _tree(tmp_path, s2_flair_registered=True)
        v = None if views is None else _views(True)
        want = owner_mod.M4RawTripletDataset(*trees, "split", v)
        got = plane_mod.M4RawTripletDataset(*trees, "split", v)
        assert got.records == want.records and got.split_records() == want.split_records()
        assert len(got) == len(want) == 4
        for i in range(len(want)):
            assert_same(got[i], want[i])
    finally:
        configure_precision(PrecisionPlan())


def test_drawn_views_match_the_owner_given_the_planes_draw(tmp_path):
    trees = _tree(tmp_path, s2_flair_registered=True)
    want = owner_mod.M4RawTripletDataset(*trees, "split", _views(False))
    got = plane_mod.M4RawTripletDataset(*trees, "split", _views(False))
    for p in range(3):
        for i in range(len(want)):
            want.views.pair = lambda _i, p=p, i=i: plane_pair(p, i)
            with draw_scope(i, pass_index=p, seed=ROOT):
                g = got[i]
            assert_same(g, want[i])
    with pytest.raises(RuntimeError, match="draw_scope"):
        got[0]


def test_drawn_views_are_uniform_over_the_ordered_pairs(tmp_path):
    got = plane_mod.M4RawTripletDataset(
        *_tree(tmp_path, s2_flair_registered=True), "split", _views(False)
    )
    counts: dict[tuple[int, int], int] = {}
    passes = 600
    for p in range(passes):
        with draw_scope(0, pass_index=p, seed=ROOT):
            s = got[0]
        key = (int(s["contrast_idx_a"]), int(s["contrast_idx_b"]))
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 6
    expected = passes / 6
    chi2 = sum((c - expected) ** 2 / expected for c in counts.values())
    assert chi2 < 20.5, counts  # chi-square, 5 degrees of freedom, p = 0.001


def test_draws_do_not_depend_on_the_loaders_thread_count(tmp_path):
    got = plane_mod.M4RawTripletDataset(
        *_tree(tmp_path, s2_flair_registered=True), "split", _views(False)
    )
    runs = []
    for workers in (0, 1, 4):
        with draw_scope("run", seed=ROOT):
            runs.append(list(P.SubjectsLoader(got, batch_size=2, num_workers=workers)))
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_an_in_place_write_on_input_leaves_target(tmp_path):
    got = plane_mod.M4RawTripletDataset(*_tree(tmp_path, s2_flair_registered=True), "split")
    s = got[0]
    before = s["target"].data.clone()
    s["input"].data.add_(1.0)
    assert torch.equal(s["target"].data, before)


def test_owner_refusals_come_first(tmp_path):
    with pytest.raises(FileNotFoundError):
        plane_mod.M4RawTripletDataset(tmp_path / "A", tmp_path / "B", "split")


def test_a_truncated_series_raises_by_name(tmp_path):
    trees = _tree(tmp_path, s2_flair_registered=True)
    got = plane_mod.M4RawTripletDataset(*trees, "split")
    path = got._files["s1"][1]
    path.write_bytes(path.read_bytes()[:2048])
    with pytest.raises((OSError, ValueError, KeyError)):
        got[0]
