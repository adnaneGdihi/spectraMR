"""Parity of the plane ``M4RawRepetitionTripletDataset`` with its owner on the owner tests' trees
(integer and sub-pixel rigid fits): records, keys in order, dtypes, shapes, values (allclose: FFTs,
the ramp's ``cos``/``sin``, an RSS root; ``noise_power`` bitwise), in single and double precision;
drawn pairs given the plane's draw, their distribution and thread-count independence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.datasets.test_m4raw_repetition_triplet import _tree
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw_triplet import assert_same
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.m4raw_repetition_triplet", exc_type=ImportError
)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.draws import draw_scope  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_repetition_triplet")
ordered_pair_from_code = twin(
    __name__, "spectramr.data.m4raw.pair_draw"
).ordered_pair_from_code

ROOT = 13


def _trees(tmp_path: Path, subpixel: bool = True, **kw) -> dict:
    tree = _tree(tmp_path, **kw)
    if subpixel:  # the owner tests' fits are whole pixels; a fractional one exercises the ramp
        for root, contrast, shift in (
            ("A", "T2", (0.0, -2.25, 0.5)),
            ("B", "FLAIR", (1.0, 0.37, -1.6)),
        ):
            with h5fx.File(tmp_path / root / "split" / f"s1_{contrast}00.h5", "a") as f:
                f.attrs["registration_shift_px"] = np.asarray(shift)
    return tree


def _pair(tmp_path, deterministic=True, **kw):
    tree = _trees(tmp_path, **kw)
    return (
        owner_mod.M4RawRepetitionTripletDataset(**tree, split="split", deterministic=deterministic),
        plane_mod.M4RawRepetitionTripletDataset(**tree, split="split", deterministic=deterministic),
    )


def _same(got, want) -> None:
    assert_same(got, want)
    assert torch.equal(got["noise_power"], want["noise_power"])


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("subpixel", [False, True])
def test_items_match_the_owner(tmp_path, subpixel, precision):
    configure_precision(PrecisionPlan(mode=precision))
    try:
        want, got = _pair(tmp_path, subpixel=subpixel, skipped_columns=8)
        assert got.records == want.records and got.split_records() == want.split_records()
        assert len(got) == len(want) == 2
        for i in range(len(want)):
            _same(got[i], want[i])
    finally:
        configure_precision(PrecisionPlan())


def plane_pair(pass_index: int, i: int, contrast: str, n: int) -> tuple[int, int]:
    token = f"plane|{pass_index}|{i}|m4raw_rep_triplet.pair.{contrast}|0"
    u = native.plane_below(derive_seed(ROOT, SeedStream.DATA_SAMPLE, (token,)), n * (n - 1), 1)[0]
    return ordered_pair_from_code(n, int(u))


def test_drawn_pairs_match_the_owner_given_the_planes_draw(tmp_path, monkeypatch):
    want, got = _pair(tmp_path, deterministic=False, flair_reps=3)
    state = {"p": 0, "i": 0}

    def sample(reps, k):
        assert k == 2
        contrast = reps[0].stem.split("_")[1][:-2]
        a, b = plane_pair(state["p"], state["i"], contrast, len(reps))
        return [reps[a], reps[b]]

    monkeypatch.setattr(owner_mod.random, "sample", sample)
    for p in range(3):
        for i in range(len(want)):
            state.update(p=p, i=i)
            with draw_scope(i, pass_index=p, seed=ROOT):
                g = got[i]
            _same(g, want[i])
    with pytest.raises(RuntimeError, match="draw_scope"):
        got[0]


def test_drawn_pairs_are_uniform_over_the_ordered_pairs(tmp_path):
    _, got = _pair(tmp_path, deterministic=False, subpixel=False, flair_reps=3)
    seen: dict[bytes, int] = {}
    passes = 600
    for p in range(passes):
        with draw_scope(0, pass_index=p, seed=ROOT):
            flair = got[0]["input"].data[2].numpy().tobytes()
        seen[flair] = seen.get(flair, 0) + 1
    # The input's FLAIR is one of 3 repetitions, each first of 2 of the 6 ordered pairs.
    assert len(seen) == 3
    expected = passes / 3
    chi2 = sum((c - expected) ** 2 / expected for c in seen.values())
    assert chi2 < 13.8, seen  # chi-square, 2 degrees of freedom, p = 0.001


def test_draws_do_not_depend_on_the_loaders_thread_count(tmp_path):
    _, got = _pair(tmp_path, deterministic=False)
    runs = []
    for workers in (0, 1, 4):
        with draw_scope("run", seed=ROOT):
            runs.append(list(P.SubjectsLoader(got, batch_size=2, num_workers=workers)))
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_a_negative_slice_after_the_offset_raises_the_owners_text(tmp_path):
    tree = _trees(tmp_path)
    with h5fx.File(tmp_path / "B" / "split" / "s1_FLAIR00.h5", "a") as f:
        f.attrs["registration_slice_offset"] = 2
    want = owner_mod.M4RawRepetitionTripletDataset(**tree, split="split", deterministic=True)
    got = plane_mod.M4RawRepetitionTripletDataset(**tree, split="split", deterministic=True)
    with pytest.raises(IndexError) as w:
        want[0]
    with pytest.raises(IndexError) as g:
        got[0]
    assert str(g.value) == str(w.value)


def test_the_core_refuses_an_unknown_option(tmp_path):
    _, got = _pair(tmp_path)
    src = plane_mod.SOURCE
    with pytest.raises(ValueError, match="bogus"):
        native.DatasetIndex(
            src.kind,
            [],
            src.options(
                [("pairs", "first"), ("precision", "single"), ("compute", None), ("bogus", 1)]
            ),
        )
    with pytest.raises(ValueError, match="pairs"):
        native.DatasetIndex(
            src.kind,
            [],
            src.options([("pairs", "some"), ("precision", "single"), ("compute", None)]),
        )
    assert len(got) == 2
