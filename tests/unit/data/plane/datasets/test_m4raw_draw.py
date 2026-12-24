"""``input_repetition: random`` on the plane ``M4RawRepetitionDataset``: the draw is keyed on
(root, pass, item) through the plane's stream, so it is distribution-only against the owner's.
Given the plane's draw, injected into the owner, every item is the owner's; the drawn input is
uniform over the loaded repetitions; the loader's thread count does not change a draw."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed
from spectramr.data.m4raw.pair_draw import ordered_pair_from_code
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item, files  # noqa: F401
from tests.unit.data.plane.datasets.test_universal import _same_batch

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.draws import draw_scope  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")

ROOT, PAIR_SEED = 11, 5
RANDOM = {"input_repetition": "random"}
PAM = {**RANDOM, "target_mode": "phase_aligned_mean"}
PAIR = {
    **RANDOM,
    "target_mode": "rep_pair",
    "nex_target_exclude_input": True,
    "pair_seed": PAIR_SEED,
}
SAME = {**RANDOM, "target_mode": "same_repetition", "pair_seed": PAIR_SEED}
RANDOM_CASES = [
    ({**PAM, "coil_processing_mode": "none"}, False),
    ({**PAM, "coil_processing_mode": "rss", "emit_alternate_input": True}, False),
    ({**PAM, "coil_processing_mode": "rss", "phase_encode_axis": -1}, False),
    ({**PAM, "coil_processing_mode": "none", "emit_heldout_repetitions": True}, False),
    ({**PAIR, "coil_processing_mode": "none", "emit_heldout_repetitions": True}, False),
    ({**PAIR, "coil_processing_mode": "rss"}, False),
    ({**SAME, "coil_processing_mode": "flatten"}, True),
]


def _below(root: int, pass_index: int, idx: int, op: str, bound: int) -> int:
    token = f"plane|{pass_index}|{idx}|{op}|0"
    return int(native.plane_below(derive_seed(root, SeedStream.DATA_SAMPLE, (token,)), bound, 1)[0])


def plane_draw(kw: dict, pass_index: int, idx: int, n: int) -> tuple[int, int | None]:
    """The plane's draw recomputed from its documented key."""
    if n < 2:
        return 0, None
    if kw["target_mode"] == "rep_pair":
        u = _below(PAIR_SEED, pass_index, idx, "m4raw.repetition_pair", n * (n - 1))
        return ordered_pair_from_code(n, u)
    root = PAIR_SEED if kw["target_mode"] == "same_repetition" else ROOT
    return _below(root, pass_index, idx, "m4raw.input_repetition", n), None


def _pair(files, **kw):  # noqa: F811
    kw = {"single_contrast": True, **kw}
    return owner_mod.M4RawRepetitionDataset(files, **kw), plane_mod.M4RawRepetitionDataset(files, **kw)


class _Injected:
    """The owner's two draw objects answering with the plane's draw for one pass."""

    def __init__(self, kw: dict, pass_index: int) -> None:
        self.kw, self.pass_index, self.drawn = kw, pass_index, []

    def __call__(self, n: int, idx: int) -> tuple[int, int]:
        k, j = plane_draw(self.kw, self.pass_index, idx, n)
        self.drawn.append(k)
        return k, j

    def repetition(self, n: int, idx: int) -> int:
        return self(n, idx)[0]


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("kw, exact", RANDOM_CASES)
def test_items_match_the_owner_given_the_planes_draw(files, kw, exact, sliced):  # noqa: F811
    want, got = _pair(files, slice_level_records=sliced, **kw)
    drawn = []
    for p in range(3):
        inj = _Injected(kw, p)
        if want._draw_pair is not None:
            want._draw_pair = inj
        current = {"i": 0}
        want._draw_input = lambda n, inj=inj, c=current: inj(n, c["i"])[0]
        for i in range(len(want)):
            current["i"] = i
            with draw_scope(i, pass_index=p, seed=ROOT):
                g = got[i]
            assert_same_item(g, want[i], exact)
        sizes = [len(got.index[i]["paths"]) for i in range(len(got))]
        drawn += [plane_draw(kw, p, i, n)[0] for i, n in enumerate(sizes)]
    assert any(drawn) and 0 in drawn


def test_repetition_zero_unreadable_is_served_under_random(files):  # noqa: F811
    want, got = _pair(files, coil_processing_mode="none", **PAM)
    files[0].unlink()
    want._draw_input = lambda n: plane_draw(PAM, 0, 0, n)[0]
    with draw_scope(0, pass_index=0, seed=ROOT):
        g = got[0]
    assert_same_item(g, want[0], exact=False)


@pytest.mark.parametrize("kw", [PAM, PAIR])
def test_the_drawn_input_is_uniform_over_the_loaded_repetitions(files, kw):  # noqa: F811
    _, got = _pair(files, coil_processing_mode="none", **kw)
    i = next(i for i, g in enumerate(got.index) if len(g["paths"]) == 3)
    passes = 600
    seen: dict[str, int] = {}
    for p in range(passes):
        with draw_scope(i, pass_index=p, seed=ROOT):
            path = got[i]["source_path"]
        seen[path] = seen.get(path, 0) + 1
    counts = torch.tensor(list(seen.values()), dtype=torch.float64)
    assert len(seen) == 3, seen
    expected = passes / 3
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < 13.8, counts  # chi-square, 2 degrees of freedom, p = 0.001


def test_draws_do_not_depend_on_the_loaders_thread_count(files):  # noqa: F811
    _, got = _pair(files, coil_processing_mode="none", slice_level_records=True, **PAM)
    runs = []
    for workers in (0, 1, 4):
        with draw_scope("run", seed=ROOT):
            batches = list(P.SubjectsLoader(got, batch_size=3, num_workers=workers))
        runs.append(batches)
    for other in runs[1:]:
        assert len(other) == len(runs[0])
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_a_random_input_outside_a_draw_scope_raises(files):  # noqa: F811
    _, got = _pair(files, coil_processing_mode="none", **PAM)
    with pytest.raises(RuntimeError, match="draw_scope"):
        got[0]
    _, first = _pair(files, coil_processing_mode="none")
    first[0]


def test_the_m4raw_coil_count_refusal_names_no_svd_mode(files):  # noqa: F811
    with pytest.raises(ValueError) as e:
        plane_mod.M4RawRepetitionDataset(files, single_contrast=True, num_virtual_coils=2)
    assert "num_virtual_coils=2" in str(e.value) and "svd" not in str(e.value).lower()
