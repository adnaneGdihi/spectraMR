"""The repetitions the live M4Raw dataset serves match the proven model, as does its
response to an unreadable group.

Synthetic groups of n = 1, 2 and 3 repetitions, each repetition with its own noise and
phase, go through the plane ``M4RawRepetitionDataset``. Each published key is identified
with the repetition it carries (the input exactly; a reference by magnitude, since it is
phase-aligned to the input), ``Z`` when zero-filled and ``U`` when not published. Training
under ``input_repetition: random`` is compared on every group over several passes against
the model fed the draw recomputed from the plane's key; validation under ``all_other_reps`` and the
held-out keys over every emit combination. Under ``same_repetition`` with
``input_repetition: random`` the served input and target are one repetition, the one the
recomputed draw names, and every repetition of a group is reachable.
The response to an unreadable group is in ``test_bend_target_composition_splits.py``.
"""

from __future__ import annotations

import json
from typing import get_args

import numpy as np
import pytest
import torch
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool, cases_program

import spectramr.data.m4raw.constants as m4raw_constants
import spectramr.data.plane.datasets.m4raw as m4raw_mod
from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed
from spectramr.data.m4raw.pair_draw import ordered_pair_from_code
from spectramr.data.plane._native import native
from spectramr.data.plane.draws import draw_scope
from tests.utils import h5_fixture as h5fx

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "target_composition" / "model.bend"
SEED, PASSES, GROUPS = 11, 8, 3
KEYS = ("input", "target", m4raw_constants.TARGET_ALT_KEY, *m4raw_constants.HELDOUT_KEYS)


def _write_group(root, stem: str, n: int, seed: int) -> tuple[list, list]:
    rng = np.random.default_rng(seed)
    shape = (1, 2, 16, 16)
    files, reps = [], []
    for i in range(n):
        noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        k = (noise * np.exp(1j * (0.7 * i + 0.2))).astype(np.complex64)
        path = root / f"{stem}{i + 1:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    return files, reps


def _complex(image) -> torch.Tensor:
    t = image.data.permute(3, 0, 1, 2)
    return torch.complex(t[:, 0::2], t[:, 1::2])


def _which(subject, key: str, reps) -> str:
    if key not in subject:
        return "U"
    x = _complex(subject[key])
    if not x.abs().any():
        return "Z"
    if key == "input":
        (i,) = [i for i, r in enumerate(reps) if torch.equal(x, r)]
    else:
        (i,) = [i for i, r in enumerate(reps) if torch.allclose(x.abs(), r.abs(), atol=1e-5)]
    return str(i)


def _dataset(files, cls=m4raw_mod.M4RawRepetitionDataset, **kw):
    return cls(
        h5_files=files, single_contrast=True, coil_processing_mode="none",
        target_mode="rep_pair", nex_target_exclude_input=True, **kw,
    )  # fmt: skip


def _served(ds, idx: int, reps, pass_index: int = 0) -> tuple[str, ...]:
    try:
        with draw_scope(idx, pass_index=pass_index, seed=SEED):
            subject = ds[idx]
    except RuntimeError:
        return ("S",)
    return tuple(_which(subject, k, reps) for k in KEYS)


def _below(pass_index: int, idx: int, op: str, bound: int) -> int:
    """The plane's draw recomputed from its documented key."""
    token = f"plane|{pass_index}|{idx}|{op}|0"
    seed = derive_seed(SEED, SeedStream.DATA_SAMPLE, (token,))
    return int(native.plane_below(seed, bound, 1)[0])


def _drawn_pair(n: int, pass_index: int, idx: int) -> tuple[int, int]:
    u = _below(pass_index, idx, "m4raw.repetition_pair", n * (n - 1))
    return ordered_pair_from_code(n, u)


def _drawn_repetition(n: int, pass_index: int, idx: int) -> int:
    return 0 if n < 2 else _below(pass_index, idx, "m4raw.input_repetition", n)


def _cases(root, cls=m4raw_mod.M4RawRepetitionDataset) -> list[tuple]:
    """``(bend call, python row)`` for every route the dataset serves."""
    out = []
    for n in (2, 3):
        files, reps = [], []
        for g in range(GROUPS):
            f, r = _write_group(root, f"n{n}g{g}_T1", n, seed=10 * n + g)
            files += f
            reps.append(r)
        train = _dataset(files, cls, input_repetition="random", pair_seed=SEED)
        for p in range(PASSES):
            for idx in range(len(train)):
                k, j = _drawn_pair(n, p, idx)
                call = f"M.served({n}n, {k}n, M.Drawn{{{j}n}}, False{{}}, False{{}})"
                out.append((call, _served(train, idx, reps[idx], p)))
        for alt in (True, False):
            for held in (True, False):
                val = _dataset(
                    files, cls, input_repetition="first", emit_target_alt=alt,
                    emit_heldout_repetitions=held,
                )  # fmt: skip
                call = f"M.served({n}n, 0n, M.First{{}}, {bend_bool(alt)}, {bend_bool(held)})"
                out += [(call, _served(val, i, reps[i])) for i in range(len(val))]
    # One repetition: refused at construction, or skipped at load, under every fallback.
    files, reps = _write_group(root, "n1_T1", 1, seed=1)
    for fallback in get_args(DataConfigSchema.model_fields["nex_fallback"].annotation):
        try:
            row = _served(
                _dataset(files, cls, input_repetition="first", nex_fallback=fallback), 0, reps
            )
        except ValueError:
            row = ("S",)
        out.append(("M.served(1n, 0n, M.First{}, False{}, False{})", row))
    return out


_OUT = """def ref(r: M.Ref) -> List<Nat>:
  match r:
    case M.Rep{i}:
      [i]
    case M.Zeroed{}:
      [90n]
    case M.Unpublished{}:
      [85n]

def out(s: M.Served) -> List<List<Nat>>:
  match s:
    case M.Served{i, t, a, ha, hb}:
      [[i], ref(t), ref(a), ref(ha), ref(hb)]
    case M.Skipped{}:
      [[83n]]
"""
_CODE = {90: "Z", 85: "U", 83: "S"}


def _decode(rows) -> list[tuple[str, ...]]:
    return [tuple(_CODE.get(v, str(v)) for (v,) in row) for row in rows]


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> list[tuple]:
    return _cases(tmp_path_factory.mktemp("m4raw_groups"))


@pytest.fixture(scope="module")
def bend_side(cases, bend_cases) -> list[tuple[str, ...]]:
    program = cases_program(
        [f"out({c})" for c, _ in cases], defs=_OUT, returns="List<List<List<Nat>>>"
    )
    parse = lambda s: json.loads(s.replace("n", ""))  # noqa: E731
    return _decode(bend_cases("target_serving", program, model=MODEL, parse=parse))


def test_served_repetitions_match_the_proven_model(cases, bend_side) -> None:
    assert_agrees([py for _, py in cases], lambda py: py, bend_side)


def test_serving_cases_cover_every_route(cases, bend_side) -> None:
    for n in (2, 3):
        drawn = {c for c, _ in cases if c.startswith(f"M.served({n}n") and "Drawn" in c}
        assert len(drawn) == n * (n - 1), f"the training draws miss an ordered pair of {n}"
    assert_covers({r[0] for r in bend_side if len(r) > 1}, {"0", "1", "2"}, "input")
    assert_covers({r[1] for r in bend_side if len(r) > 1}, {"0", "1", "2"}, "target")
    assert_covers({r[2] for r in bend_side if len(r) > 1}, {"2", "Z", "U"}, "target_alt")
    assert_covers({r[3] for r in bend_side if len(r) > 1}, {"1", "2", "U"}, "heldout_a")
    assert_covers({r[4] for r in bend_side if len(r) > 1}, {"1", "Z", "U"}, "heldout_b")
    assert ("S",) in bend_side


class _Mutant:
    """The plane dataset with one served defect planted: the kernel is Rust, so the plants act on
    the constructor arguments and the served subject."""

    def __init__(self, edit=None, kwargs=lambda kw: kw, lenient: bool = False, **kw) -> None:
        self.edit, self.ds = edit, None
        try:
            self.ds = m4raw_mod.M4RawRepetitionDataset(**kwargs(kw))
        except ValueError:
            if not lenient:
                raise

    def __len__(self) -> int:
        return 1 if self.ds is None else len(self.ds)

    def __getitem__(self, idx: int):
        if self.ds is None:
            return {}
        subject = self.ds[idx]
        if self.edit is not None:
            self.edit(subject)
        return subject


def _replace(key: str, source: str):
    def edit(subject) -> None:
        if key in subject and source in subject:
            subject[key] = subject[source]

    return edit


def _other_seed(kw: dict) -> dict:
    return {**kw, "pair_seed": SEED + 1} if "pair_seed" in kw else kw


_DATASET_MUTANTS = {
    "drawn_pair_ignored": {"kwargs": _other_seed},
    "target_is_the_input": {"edit": _replace("target", "input")},
    "second_reference_repeats_the_first": {
        "edit": _replace(m4raw_constants.TARGET_ALT_KEY, "target")
    },
    "heldout_a_is_the_target": {"edit": _replace("heldout_a", "target")},
    "single_repetition_served": {"lenient": True},
}


def _mutant(**plant_kw):
    return lambda **kw: _Mutant(**plant_kw, **kw)


@pytest.mark.parametrize("name", sorted(_DATASET_MUTANTS))
def test_planted_dataset_mutation_is_caught(name, bend_side, tmp_path) -> None:
    rows = [py for _, py in _cases(tmp_path, _mutant(**_DATASET_MUTANTS[name]))]
    assert rows != bend_side


# ---- target_mode same_repetition with input_repetition random ----------------------------

SAME_NS = (1, 2, 3)
SAME_GROUPS = 6


def _same_dataset(files, cls, loo: bool):
    return cls(
        h5_files=files, single_contrast=True, coil_processing_mode="none",
        target_mode="same_repetition", nex_target_exclude_input=loo,
        input_repetition="random", pair_seed=SEED,
    )  # fmt: skip


def _same_cases(root, cls=m4raw_mod.M4RawRepetitionDataset) -> list[tuple]:
    """``(bend call, python row)`` over every group size, pass and leave-one-out setting."""
    out = []
    for n in SAME_NS:
        files, reps = [], []
        for g in range(SAME_GROUPS):
            f, r = _write_group(root, f"s{n}g{g}_T1", n, seed=100 + 10 * n + g)
            files += f
            reps.append(r)
        for loo in (True, False):
            train = _same_dataset(files, cls, loo)
            for p in range(PASSES):
                for idx in range(len(train)):
                    drawn = _drawn_repetition(n, p, idx)
                    call = f"M.served_same({n}n, {drawn}n)"
                    out.append((call, _served(train, idx, reps[idx], p)))
    return out


@pytest.fixture(scope="module")
def same_cases(tmp_path_factory) -> list[tuple]:
    return _same_cases(tmp_path_factory.mktemp("m4raw_same_groups"))


@pytest.fixture(scope="module")
def same_bend(same_cases, bend_cases) -> list[tuple[str, ...]]:
    program = cases_program(
        [f"out({c})" for c, _ in same_cases], defs=_OUT, returns="List<List<List<Nat>>>"
    )
    parse = lambda s: json.loads(s.replace("n", ""))  # noqa: E731
    return _decode(bend_cases("target_serving_same", program, model=MODEL, parse=parse))


def test_same_repetition_serves_the_drawn_repetition_as_input_and_target(
    same_cases, same_bend
) -> None:
    assert_agrees([py for _, py in same_cases], lambda py: py, same_bend)
    assert all(row[0] == row[1] != "U" for row in same_bend), "target is not the input"


def _reached(draw) -> dict[int, set[int]]:
    return {n: {draw(n, p, g) for p in range(PASSES) for g in range(SAME_GROUPS)}
            for n in SAME_NS}  # fmt: skip


def test_every_repetition_is_reachable_under_same_repetition(same_cases, same_bend) -> None:
    assert _reached(_drawn_repetition) == {n: set(range(n)) for n in SAME_NS}
    for n in SAME_NS:  # and the live dataset serves each of them as its input
        served = {
            row[0]
            for (call, _), row in zip(same_cases, same_bend, strict=True)
            if call.startswith(f"M.served_same({n}n,")
        }
        assert served == set(map(str, range(n))), (n, served)


def test_planted_unreachable_repetition_is_caught() -> None:
    """A draw that never names the last repetition leaves it unreachable."""

    def short(n: int, pass_index: int, idx: int) -> int:
        return _drawn_repetition(max(n - 1, 1), pass_index, idx)

    assert _reached(short) != {n: set(range(n)) for n in SAME_NS}


def _zeroed_target(subject) -> None:
    subject["target"] = type(subject["target"])(tensor=subject["target"].data * 0)


_SAME_MUTANTS = {
    "same_repetition_target_is_not_the_input": {"edit": _zeroed_target},
    "same_repetition_input_not_drawn": {"kwargs": _other_seed},
}


@pytest.mark.parametrize("name", sorted(_SAME_MUTANTS))
def test_planted_same_repetition_mutation_is_caught(name, same_bend, tmp_path) -> None:
    rows = [py for _, py in _same_cases(tmp_path, _mutant(**_SAME_MUTANTS[name]))]
    assert rows != same_bend
