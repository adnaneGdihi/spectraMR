"""``datasets`` digests of the plane's ``M4RawRepetitionDataset`` over synthetic repetition groups.

The single-contrast route is pinned under a shift store and under estimation, per group and per
slice entry, with and without the RSS combine; the cross-contrast route in each of its three
source layouts. A digest holds the index, the provenance counts, the split records and every item,
in every precision mode for the base options and in single precision for option sets that reach
the target arithmetic, the extras and a drawn input. Until these, M4Raw was pinned only by parity
tests against the Python owner."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tests.unit.data.plane._golden_common import attempt, view
from tests.unit.data.plane._golden_ds_common import MODES, item_view, precision, read_all
from tests.utils import h5_fixture as h5fx

S, C, H, W = 4, 3, 8, 6
SINGLE = {("1001", "T1"): 3, ("1001", "FLAIR"): 2, ("1002", "T2"): 3}
#: 1001 pairs T1 with FLAIR and T2 (one source, two targets); 1003 has no T1 and forms no pair.
CROSS = {
    ("1001", "T1"): 3,
    ("1001", "T2"): 3,
    ("1001", "FLAIR"): 2,
    ("1002", "T1"): 2,
    ("1002", "T2"): 3,
    ("1003", "T2"): 2,
}
SHIFTS = [(0.0, 0.0), (0.4, -0.7), (1.25, 0.3)]
DRAW_ROOT = 11
REG = {"nex_registration": "translation"}
PAM = {"target_mode": "phase_aligned_mean"}
LOO = {"target_mode": "rep_pair", "nex_target_exclude_input": True}
#: Single-route option sets read in single precision: (options, read under a draw scope).
SINGLE_EXTRAS = [
    ({**PAM, "emit_alternate_input": True}, False),
    ({"emit_heldout_repetitions": True}, False),
    ({**LOO, "emit_target_alt": True}, False),
    ({**PAM, "input_repetition": "random", "emit_alternate_input": True}, True),
    ({**LOO, "n2n_pairing": "random_pair", "pair_seed": 5}, True),
]


def _write(path: Path, seed: int, real: bool) -> Path:
    g = np.random.default_rng(seed)
    k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
        np.complex64
    )
    with h5fx.File(path, "w") as f:
        f["kspace"] = np.stack([k.real, k.imag], -1) if real else k
    return path


def _files(root: str, groups: dict, seed: int) -> list[Path]:
    """One file per repetition, ``<patient>_<contrast><rr>.h5``; the fourth is stored re/im last."""
    out = []
    for (patient, contrast), reps in groups.items():
        for r in range(1, reps + 1):
            seed += 1
            real = len(out) == 3
            out.append(_write(Path(root) / f"{patient}_{contrast}{r:02d}.h5", seed, real))
    return out


def _shift_store(root: str, files: list[Path]) -> str:
    """A shift store written by the store's own writer, one entry per group of two or more."""
    from spectramr.data.m4raw.nex_shift_store import shift_key, write_shift_groups

    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(f.stem[:-2], []).append(f)
    store = str(Path(root) / "shifts")
    write_shift_groups(
        store, {shift_key(g): SHIFTS[: len(g)] for g in groups.values() if len(g) > 1}
    )
    return store


def _records(ds, root: str) -> list:
    """The index, the provenance counts and the dry-run file ids, the root cut out."""
    ids = [s["file_id"] for s in ds.dry_iter()]
    return [view(repr(x), root) for x in (ds.index, ds.provenance_counts(), ids)]


def _drawn(ds, root: str) -> list:
    """Every item read under a draw scope, in two passes."""
    from spectramr.data.plane.draws import draw_scope

    out = []
    for p in (0, 1):
        for i in range(len(ds)):
            with draw_scope(i, pass_index=p, seed=DRAW_ROOT):
                out.append(item_view(ds[i], root))
    return out


def _read(files: list[Path], root: str, kw: dict, drawn: bool = False) -> list:
    from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset

    def run() -> list:
        ds = M4RawRepetitionDataset(files, **kw)
        return [_records(ds, root), _drawn(ds, root) if drawn else read_all(ds, root)]

    return attempt(run)


def _single(store: bool, sliced: bool, coil: str):
    def run() -> list:
        with tempfile.TemporaryDirectory() as root:
            files = _files(root, SINGLE, 0)
            kw = {"single_contrast": True, "coil_processing_mode": coil, **REG}
            kw |= {"slice_level_records": sliced}
            if store:
                kw["nex_shift_root"] = _shift_store(root, files)
            outs = []
            for mode in MODES:
                with precision(mode):
                    outs.append(_read(files, root, kw))
            for extra, drawn in SINGLE_EXTRAS:
                outs.append(_read(files, root, {**kw, **extra}, drawn))
            return outs

    return run


def _cross(layout: str):
    def run() -> list:
        with tempfile.TemporaryDirectory() as root:
            files = _files(root, CROSS, 100)
            store = _shift_store(root, files)
            base = {"single_contrast": False, "source_layout": layout}
            outs = []
            for mode in MODES:
                with precision(mode):
                    outs.append(_read(files, root, {**base, "coil_processing_mode": "none"}))
            for sliced in (False, True):
                for coil in ("none", "rss"):
                    kw = {**base, "coil_processing_mode": coil, "slice_level_records": sliced}
                    outs.append(_read(files, root, kw))
                    outs.append(_read(files, root, {**kw, **PAM, **REG}))
                    outs.append(_read(files, root, {**kw, **PAM, **REG, "nex_shift_root": store}))
            if layout == "stacked":
                kw = {**base, **PAM, **REG, "coil_processing_mode": "rss"}
                outs.append(_read(files, root, {**kw, "stacked_combine": "per_contrast"}))
            loo = {**base, **PAM, "nex_target_exclude_input": True, "nex_fallback": "all_reps"}
            outs.append(_read(files, root, {**loo, "coil_processing_mode": "none"}))
            return outs

    return run


CASES = {
    f"m4raw_single_{'store' if store else 'estimate'}_{'slice' if sliced else 'group'}_{coil}": (
        _single(store, sliced, coil)
    )
    for store in (True, False)
    for sliced in (False, True)
    for coil in ("rss", "none")
}
CASES.update(
    {f"m4raw_cross_{layout}": _cross(layout) for layout in ("stacked", "separate", "target_only")}
)
