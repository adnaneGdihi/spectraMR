"""The plane M4Raw dataset remembers each group's estimated shifts for its life: items read from one
dataset forward, reversed and by four Python threads at once equal, bit for bit, items read from a
fresh dataset each (an empty memo), on both routes; and items do not depend on the library thread
count."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.unit.data.plane.datasets.test_m4raw import GROUPS, _write, assert_same_item

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

KW = {
    "single_contrast": True,
    "coil_processing_mode": "none",
    "nex_registration": "translation",
}


@pytest.fixture
def files(tmp_path) -> list[Path]:
    out, seed = [], 0
    for (patient, contrast), reps in GROUPS.items():
        for r in range(1, reps + 1):
            seed += 1
            out.append(_write(tmp_path / f"{patient}_{contrast}{r:02d}.h5", seed))
    return out


@pytest.mark.parametrize("target", ["complex_mean", "phase_aligned_mean"])
@pytest.mark.parametrize("sliced", [False, True])
def test_items_from_one_dataset_equal_items_from_a_fresh_one(files, sliced, target):
    kw = dict(KW, slice_level_records=sliced, target_mode=target)
    n = len(plane_mod.M4RawRepetitionDataset(files, **kw))
    fresh = [plane_mod.M4RawRepetitionDataset(files, **kw)[i] for i in range(n)]
    shared = plane_mod.M4RawRepetitionDataset(files, **kw)
    for i in range(n):
        assert_same_item(shared[i], fresh[i], exact=True)
    shared = plane_mod.M4RawRepetitionDataset(files, **kw)
    for i in reversed(range(n)):
        assert_same_item(shared[i], fresh[i], exact=True)
    shared = plane_mod.M4RawRepetitionDataset(files, **kw)
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(shared.__getitem__, range(n)))
    for g, w in zip(got, fresh, strict=True):
        assert_same_item(g, w, exact=True)


_CHILD = """
import hashlib, sys
from pathlib import Path
from spectramr.data.plane.datasets import m4raw
d = m4raw.M4RawRepetitionDataset([Path(p) for p in sys.argv[2:]], single_contrast=True, coil_processing_mode="none",
                                 nex_registration="translation", slice_level_records=sys.argv[1] == "1")
h = hashlib.blake2b()
for i in range(len(d)):
    for k, v in d[i].items():
        if hasattr(v, "affine"):
            h.update(k.encode()); h.update(v.data.numpy().tobytes())
print(h.hexdigest())
"""


def _child(files, sliced: bool, threads: int) -> str:
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    args = [sys.executable, "-c", _CHILD, "1" if sliced else "0", *map(str, files)]
    r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout.strip()


@pytest.mark.parametrize("sliced", [False, True])
def test_items_do_not_depend_on_the_library_thread_count(files, sliced):
    assert _child(files, sliced, 1) == _child(files, sliced, 4)
