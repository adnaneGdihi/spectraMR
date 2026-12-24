"""Planted read plans for ``director_build.stamp_read_plan`` on real M4Raw-like files: a shuffled
pass over column-chunked gzip ``kspace`` with the cache off is refused by name; the same with the
default budget, with one chunk per slice, or in sequential order is stamped and accepted."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.utils import h5_fixture as h5fx

pytest.importorskip("spectramr_io")
plane_m4raw = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

from spectramr.config.schemas.data import CachingPolicy  # noqa: E402
from spectramr.data.h5_kspace_layout import rechunk_split  # noqa: E402
from spectramr.data.plane.director_build import stamp_read_plan, train_shuffled  # noqa: E402
from spectramr.data.plane_spec.errors import PlaneRefused  # noqa: E402

S, C, H, W = 6, 2, 8, 8


@dataclass(frozen=True)
class _Provenance:
    plane: Any = None


@dataclass(frozen=True)
class _Data:
    caching: CachingPolicy


def _write(path: Path, seed: int) -> None:
    g = np.random.default_rng(seed)
    k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
        np.complex64
    )
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=k, chunks=(S, C, H, 1), compression="gzip",
                         compression_opts=4)  # fmt: skip


@pytest.fixture
def column(tmp_path) -> Path:
    root = tmp_path / "column"
    root.mkdir()
    for r in (1, 2, 3):
        _write(root / f"1001_T1{r:02d}.h5", r)
    return root


def _dataset(root: Path):
    files = sorted(root.glob("*.h5"))
    return plane_m4raw.M4RawRepetitionDataset(files, single_contrast=True, slice_level_records=True)


def _stamp(dataset, shuffled: bool, caching: CachingPolicy) -> dict:
    got = stamp_read_plan(_Provenance(), _Data(caching), {"train": (dataset, shuffled)})
    return got.plane["read_plan"]


def test_a_shuffled_column_chunked_pass_with_the_cache_off_is_refused(column):
    with pytest.raises(PlaneRefused) as err:
        _stamp(_dataset(column), True, CachingPolicy(strategy="none"))
    text = str(err.value)
    for want in ("loader", "shuffled_read", "max_over_read_factor", f"{S:.1f}x",
                 f"chunks [{S}, {C}, {H}, 1]", "Rechunk", "ram_budget_mb"):  # fmt: skip
        assert want in text, (want, text)


def test_the_default_budget_holds_the_working_set_and_is_stamped(column):
    stamp = _stamp(_dataset(column), True, CachingPolicy())
    assert stamp["budget_bytes"] == 512 << 20 and stamp["max_over_read_factor"] == 2.0
    train = stamp["train"]
    assert (train["items"], train["items_with_layout"]) == (S, S)
    # A column chunk spans every slice, so a slice read decodes S times what it uses.
    assert train["over_read_factor"] == pytest.approx(S)
    assert train["working_set_bytes"] == 3 * S * C * H * W * 8
    assert train["worst"]["chunks"] == [S, C, H, 1]


def test_one_chunk_per_slice_is_accepted_with_the_cache_off(column, tmp_path):
    rechunk_split(column, tmp_path / "slice", filters="source")
    stamp = _stamp(_dataset(tmp_path / "slice"), True, CachingPolicy(strategy="none"))
    assert stamp["train"]["over_read_factor"] == pytest.approx(1.0)
    assert stamp["train"]["working_set_bytes"] == 0


def test_a_sequential_pass_is_accepted_with_the_cache_off(column):
    stamp = _stamp(_dataset(column), False, CachingPolicy(strategy="none"))
    assert stamp["train"]["shuffled"] is False


def test_a_raised_threshold_accepts_and_a_dataset_without_an_index_is_stamped(column):
    caching = CachingPolicy(strategy="none", max_over_read_factor=float(S))
    assert _stamp(_dataset(column), True, caching)["train"]["over_read_factor"] == S
    assert _stamp(object(), True, caching)["train"] == {"shuffled": True, "indexed": False}


def test_the_queue_route_reads_its_subject_shuffle():
    @dataclass
    class _Q:
        shuffle_subjects_train: bool

    @dataclass
    class _R:
        shuffle: bool
        queue_config: Any = None

    assert train_shuffled("queue", _R(False, _Q(True))) is True
    assert train_shuffled("plain", _R(False, _Q(True))) is False
