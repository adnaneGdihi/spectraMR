"""Parity of the plane ``PngPairedDataset`` with its owner (Pillow path): per item the same keys in
order, image classes, dtypes, shapes, bytes and affines (bitwise) for grey, 16-bit, RGB, RGBA and
palette PNGs in every precision mode, with and without a lesion; the loader's thread count changes
nothing."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.utils.pil_oracle import Image

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.png_paired", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.png_paired_dataset")


def _png(path, kind: str, seed: int) -> None:
    g = np.random.default_rng(seed)
    if kind == "I;16":
        Image.fromarray(g.integers(0, 65535, (7, 9), dtype=np.uint16)).save(path)
        return
    channels = {"L": 1, "RGB": 3, "RGBA": 4, "P": 1}[kind]
    x = g.integers(0, 256, (7, 9, channels), dtype=np.uint8).squeeze(-1 if channels == 1 else ())
    im = Image.fromarray(x)
    (im.convert("P") if kind == "P" else im).save(path)


def _tree(root):
    kinds = ["L", "I;16", "RGB", "RGBA", "P"]
    for d in ("A_LRSI", "A_HRSI", "Lesion_map"):
        (root / d).mkdir()
    for n, kind in enumerate(kinds):
        _png(root / "A_LRSI" / f"s{n}.png", kind, n)
        _png(root / "A_HRSI" / f"s{n}.png", kinds[-1 - n], 10 + n)
        if n % 2:
            _png(root / "Lesion_map" / f"s{n}.png", "L", 20 + n)
    _png(root / "A_LRSI" / "only_lr.png", "L", 99)
    return owner_mod.build_png_paired_index(root, lesion_dir="Lesion_map")


@pytest.mark.differential
@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
def test_items_match_the_owner(tmp_path, mode, monkeypatch):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        index = _tree(tmp_path)
        want, got = owner_mod.PngPairedDataset(index), plane_mod.PngPairedDataset(index)
        assert got.split_records() == want.split_records() and len(got) == len(want) == 5
        assert len(got.dry_iter()) == 5
        for i in range(len(want)):
            assert_same_item(got[i], want[i], exact=True)
    finally:
        configure_precision(PrecisionPlan())


@pytest.mark.differential
def test_a_missing_file_raises(tmp_path):
    index = _tree(tmp_path)
    (tmp_path / "A_HRSI" / "s0.png").unlink()
    with pytest.raises(OSError):
        plane_mod.PngPairedDataset(index)[0]


@pytest.mark.differential
def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.PngPairedDataset(_tree(tmp_path))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


@pytest.mark.differential
def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.PngPairedDataset(_tree(tmp_path)))
