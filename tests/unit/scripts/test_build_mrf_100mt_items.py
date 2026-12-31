"""The measured fingerprint item: the reference comes from the finest dictionary, matched here."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index
from tests.unit.data._series_items import load

build = load("build_mrf_100mt_items")


def _complex(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def test_the_best_atom_is_found_across_chunks_whatever_its_norm(monkeypatch) -> None:
    monkeypatch.setattr(build, "CHUNK", 7)
    rng = np.random.default_rng(0)
    atoms = _complex(rng, (40, 18)) * rng.uniform(0.1, 9, (40, 1)).astype(np.float32)
    at = np.array([3, 39, 14])
    assert (build.best_atoms(atoms, atoms[at] * np.exp(1.2j)) == at).all()


def test_an_item_holds_the_authors_dictionary_and_the_finest_ones_match(tmp_path) -> None:
    rng, source = np.random.default_rng(0), tmp_path / "source"
    books = {}
    for name, count in (("1.423 M Dictionary", 20), ("35.215 M Dictionary", 60)):
        folder = source / name / name
        folder.mkdir(parents=True)
        atoms, table = _complex(rng, (count, 18)), rng.random((count, 4)).astype(np.float32)
        np.save(folder / "fingerprintDataNormed.npy", atoms)
        np.save(folder / "parameterTable.npy", table)
        books[count] = atoms, table
    folder = source / "image data" / "image data"
    folder.mkdir(parents=True)
    truth = rng.integers(0, 60, (5, 6, 6))
    norms = np.ones((5, 6, 6))
    norms[:, :2] = 0.01
    np.save(folder / "normalizedImageData.npy", books[60][0][truth])
    np.save(folder / "imageDataNorms.npy", norms)

    out = ["--out", str(tmp_path / "x"), "--manifest", str(tmp_path / "x.json")]
    build.main(["--source", str(source), "--slices", "1", "3", *out])
    (record,) = build_solver_items_index(tmp_path / "x.json")
    item, files = record["solver_item"], record["item_paths"]
    assert not item.simulated and np.load(record["primary_path"]).shape == (2, 18, 6, 6)
    assert np.array_equal(np.load(files["arrays/dictionary"]), books[20][0])
    want = books[60][1][truth[[1, 3]]][:, 2:]
    assert np.allclose(np.load(files["references/t2"])[:, 2:], want[..., 1])
    assert np.allclose(np.load(files["references/b1"])[:, 2:], want[..., 3])
    assert np.array_equal(np.load(files["valid"]) != 0, norms[[1, 3]] == 1)


def test_planted_a_missing_dictionary_is_named(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="imageDataNorms"):
        build.build_item(tmp_path, tmp_path / "x", [0])
