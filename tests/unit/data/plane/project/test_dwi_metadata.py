"""``LoadDWIMetadata`` on the plane: the wrapper around ``data/scan_sidecars.py`` attaches the
``.bval``/``.bvec`` siblings of a recorded source path, and strict and lenient modes differ in
what a missing or inconsistent sidecar does. The parsers are pinned by
``tests/unit/data/transforms/test_dwi_metadata.py``."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data import scan_sidecars
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T


def _subject(path: Path):
    return build(T, {"input": ("scalar", torch.zeros(1, 2, 2, 1)), "source_path": str(path)})


def _write_sidecars(tmp_path: Path, bvals: str, bvec_rows: list[str]) -> Path:
    (tmp_path / "s.bval").write_text(bvals)
    (tmp_path / "s.bvec").write_text("\n".join(bvec_rows) + "\n")
    return tmp_path / "s.nii.gz"


def test_the_transform_resolves_a_file_that_does_not_exist_through_source_path(tmp_path) -> None:
    image = _write_sidecars(tmp_path, "0 1000", ["0 1", "0 0", "0 0"])
    out = P.LoadDWIMetadata(strict=True)(_subject(image))
    assert out["n_directions"] == 2
    assert out["b_values"].dtype == torch.float32 and tuple(out["b_vectors"].shape) == (2, 3)


def test_lenient_length_mismatch_warns_and_attaches_nothing(tmp_path, caplog) -> None:
    image = _write_sidecars(tmp_path, "0 1000 2000", ["0 1", "0 0", "0 0"])
    with caplog.at_level(logging.WARNING, logger=scan_sidecars.logger.name):
        out = P.LoadDWIMetadata(strict=False)(_subject(image))
    assert "b_values" not in out and "n_directions" not in out
    assert "3 b-values but 2 bvecs" in caplog.text


def test_strict_names_both_missing_sidecars(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match=r"missing \['bval', 'bvec'\]"):
        P.LoadDWIMetadata(strict=True)(_subject(tmp_path / "none.nii.gz"))
