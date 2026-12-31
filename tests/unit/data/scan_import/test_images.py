"""The volumes of Bruker and Philips image files, voxel for voxel and in the right place."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from spectramr_io.testing import bruker

from spectramr.data.scan_import.images import IMAGE_READERS, chosen

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _at(affine: np.ndarray, index) -> np.ndarray:
    return affine @ np.array([*index, 1.0])


def test_a_pattern_that_matches_nothing_is_refused():
    assert chosen(["b0", "b1000_1", "b1000_2"], ["b1000*"], Path("x")) == ["b1000_1", "b1000_2"]
    with pytest.raises(ValueError, match=r"no volume \['b2000'\]; it holds: b0"):
        chosen(["b0"], ["b0", "b2000"], Path("x"))


def test_a_2dseq_of_two_echoes_is_two_volumes(tmp_path):
    data = np.random.default_rng(0).integers(0, 250, (4, 5, 6))
    position = np.array([-10.0, 4.0, 2.0]) + np.outer(np.repeat(np.arange(3), 2), [0, 0, 1.5])
    visu = {
        "VisuCoreExtent": [36.0, 25.0],
        "VisuCoreFrameThickness": [1.5],
        "VisuCoreOrientation": np.tile(np.eye(3).reshape(-1), (6, 1)),
        "VisuCorePosition": position,
        "VisuFGOrderDescDim": 2,
        "VisuFGOrderDesc": bruker.Raw("( 2 )\n(2, <FG_ECHO>, <>, 0, 1) (3, <FG_SLICE>, <>, 1, 2)"),
    }
    path = bruker.write_2dseq(tmp_path / "5", data, visu=visu)
    first, second = IMAGE_READERS["bruker_2dseq"](path, "all")
    assert (first.name, second.name) == ("echo0", "echo1")
    np.testing.assert_array_equal(first.array, data[..., 0::2])
    np.testing.assert_array_equal(second.array, data[..., 1::2])
    np.testing.assert_allclose(_at(first.affine, (0, 0, 2)), [10.0, -4.0, 5.0, 1.0])


def test_a_2dseq_without_a_position_is_refused(tmp_path):
    path = bruker.write_2dseq(tmp_path / "5", np.zeros((4, 5, 1)))
    with pytest.raises(ValueError, match="no single orientation"):
        list(IMAGE_READERS["bruker_2dseq"](path, "single"))


def test_a_philips_par_rec_equals_nibabel():
    parrec = pytest.importorskip("nibabel.parrec")
    path = Path(parrec.__file__).parent / "tests" / "data" / "phantom_EPI_asc_CLEAR_2_1.PAR"
    if not path.exists():
        pytest.skip("nibabel without its test data")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = parrec.load(str(path))
    volumes = list(IMAGE_READERS["parrec"](path, "all"))
    assert [v.name for v in volumes] == ["repetition1", "repetition2", "repetition3"]
    np.testing.assert_allclose(volumes[1].array, want.get_fdata()[..., 1], rtol=1e-6)
    np.testing.assert_allclose(volumes[1].affine, want.affine, atol=1e-6)
