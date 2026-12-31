from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.data.plane.datasets._scanned_labels import LABEL_SOURCES
from tests.unit.data.plane.datasets._scanned_helpers import phantom


def test_clustering_finds_the_three_brain_tissues_and_the_scalp() -> None:
    choice = SimpleNamespace(order=["csf", "cortical_grey", "white_matter"])
    labeller = LABEL_SOURCES["clustering"](choice)
    n = 192
    images = torch.from_numpy(np.stack([phantom(n)] * 3))
    labels = labeller.labels("x.h5", "a", 0, images)
    at = lambda y, x: labeller.names[int(labels[1, y, x])]  # noqa: E731
    column = lambda u: round((u + 1) * (n - 1) / 2)  # noqa: E731
    assert at(0, 0) == "background"
    assert at(column(0.3), column(1 / 24)) == "white_matter"
    assert at(column(0.3), column(3 / 24)) == "cortical_grey"
    assert at(column(0.0), column(0.2)) == "csf"
    assert at(column(0.0), column(-0.83)) in ("fat", "muscle")


def test_label_files_refuse_a_value_without_a_name(tmp_path) -> None:
    nib = pytest.importorskip("nibabel")
    volume = np.zeros((8, 8, 3), np.uint8)
    volume[2:6, 2:6] = 1
    nib.save(nib.Nifti1Image(volume, np.eye(4)), tmp_path / "a.nii")
    images = torch.zeros(2, 8, 8)
    pattern = str(tmp_path / "{subject_id}.nii")
    labeller = LABEL_SOURCES["files"](SimpleNamespace(pattern=pattern, names=["background", "csf"]))
    out = labeller.labels("x.h5", "a", 1, images)
    assert out.shape == (2, 8, 8) and out.dtype == torch.uint8 and int(out.sum()) == 32
    alone = LABEL_SOURCES["files"](SimpleNamespace(pattern=pattern, names=["background"]))
    with pytest.raises(ValueError, match="without a name"):
        alone.labels("x.h5", "a", 1, images)


def test_an_unregistered_model_is_refused(tmp_path) -> None:
    choice = SimpleNamespace(
        names=["background"], model_type="no_such_model", checkpoint=str(tmp_path / "m.pt"),
        sha256="0" * 64, training_people=[],
    )  # fmt: skip
    with pytest.raises(Exception, match="no_such_model"):
        LABEL_SOURCES["model"](choice)
