"""Q8: the bundle declaration (green) and the subject-disjointness plant (strict xfail)."""

from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.exports.bench.bundle import BenchBundle, write_bundle
from spectramr.exports.complex_io import ExportIOContract, TensorSpec

pytestmark = pytest.mark.unit

_CONTRACT = ExportIOContract(
    inputs=(TensorSpec("kspace", "complex64", (1, 1, 8, 8)),),
    outputs=(TensorSpec("image", "complex64", (1, 1, 8, 8)),),
)


def test_the_bundle_names_four_files_under_its_root(tmp_path: Path) -> None:
    bundle = BenchBundle(root=tmp_path, n_slices=3)
    names = {bundle.model_path, bundle.slices_path, bundle.reference_path, bundle.sites_path}
    assert len(names) == 4
    assert all(p.parent == tmp_path for p in names)


def test_a_test_slice_from_a_calibration_subject_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SplitLeakError):
        write_bundle(
            nn.Identity(),
            _CONTRACT,
            2,
            tmp_path,
            calibration_subjects={"sub-01", "sub-02"},
            slice_subjects=["sub-02", "sub-03"],
        )


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 Q8")
def test_the_bundle_holds_n_slices_and_their_fp32_reference(tmp_path: Path) -> None:
    bundle = write_bundle(
        nn.Identity(),
        _CONTRACT,
        2,
        tmp_path,
        calibration_subjects={"sub-01"},
        slice_subjects=["sub-02", "sub-03"],
    )
    assert torch.load(bundle.slices_path).shape[0] == 2
    assert torch.load(bundle.reference_path).shape[0] == 2
