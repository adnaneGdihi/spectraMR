"""Which file types an arm takes at inference, and the direction in which its outputs are written."""

from __future__ import annotations

import numpy as np
import pytest
from spectramr_io.testing import bruker

from spectramr.data.readers import read
from tests.unit.data.builders import _dicom_study as made
from tests.unit.data.builders._orientations import as_nifti
from tests.unit.pipelines._scan_arms import arm, infer
from tests.utils import nifti_fixture as nii

TURN = "processing: {transforms: [{name: canonical_orientation}]}\n"
DICOM_ARM, NIFTI_ARM = "dataset_type: dicom\n", "dataset_type: nifti_paired\n"
PATCH = (made.COLUMNS, made.ROWS, 1)


@pytest.fixture
def scan(tmp_path):
    folder = made.series(tmp_path / "sub0" / "T1", 1, EchoTime=20.0)
    files = {k: as_nifti(folder, tmp_path / "n" / f"{k}.nii.gz", k) for k in ("dcm2niix", "ras")}
    return {"dicom": folder, **files}


def _run(tmp_path, data, source, output="{format: nifti}", patch=PATCH):
    """The slices the model saw, and the written file."""
    seen = []
    config = arm(tmp_path, data, output, patch=patch)
    result = infer(
        config, [source], tmp_path / f"out{len(list(tmp_path.iterdir()))}",
        predict=lambda x, b: seen.append(x.cpu().numpy()) or 2.0 * x,
    )  # fmt: skip
    return np.concatenate(seen), result


def test_an_arm_takes_the_file_type_it_was_trained_on_as_it_is(tmp_path, scan):
    seen, result = _run(tmp_path, NIFTI_ARM, scan["ras"])
    want = nii.load(str(scan["ras"])).get_fdata()
    np.testing.assert_allclose(np.squeeze(seen).transpose(1, 2, 0), want, rtol=1e-5)
    assert result["canonical_orientation"] is False


@pytest.mark.parametrize("arm_type", [DICOM_ARM, NIFTI_ARM])
def test_an_arm_that_turns_its_images_takes_every_kind_and_writes_it_as_it_came(
    tmp_path, scan, arm_type
):
    runs = {kind: _run(tmp_path, arm_type + TURN, source) for kind, source in scan.items()}
    seen = [slices for slices, _ in runs.values()]
    np.testing.assert_array_equal(seen[0], seen[1])
    np.testing.assert_array_equal(seen[0], seen[2])
    for kind in ("dcm2niix", "ras"):
        given, out = nii.load(str(scan[kind])), nii.load(runs[kind][1]["outputs"][0])
        np.testing.assert_allclose(np.squeeze(out.get_fdata()), 2 * given.get_fdata(), rtol=1e-5)
        np.testing.assert_allclose(out.affine, given.affine, atol=1e-5)
        assert runs[kind][1]["canonical_orientation"] is True
    series = _run(tmp_path, arm_type + TURN, scan["dicom"], "{format: dicom}")[1]
    given, out = read(scan["dicom"]), read(series["outputs"][0])
    np.testing.assert_allclose(out.array, 2 * given.array, atol=0.3)
    np.testing.assert_allclose(out.attrs["affine"], given.attrs["affine"], atol=1e-5)  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize(
    ("arm_type", "kind", "trained"), [(NIFTI_ARM, "dicom", "NIfTI"), (DICOM_ARM, "ras", "DICOM")]
)
def test_an_arm_that_does_not_refuses_the_other_file_type_by_name(
    tmp_path, scan, arm_type, kind, trained
):
    with pytest.raises(ValueError, match=rf"directions of {trained} files.*canonical_orientation"):
        _run(tmp_path, arm_type, scan[kind])
    assert not list(tmp_path.rglob("imported_inputs"))


def test_two_file_types_in_one_run_are_refused(tmp_path, scan):
    config = arm(tmp_path, NIFTI_ARM + TURN, "{format: nifti}", patch=PATCH)
    with pytest.raises(ValueError, match="one run reads one of the two"):
        infer(config, [scan["dicom"], scan["ras"]], tmp_path / "out")


def test_an_image_of_another_scanner_is_not_dicom(tmp_path):
    source = bruker.write_2dseq(tmp_path / "5", np.zeros((10, 8, 1), np.int16))
    with pytest.raises(ValueError, match=r"is not DICOM.*canonical_orientation"):
        _run(tmp_path, DICOM_ARM, source)


def test_a_turned_volume_is_compared_with_its_own_turned_size(tmp_path):
    # Its rows run closest to the first axis, so the turn exchanges them with the columns.
    folder = made.series(tmp_path / "sub0" / "T1", 1, oblique=True)
    turned = (made.ROWS, made.COLUMNS, 1)
    _, result = _run(tmp_path, DICOM_ARM + TURN, folder, "{format: dicom}", turned)
    out, given = read(result["outputs"][0]), read(folder)
    np.testing.assert_allclose(out.attrs["affine"], given.attrs["affine"], atol=1e-5)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(out.array, 2 * given.array, atol=0.3)


@pytest.mark.parametrize("output", ["{format: nifti}", "{format: dicom}"])
def test_a_step_that_leaves_the_scans_grid_has_no_placed_output(tmp_path, scan, output):
    step = (
        "processing: {transforms: [{name: normalise_to_template, kwargs: {template: t.nii.gz}}]}\n"
    )
    with pytest.raises(ValueError, match=r"normalise_to_template.*another grid.*write h5 or npy"):
        _run(tmp_path, NIFTI_ARM + step, scan["ras"], output)
