from spectramr.config.schemas.data.constants import is_paired_nifti_dataset_type


def test_paired_alias_is_recognised_as_a_paired_nifti_route() -> None:
    assert is_paired_nifti_dataset_type("paired_mri")
    assert is_paired_nifti_dataset_type("paired_nifti")
    assert not is_paired_nifti_dataset_type("nifti")
