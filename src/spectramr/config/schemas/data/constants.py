"""Dataset-type constants and their legacy alias table."""

#: The dataset types a config may declare, and the ONLY list any consumer may
#: use to describe them; a restated copy elsewhere drifts from it.
#:
#: There is no ``graph_mri`` type: the graph paradigm is served by any
#: dataset_type plus ``data.processing.transforms: [{name: graph_encoding}]``.
#: Add one only together with a ``DatasetInstantiator`` branch that builds it.
CANONICAL_DATASET_TYPES: tuple[str, ...] = (
    "kspace",
    "m4raw",
    "nifti",
    "nifti_paired",
    "contrast_aware_paired",
    "npy_slice",
    "image",
    "dicom",
    "synthetic",
    "preprocessed",
    "pde_synthetic",
    "quantitative",
    "cine",
    "bart_kspace",
    "bids_paired",
    "png_paired",
    "field_ref",
    "ismrmrd_kspace",
    "oracle_bssfp",
    "mrixfields",
    "fmri",
    "m4raw_triplet",
    "flow_synthetic",
    "noncartesian_samples",
    "solver_items",
    "scanner_twin",
)


#: DICOM files and folders; the records say which volumes, and which of them are pairs.
DICOM_DATASET_TYPE = "dicom"

#: Dataset types served by the paired manifest route (``ManifestLoader.load_index``): the one
#: set the loader, the pipeline director and the health checks test against.
PAIRED_NIFTI_DATASET_TYPES: frozenset[str] = frozenset({"nifti_paired", "contrast_aware_paired"})


#: ``data.dataset_type`` values served from the M4Raw scans the committed noise covariance
#: (``infrastructure.physics.m4raw_noise``) was measured on; that module reads this set.
M4RAW_DATASET_TYPES: frozenset[str] = frozenset({"m4raw", "m4raw_multicoil", "m4raw_triplet"})


#: Legacy spellings folded to a canonical type BEFORE dispatch. Because the fold
#: happens in the validator, a downstream ``if dataset_type == "<alias>"`` branch
#: is unreachable.
DATASET_TYPE_ALIASES: dict[str, str] = {
    "fastmri_kspace": "kspace",
    "fastmri_knee": "kspace",
    "fastmri_brain": "kspace",
    "m4raw_multicoil": "m4raw",
    "volume_h5": "kspace",
    "3d_volumetric": "nifti",
    "3d": "nifti",
    "image_folder": "image",
    "2d": "image",
    "folder": "image",
    "paired_slices": "npy_slice",
    "slice_paired": "npy_slice",
    "npy_paired": "npy_slice",
    "dicom_series": "dicom",
    "paired_nifti": "nifti_paired",
    "paired_mri": "nifti_paired",
}


def is_paired_nifti_dataset_type(dataset_type: str) -> bool:
    """Whether ``dataset_type`` (an alias spelling included) is served by the paired NIfTI crawl."""
    return DATASET_TYPE_ALIASES.get(dataset_type, dataset_type) in PAIRED_NIFTI_DATASET_TYPES
