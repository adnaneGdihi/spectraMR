"""Which collation strategy may stack which ``dataset_type``.

One table and one check, read by config load (``validate_collation_consistency``) and by the
loader build (``CollationStrategySelector``), so a pairing load accepts is one the build accepts.
It lives in ``config/`` because ``config/`` may not import ``data/``.
"""

from __future__ import annotations

__all__ = [
    "ANY_DATASET_TYPE",
    "COLLATION_COMPATIBILITY",
    "refuse_incompatible_collation",
    "strategies_accepting",
]

#: A strategy whose set holds this accepts every dataset_type by construction.
ANY_DATASET_TYPE = "*"

#: Collation strategy -> the dataset types it may stack.
COLLATION_COMPATIBILITY: dict[str, set[str]] = {
    "image": {
        "kspace",
        "kspace_cold_diffusion",
        "image",
        "nifti",
        "nifti_paired",
        "contrast_aware_paired",
        "npy_slice",
        "fastmri",
        "m4raw",
        "dicom",
        "synthetic",
        "bart_kspace",
        "ismrmrd_kspace",
        "bids_paired",
        "png_paired",
        "field_ref",
        "oracle_bssfp",
        "mrixfields",
        "quantitative",
        "cine",
        "pde_synthetic",
        "preprocessed",
    },
    "slab": {"nifti", "kspace", "image", "nifti_paired"},  # 3D data only
    "flow": {"flow_synthetic", "noncartesian_samples", "solver_items", "scanner_twin"},
    "graph": {"graph", "graph_mri"},
    "sequence": {"sequence"},
    "physics": {"kspace", "fastmri", "m4raw"},  # Non-Cartesian physics
    "robust": {ANY_DATASET_TYPE},
}


def _accepts(strategy: str, dataset_type: str) -> bool:
    valid = COLLATION_COMPATIBILITY[strategy]
    return dataset_type in valid or ANY_DATASET_TYPE in valid


def strategies_accepting(dataset_type: str) -> list[str]:
    """Every strategy that may stack ``dataset_type``, sorted."""
    return sorted(s for s in COLLATION_COMPATIBILITY if _accepts(s, dataset_type))


def refuse_incompatible_collation(strategy: str, dataset_type: str) -> None:
    """Raise unless ``strategy`` is known and may stack ``dataset_type``.

    A wrong pairing does not fail loudly downstream: it stacks samples the wrong way and
    surfaces as a model error far from the cause.

    Raises:
        ValueError: ``strategy`` is unknown, or is incompatible with ``dataset_type``.
    """
    if strategy not in COLLATION_COMPATIBILITY:
        raise ValueError(
            f"Unknown collation strategy: '{strategy}'. "
            f"Valid strategies: {sorted(COLLATION_COMPATIBILITY)}"
        )
    if not _accepts(strategy, dataset_type):
        raise ValueError(
            f"Collation strategy '{strategy}' is not compatible with dataset_type "
            f"'{dataset_type}'. Strategies that accept it: {strategies_accepting(dataset_type)}. "
            "A wrong pairing stacks samples the wrong way and surfaces as a model error far "
            "from the cause."
        )
