"""The spatial rank and signal domain(s) each ``data.dataset_type`` provides.

The companions of :mod:`spectramr.data.axis_exposure`, under the same canonical-key contract:
keys are post-validation ``dataset_type`` values, and an absent key is unannotated (skip).
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.data.signal_domain import IMAGE_DOMAIN_COIL_MODES

#: ``dataset_type`` -> the spatial rank it provides. Absent key = unannotated
#: (skip). Only unambiguously-ranked types are listed. ``image`` is omitted
#: because a folder of images can be 2-D slices or 3-D volumes; ``nifti`` is
#: omitted for the same reason, since its manifest can list slices or whole
#: volumes, which this table cannot see; ``kspace`` is
#: omitted because it is a catch-all over several corpora.
DATASET_TYPE_RANKS: dict[str, int] = {
    "npy_slice": 2,
    # M4Raw is a 2-D multi-slice acquisition: every slice is independently 2-D
    # encoded and ``_rss_combine`` runs a per-slice 2-D ``ifft2c`` over (H, W).
    # The leading slice axis is an index, not a 3-D encoding direction.
    "m4raw": 2,
    # The phantom is a 3D Cartesian acquisition served as readout slices of
    # hybrid (x, ky, kz) space; the encoding, and the assembled volume, is 3D.
    "flow_synthetic": 3,
    "noncartesian_samples": 2,
    # ``mrixfields`` is deliberately OMITTED, for the same reason ``nifti`` is: the
    # served rank is decided by a knob this table cannot see. ``MRIxFieldsPairedDataset``
    # takes a ``mrixfields_slice_mode`` — ``central`` / ``all_slices`` serve a 2-D slice,
    # ``volume`` serves the whole ``[C, H, W, D]`` (rank 3). Since the underlying data is
    # a 3-D volume and the mode picks the rank, no single value is honest here; the
    # ``mri_structural`` regime already declares ``spatial_ranks={2, 3}``, so an
    # unannotated mrixfields arm SKIPS the rank check rather than being pinned to one rank.
}


def spatial_rank_for(dataset_type: str | None) -> int | None:
    """Return the spatial rank a ``dataset_type`` provides, or ``None`` if unannotated.

    ``dataset_type`` must be a **post-validation** (canonical) value; an alias
    such as ``"3d"`` is unannotated here by construction.
    """
    if dataset_type is None:
        return None
    return DATASET_TYPE_RANKS.get(dataset_type)


#: ``dataset_type`` -> the signal domain(s) its loader actually materialises. Absent
#: key = unannotated (skip). Values mirror ``spectramr.models.capabilities.Domain`` (bare
#: strings, kept import-free like the tables above).
#:
#: This is the **per-dataset** companion to a regime's ``signal_domains``. A regime
#: declares what its signal *can* be (``mri_structural`` spans
#: ``{image, kspace, complex_image}`` — magnitude arms, complex arms, and raw-k-space
#: recon all live under it). A *dataset* is narrower: mrixfields is magnitude-only MNI
#: images, so it materialises ``{image}`` and nothing else. ``check_workflow_signal_domain``
#: checks a model against the permissive regime set; ``check_workflow_dataset_signal_domain``
#: checks it against THIS set, catching a k-space model pointed at magnitude-only data —
#: a mismatch the regime-level check cannot see because ``kspace`` is a legal structural
#: domain in the abstract.
#:
#: Only annotate a ``dataset_type`` whose loader output domain is unambiguous. Ambiguous /
#: multi-purpose types (``synthetic``, ``preprocessed``, ``pde_synthetic``,
#: ``oracle_bssfp``, ``quantitative``, ``field_ref``) are omitted so the rule never
#: vouches for a domain it cannot guarantee. An absent key is always safe; a wrong one is not.
DATASET_TYPE_SIGNAL_DOMAINS: dict[str, frozenset[str]] = {
    # Magnitude / real-image loaders: they materialise the ``image`` key, never a
    # Fourier or complex representation.
    "image": frozenset({"image"}),
    "nifti": frozenset({"image"}),
    "nifti_paired": frozenset({"image"}),
    "contrast_aware_paired": frozenset({"image"}),
    "dicom": frozenset({"image"}),
    # MRIxFields2026 is magnitude-only [0, 1] MNI images across field strengths — image
    # domain ONLY. NOT ``complex_image`` and NOT ``kspace``: a model declaring an fft /
    # k-space input_domain against this data reads a representation the loader never
    # produces, and there is no honest k-space of a magnitude image.
    "mrixfields": frozenset({"image"}),
    # Raw multi-coil k-space acquisitions: the loader materialises the complex ``kspace``
    # key (real/imag interleaved), which is also a ``complex_image`` after an ifft2c.
    "m4raw": frozenset({"kspace", "complex_image"}),
    "kspace": frozenset({"kspace", "complex_image"}),
    "bart_kspace": frozenset({"kspace", "complex_image"}),
    "ismrmrd_kspace": frozenset({"kspace", "complex_image"}),
    "noncartesian_samples": frozenset({"kspace"}),
    # The extracted phase-cycled stack: real-interleaved complex images, never k-space.
    "oracle_bssfp": frozenset({"complex_image"}),
    # ``npy_slice`` and ``cine`` are deliberately OMITTED. ``npy_slice`` is ambiguous:
    # 7 of its 8 arms carry it as complex data (``coil_processing_mode: rss`` ->
    # 2 real+imag channels), while another is an 8-channel multi-contrast stack — no
    # single domain is honest, and annotating ``{image}`` would also disagree with
    # ``_IMAGE_DOMAIN_DATASET_TYPES`` (where npy_slice is correctly absent, so those rss
    # arms get 2 channels). ``cine`` (``CineMRIDataset``) is magnitude image frames and
    # would be ``{image}``, but it has zero arms and its channel classification is
    # untested, so it stays unannotated (absent = skip) rather than asserted.
}


def _coil_processing_mode(data_cfg: Any) -> str:
    """The arm's derived coil-processing mode, lowered; ``""`` when it carries none."""
    return str(coil_mode_of(data_cfg) or "").strip().lower()


def resolve_signal_domains_for(data_cfg: Any) -> frozenset[str] | None:
    """The domains an arm's data actually materialises.

    The per-*arm* companion to :func:`signal_domains_for`, and the same
    declared-beats-annotated shape as :func:`resolve_axes_for`. A ``dataset_type``
    row states what a corpus generally produces; ``coil_processing_mode``
    overrides it for THIS arm by moving the IFFT inside the dataset's transform
    pipeline.

    Without this, ``check_workflow_dataset_signal_domain`` reported 16 arms
    across 10 model families as "the model cannot read what this dataset
    produces" (#1010) -- every one of which sets ``rss_image`` and is served
    images exactly as its model expects. The arms were right and the check was
    reading a row that no longer described them.
    """
    if _coil_processing_mode(data_cfg) in IMAGE_DOMAIN_COIL_MODES:
        return frozenset({"image"})
    return signal_domains_for(getattr(data_cfg, "dataset_type", None))


def signal_domains_for(dataset_type: str | None) -> frozenset[str] | None:
    """Return the signal domain(s) a ``dataset_type`` materialises, or ``None`` if unannotated.

    ``dataset_type`` must be a **post-validation** (canonical) value. ``None`` (unknown /
    ambiguous / unannotated) means "skip the check", the same non-breaking invariant the
    axis and rank tables use.
    """
    if dataset_type is None:
        return None
    return DATASET_TYPE_SIGNAL_DOMAINS.get(dataset_type)


__all__ = [
    "DATASET_TYPE_RANKS",
    "DATASET_TYPE_SIGNAL_DOMAINS",
    "resolve_signal_domains_for",
    "signal_domains_for",
    "spatial_rank_for",
]
