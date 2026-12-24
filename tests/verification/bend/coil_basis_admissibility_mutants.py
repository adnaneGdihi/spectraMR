"""Planted model mutations for declare/coil_basis_admissibility: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "declare/coil_basis_admissibility"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "subset_on_combined_coils_admitted": (
        "coil_block_refuses_subset_on_combined_coils",
        "[Bool.and(sub, Bool.not(pn)), Bool.and(wh, Bool.not(pn))]",
        "[False{}, Bool.and(wh, Bool.not(pn))]",
    ),
    "whitening_on_combined_coils_admitted": (
        "whitening_sees_physical_coils",
        ", Bool.and(wh, Bool.not(pn))]",
        ", False{}]",
    ),
    "whitened_source_on_raw_coils_admitted": (
        "whitened_source_needs_whitening",
        "[Bool.and(src, Bool.not(wh)), ",
        "[False{}, ",
    ),
    "whitening_with_raw_source_admitted": (
        "whitening_needs_whitened_source",
        "Bool.and(wh, Bool.not(src)), ",
        "False{}, ",
    ),
    "whitening_outside_kspace_cold_diffusion_admitted": (
        "whitening_needs_kspace_cold_diffusion",
        "Bool.and(wh, Bool.not(kcd)), ",
        "False{}, ",
    ),
    "subset_without_whitening_admitted": (
        "subset_needs_whitening",
        "Bool.and(sub, Bool.not(wh)), ",
        "False{}, ",
    ),
    "unlisted_backbone_admitted": (
        "unlisted_backbone_refused",
        "Bool.and(sub, Bool.not(ag)), ",
        "False{}, ",
    ),
    "full_reference_unpaired_admitted": (
        "full_reference_needs_adjoint",
        "Bool.and(ekf, Bool.not(sa))]",
        "False{}]",
    ),
    "model_type_refused_without_whitening": (
        "model_type_irrelevant_without_whitening",
        "Bool.and(wh, Bool.not(kcd))",
        "Bool.not(kcd)",
    ),
    "admit_ignores_the_data_block": (
        "subset_admitted_only_when_exact",
        "Bool.and(block_admit(sub, wh, pn), Bool.not(any(run_refusals(",
        "Bool.and(True{}, Bool.not(any(run_refusals(",
    ),
    "backbone_refused_without_subset": (
        "backbone_irrelevant_without_subset",
        "Bool.and(sub, Bool.not(ag))",
        "Bool.not(ag)",
    ),
}
