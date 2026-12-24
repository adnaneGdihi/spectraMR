"""Coil-map, noise-fit and coil-subset rules of DataConfigSchema, as pure functions over the model."""

from typing import TYPE_CHECKING

from spectramr.config.schemas.coil_basis_rules import (
    WHITENING_ON_COMBINED_COILS,
    block_facts,
    coil_basis_refusals,
)
from spectramr.config.schemas.data.constants import M4RAW_DATASET_TYPES
from spectramr.config.schemas.loader import served_coil_mode

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema


def check_kept_measurement(data: "DataConfigSchema") -> None:
    """``coils.keep_measurement`` reads its maps from a store on the k-space route only."""
    refusals = {
        "dataset_type: kspace (the universal fastMRI-h5 route)": data.dataset_type == "kspace",
        "coils.processing_mode: rss_image": served_coil_mode(data.coils) == "rss_image",
        "data.coil_maps_root": data.coil_maps_root is not None,
        # The loader estimate is a per-sample refit, which starves the validation loader.
        "coil_maps_missing: raise": data.coil_maps_missing == "raise",
        # log1p makes y non-linear in x, so no forward operator relates them.
        "processing.enable_log_scaling: false": not data.processing.enable_log_scaling,
    }
    missing = [need for need, met in refusals.items() if not met]
    if missing:
        raise ValueError(
            f"data.coils.keep_measurement={data.coils.keep_measurement!r} needs "
            f"{', '.join(missing)} (dataset_type={data.dataset_type!r}, "
            f"processing_mode={served_coil_mode(data.coils)!r}, "
            f"coil_maps_root={data.coil_maps_root!r}, "
            f"coil_maps_missing={data.coil_maps_missing!r})."
        )


def coil_map_knobs_are_read(data: "DataConfigSchema") -> None:
    """The precomputed-map and noise-fit knobs, refused where nothing reads them.

    ``coil_maps_root`` is read by the m4raw single-contrast loader over the
    physical coils; ``coil_maps_missing`` only with a root; the support
    policy only where a per-scan Sigma_n is fitted (non-negotiable 8).
    """
    if "coil_maps_missing" in data.model_fields_set and data.coil_maps_root is None:
        raise ValueError(
            "data.coil_maps_missing is read only with data.coil_maps_root; "
            "without a map directory there is no file to be missing."
        )
    stray = data.model_fields_set & {"coil_maps_recipe", "coil_maps_acs_size"}
    if stray and data.coil_maps_root is None:
        raise ValueError(
            f"data.{sorted(stray)[0]} is read only with data.coil_maps_root; it "
            "describes the stored maps, and without a map directory there are none."
        )
    on_cross_route = data.dataset_type == "m4raw" and not data.pairing.single_contrast
    declared = data.pairing.model_fields_set & {"cross_contrast_source", "cross_contrast_targets"}
    if declared and not on_cross_route:
        raise ValueError(
            f"data.pairing.{sorted(declared)[0]} is read only by the m4raw "
            "cross-contrast route (dataset_type: m4raw, single_contrast: false)."
        )
    targets = data.pairing.cross_contrast_targets
    if targets is not None and (not targets or data.pairing.cross_contrast_source in targets):
        raise ValueError(
            f"data.pairing.cross_contrast_targets={targets!r} must be non-empty and "
            f"exclude cross_contrast_source={data.pairing.cross_contrast_source!r}."
        )
    if data.pairing.source_layout != "stacked" and (
        data.dataset_type != "m4raw" or data.pairing.single_contrast
    ):
        raise ValueError(
            "data.pairing.source_layout is read only by the m4raw cross-contrast "
            f"route (dataset_type={data.dataset_type!r}, "
            f"single_contrast={data.pairing.single_contrast!r})."
        )
    if data.pairing.stacked_combine != "joint" and not (
        on_cross_route
        and data.pairing.source_layout == "stacked"
        and served_coil_mode(data.coils) == "rss_image"
    ):
        raise ValueError(
            "data.pairing.stacked_combine is read only by the m4raw cross-contrast "
            "route with source_layout: stacked and coils.processing_mode: rss_image "
            f"(dataset_type={data.dataset_type!r}, "
            f"single_contrast={data.pairing.single_contrast!r}, "
            f"source_layout={data.pairing.source_layout!r}, "
            f"processing_mode={served_coil_mode(data.coils)!r})."
        )
    if data.coils.keep_measurement != "off":
        check_kept_measurement(data)
    elif data.coil_maps_root is not None:
        if data.dataset_type != "m4raw" or not data.pairing.single_contrast:
            raise ValueError(
                "data.coil_maps_root is read only by the m4raw single-contrast "
                f"route (dataset_type={data.dataset_type!r}, "
                f"single_contrast={data.pairing.single_contrast!r})."
            )
        if served_coil_mode(data.coils) != "none":
            raise ValueError(
                "data.coil_maps_root holds maps of the PHYSICAL coils; "
                f"coils.processing_mode={served_coil_mode(data.coils)!r} would serve "
                "a different array. Set processing_mode: none."
            )
    whitening = data.coils.whitening
    whitens_with_scan_sigma = whitening.enabled and whitening.source == "scan"
    fits_sigma = (
        (data.target_mode == "r2r" and data.r2r_covariance_source == "self_calibrated")
        or (data.target_mode == "nullspace_r2r" and data.r2r_whitening == "self_calibrated")
        or whitens_with_scan_sigma
    )
    if "noise_fit_support_policy" in data.model_fields_set and not fits_sigma:
        raise ValueError(
            "data.noise_fit_support_policy is read only where a per-scan Sigma_n is "
            "fitted (target_mode r2r with r2r_covariance_source: self_calibrated, "
            "or nullspace_r2r with r2r_whitening: self_calibrated)."
        )
    if data.noise_covariance_root is not None and not fits_sigma:
        raise ValueError(
            "data.noise_covariance_root holds per-scan Sigma_n fits and nothing here "
            "fits one (target_mode r2r with r2r_covariance_source: self_calibrated, "
            "nullspace_r2r with r2r_whitening: self_calibrated, or coils.whitening "
            "with source: scan)."
        )
    if "noise_covariance_missing" in data.model_fields_set and data.noise_covariance_root is None:
        raise ValueError(
            "data.noise_covariance_missing is read only with data.noise_covariance_root; "
            "without a store there is no entry to be missing."
        )
    return


def coil_whitening_is_backed(data: "DataConfigSchema") -> None:
    """Whitening mixes the physical coils, and ``scan`` reads Sigma from a store.

    A ``scan`` fit in every DataLoader worker would starve the GPU (#3117), so the
    store is required and a group missing from it raises rather than being fitted.
    """
    whitening = data.coils.whitening
    if not whitening.enabled:
        return
    if data.processing.enable_log_scaling:
        raise ValueError(
            "data.coils.whitening is linear and is undone at scoring (validation reads "
            "raw coils); a log1p-compressed k-space does not commute with it. Set "
            "data.processing.enable_log_scaling: false."
        )
    if WHITENING_ON_COMBINED_COILS in coil_basis_refusals(block_facts(data.coils)):
        raise ValueError(
            "data.coils.whitening mixes the physical coils with Sigma^{-1/2}; "
            f"coils.processing_mode={served_coil_mode(data.coils)!r} combines or compresses "
            "them first. Set processing_mode: none."
        )
    if whitening.source == "committed" and data.dataset_type not in M4RAW_DATASET_TYPES:
        raise ValueError(
            "data.coils.whitening.source: committed whitens with the M4Raw noise covariance; "
            f"data.dataset_type is {data.dataset_type!r}. Use source: scan with a store."
        )
    if data.n2n_pairing is not None:
        raise ValueError(
            "data.coils.whitening does not whiten the repetition stack n2n_pairing serves "
            "(2C x R channels); declare one or the other."
        )
    if whitening.source == "scan":
        if data.noise_covariance_root is None:
            raise ValueError(
                "data.coils.whitening.source: scan reads each scan's Sigma from a store; "
                "set data.noise_covariance_root (scripts/precompute_m4raw_noise_covariance.py)."
            )
        if data.noise_covariance_missing != "raise":
            raise ValueError(
                "data.coils.whitening.source: scan with noise_covariance_missing: fit would "
                "fit Sigma in every DataLoader worker; extend the store instead."
            )
    return


def coil_subset_sees_every_coil_key(data: "DataConfigSchema") -> None:
    """Coil dropout and ``eval_keep`` zero coils per key; the repetition stack is not one."""
    if data.coils.subsets_coils() and data.n2n_pairing is not None:
        raise ValueError(
            "data.coils.dropout / eval_keep do not subset the repetition stack n2n_pairing "
            "serves (2C x R channels); declare one or the other."
        )
    return
