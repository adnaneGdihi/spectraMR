"""The M4Raw repetition dataset's option checks, first half: coil mode, source layout, contrasts,
target mode, R2R and whitening options, the noise-covariance store and the coil-map source."""

from __future__ import annotations

import torch

from spectramr.config.schemas.data.root_fields_target import VALID_TARGET_MODES
from spectramr.data.m4raw.constants import (
    _UNIMPLEMENTED_COIL_MODES,
    _VALID_COIL_MODES,
    _VALID_R2R_COVARIANCE_SOURCES,
    VALID_SOURCE_LAYOUTS,
    _validate_federated_contrasts,
)
from spectramr.data.m4raw.noise_covariance_store import NoiseCovarianceStore
from spectramr.data.plane_spec.m4raw_modes import _SINGLE_REP_SPLIT_MODES


class M4RawOptions:
    """Validates and binds the coil, layout, target and store options."""

    def _configure_core(
        self,
        *,
        normalize_kspace,
        kspace_percentile,
        transform,
        use_repetitions,
        coil_processing_mode,
        num_virtual_coils,
        single_contrast,
        source_layout,
        stacked_combine,
        source_contrast,
        target_contrasts,
        log_scaling,
        target_mode,
        r2r_covariance_source,
        r2r_whitening,
        n2n_pairing,
        coil_maps_root,
        coil_maps_missing,
        noise_fit_support_policy,
        noise_covariance_root,
        noise_covariance_missing,
        publish_noise_covariance,
        coil_maps_recipe,
        coil_maps_acs_size,
        phase_encode_axis,
    ) -> None:
        """Validate and bind the coil, layout, target and store options, in the owner's order."""
        if phase_encode_axis not in (None, -1, -2):
            raise ValueError(
                f"[M4Raw] phase_encode_axis must be -1 or -2, got {phase_encode_axis!r}."
            )
        self.phase_encode_axis = phase_encode_axis
        self.normalize_kspace = normalize_kspace
        self.kspace_percentile = kspace_percentile
        self.log_scaling = log_scaling
        self.transform = transform
        # The dataset no longer normalizes: KSpaceNormalizationTransform owns
        # it. Asking for normalization with no transform to apply it would
        # silently serve raw k-space (pitfall #9), so fail loud instead.
        if normalize_kspace and transform is None:
            raise ValueError(
                "[M4Raw] normalize_kspace=True but no transform was supplied. "
                "K-space normalization is applied by "
                "KSpaceNormalizationTransform (built by build_transform_chain "
                "when data.normalize_kspace is set), not by the dataset — the "
                "dataset matches and serves. Pass the built transform pipeline, "
                "or set normalize_kspace=False."
            )
        self.use_repetitions = use_repetitions
        self.coil_processing_mode = coil_processing_mode
        if coil_processing_mode not in _VALID_COIL_MODES:
            raise ValueError(
                f"[M4Raw] Unknown coil_processing_mode: {coil_processing_mode!r}. "
                f"Valid modes: {sorted(_VALID_COIL_MODES)}"
            )
        if coil_processing_mode in _UNIMPLEMENTED_COIL_MODES:
            raise NotImplementedError(
                f"[M4Raw] coil_processing_mode={coil_processing_mode!r} is recognized "
                "but NOT implemented on the M4Raw repetition path: only 'rss' is "
                "applied, so it would silently train on uncompressed multi-coil "
                "k-space (CLAUDE.md pitfall #16 facade / #15b). SVD virtual-coil "
                "compression is wired only on the UniversalMRIDataset path -- set "
                "dataset_type: kspace (or fastmri_kspace), or use "
                "coil_processing_mode: 'rss' / 'none' here. (M4Raw has 4 coils, so "
                "svd -> num_virtual_coils=4 is a no-op even where wired.)"
            )
        self.num_virtual_coils = num_virtual_coils
        self.single_contrast = single_contrast
        if source_layout not in VALID_SOURCE_LAYOUTS:
            raise ValueError(
                f"[M4Raw] Unknown source_layout: {source_layout!r}. "
                f"Valid layouts: {sorted(VALID_SOURCE_LAYOUTS)}"
            )
        if single_contrast and source_layout != "stacked":
            raise ValueError(
                f"[M4Raw] source_layout={source_layout!r} describes the "
                "cross-contrast route and single_contrast=True has no source "
                "contrast to serve."
            )
        self.source_layout = source_layout
        if stacked_combine not in ("joint", "per_contrast"):
            raise ValueError(f"[M4Raw] Unknown stacked_combine: {stacked_combine!r}.")
        if stacked_combine == "per_contrast" and (single_contrast or source_layout != "stacked"):
            raise ValueError(
                "[M4Raw] stacked_combine='per_contrast' needs the cross-contrast route "
                f"with source_layout='stacked'; got single_contrast={single_contrast}, "
                f"source_layout={source_layout!r}."
            )
        # The transform layer RSS-combines each contrast to one channel (rss_image).
        self.stacked_combine = stacked_combine
        self.source_contrast, self.target_contrasts = _validate_federated_contrasts(
            source_contrast, target_contrasts, single_contrast
        )
        if target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"[M4Raw] Unknown target_mode: {target_mode!r}. "
                f"Valid modes: {sorted(VALID_TARGET_MODES)}"
            )
        self.target_mode = target_mode
        if target_mode in _SINGLE_REP_SPLIT_MODES and n2n_pairing != "ordered":
            raise ValueError(
                f"[M4Raw] target_mode={target_mode!r} serves the measured repetition as a "
                "one-slot stack that NoiseToNoiseStrategy splits; it needs n2n_pairing "
                f"'ordered', got {n2n_pairing!r}."
            )
        if r2r_covariance_source not in _VALID_R2R_COVARIANCE_SOURCES:
            raise ValueError(
                f"[M4Raw] Unknown r2r_covariance_source: {r2r_covariance_source!r}. "
                f"Valid: {sorted(_VALID_R2R_COVARIANCE_SOURCES)}."
            )
        self.r2r_covariance_source = r2r_covariance_source
        #: Per-scan Sigma_n (a ``(C, C)`` tensor), keyed by repetition group. A
        #: receive-chain property, so one fit serves every slice of a scan; the
        #: ``self_calibrated`` R2R draw and the null-space whitener share it.
        self._r2r_cov_cache: dict[str, torch.Tensor] = {}
        from spectramr.infrastructure.physics.coil_split_r2r import VALID_WHITENING

        if r2r_whitening not in VALID_WHITENING:
            raise ValueError(
                f"[M4Raw] Unknown r2r_whitening: {r2r_whitening!r}. "
                f"Valid: {sorted(VALID_WHITENING)}."
            )
        self.r2r_whitening = r2r_whitening
        from spectramr.infrastructure.physics.scan_coil_calibration import VALID_SUPPORT_POLICIES

        if noise_fit_support_policy not in VALID_SUPPORT_POLICIES:
            raise ValueError(
                f"[M4Raw] Unknown noise_fit_support_policy: {noise_fit_support_policy!r}. "
                f"Valid: {sorted(VALID_SUPPORT_POLICIES)}."
            )
        self.noise_fit_support_policy = noise_fit_support_policy
        if publish_noise_covariance and noise_covariance_root is None:
            raise ValueError(
                "[M4Raw] publish_noise_covariance (coil whitening, source: scan) reads each "
                "scan's Sigma_n from data.noise_covariance_root; fitting it per worker would "
                "starve the loader."
            )
        self.publish_noise_covariance = bool(publish_noise_covariance)
        self._noise_covariance_store = (
            None
            if noise_covariance_root is None
            else NoiseCovarianceStore.declared(
                noise_covariance_root, noise_covariance_missing, noise_fit_support_policy
            )
        )
        if target_mode == "nullspace_r2r" and coil_processing_mode != "none":
            raise ValueError(
                "[M4Raw] target_mode='nullspace_r2r' splits the PHYSICAL coil vector "
                f"and needs coil_processing_mode='none', got {coil_processing_mode!r}."
            )
        if target_mode == "nullspace_r2r" and coil_maps_root is None:
            raise ValueError(
                "[M4Raw] target_mode='nullspace_r2r' is split by NoiseToNoiseStrategy along "
                "the served coil maps; declare coil_maps_root."
            )
        self._coil_maps = self._coil_map_source(
            coil_maps_root,
            coil_maps_missing,
            coil_processing_mode,
            single_contrast,
            recipe=coil_maps_recipe,
            acs_size=coil_maps_acs_size,
        )
        self.n2n_pairing = n2n_pairing
