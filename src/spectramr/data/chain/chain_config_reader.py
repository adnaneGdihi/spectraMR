"""Read a :class:`TransformChainConfig` from a run config or a bare data config."""

import logging
from typing import Any

from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_run_blocks import (
    _DataWithRunBlocks,
    _phase_encode_axis_of,
    _read_declared_transforms,
    _run_seed_of,
)
from spectramr.data.chain.noise_gate_plan import resolve_noise_gate
from spectramr.data.chain.normalization_plan import declared_knobs
from spectramr.data.plane_spec.coil_plan import coil_inputs
from spectramr.data.plane_spec.patch_plan import resolved_loader_patch

logger = logging.getLogger(__name__)


def chain_config_from_settings(config, *, patch_size: Any = None) -> "TransformChainConfig":
    """Build from a run config (``TrainingSettings``) or a bare data config.

    The one entry point for the data builders: it presents ``data`` together
    with the run-level ``undersampling`` and ``physics`` blocks that
    :func:`chain_config_from_training_config` reads beside it.
    """
    data = config.data if hasattr(config, "data") else config
    view = _DataWithRunBlocks(
        data,
        undersampling=getattr(config, "undersampling", None),
        physics=getattr(config, "physics", None),
        mrf=getattr(config, "mrf", None),
        run=getattr(config, "run", None),
    )
    return chain_config_from_training_config(view, patch_size=patch_size)


def chain_config_from_training_config(config, *, patch_size: Any = None) -> "TransformChainConfig":
    """Create from TrainingSettings config object.

    Extracts relevant fields from config and maps to TransformChainConfig.

    Args:
        config: TrainingSettings (or dict-like with getattr support)

    Returns:
        TransformChainConfig instance
    """
    # The run's patch plan (``patch_plan.loader_patch``) when given, else the declared size.
    patch_size = resolved_loader_patch(config.sampling, patch_size)

    # Extract augmentation config (safely)
    augmentation_config = getattr(config, "augmentation", None)

    # Extract trajectory (physics mode, safely)
    trajectory = getattr(config, "trajectory", None)

    # Normalization knobs, resolved by `TransformChainConfig.normalization`.
    normalize_kspace = config.processing.enable_kspace_normalization
    kspace_percentile = config.processing.kspace_percentile
    log_scaling = config.processing.enable_log_scaling
    log_scaling_center_fraction = config.processing.log_scaling_center_fraction
    kspace_scale_domain = config.processing.kspace_scale_domain
    kspace_scale_reference = config.processing.kspace_scale_reference

    # Image normalization, declared spelling kept verbatim. The
    # ``robust_percentile`` -> ``percentile`` fold that used to sit here
    # was a copy: ``NormalizationStrategy.from_string`` owns the alias
    # table, and both chains reach it through
    # ``resolve_image_normalization`` when they are built.
    normalization_type = config.processing.normalization_type
    normalization_kwargs = config.processing.normalization_kwargs

    # Legacy support
    normalize_images = config.processing.enable_image_normalization
    rescale_images = config.processing.enable_image_rescale

    enable_graph_encoding, graph_config, extra_transforms = _read_declared_transforms(config)

    # Extract physics parameters from top-level SSOT acceleration config
    # [FIX] Read from config.acceleration (SSOT) instead of hardcoding to 1
    acceleration = 1
    center_fraction = 1.0

    # [DEBUG] Verify the undersampling block exists.
    # NOTE the two different `config`s in this module. Here `config` is the
    # settings object (or its `from_settings` view), where phase 11 renamed the
    # top-level BLOCK `acceleration:` -> `undersampling:`. Everywhere below,
    # `config` is a TransformChainConfig whose `acceleration` field is a
    # FLOAT factor phase 11 did NOT rename -- the block rename swept up seven
    # of those reads and turned the retrospective k-space bridge into a hard
    # AttributeError. A rename applies to a receiver, not to a name.
    accel_config = config.undersampling

    if accel_config:
        # The loader applies exactly the declared base factor. It used to
        # substitute ``max_acceleration`` (schema default 8.0) whenever
        # ``base_acceleration <= 1.0``, so "1.0 = fully sampled" to the
        # author became "8x" to the loader (cohort review 2026-09-02, T0.3;
        # latent then -- no arm routed through it -- and a trap for the next
        # one). ``1.0`` selects the identity ``_KSpaceToInputTransform``
        # below; the schema refuses anything below 1.0.
        acceleration = accel_config.base_acceleration
        center_fraction = accel_config.center_fraction
        mask_direction = getattr(accel_config, "mask_direction", None)
        sampling_pattern = getattr(accel_config, "sampling_pattern", None)
        if sampling_pattern is not None and not loader_masks_lines(acceleration):
            raise ValueError(
                f"undersampling.sampling_pattern={sampling_pattern!r} is read only by "
                f"the loader mask, which base_acceleration={acceleration} disables."
            )
        logger.info(
            f"[SSOT-ACCELERATION] Dataloader will use: "
            f"acceleration={acceleration:.1f}x, center_fraction={center_fraction:.2f} "
            f"(from top-level acceleration config)"
        )
    else:
        # acceleration=1 (no undersampling) is the documented default
        # when no ``acceleration:`` section is declared. Log INFO so
        # the choice is observable, but don't WARN — this is the
        # intended path for fully-sampled / non-k-space experiments
        # (image-domain reconstruction, latent diffusion, etc.).
        mask_direction = None
        sampling_pattern = None
        logger.info(
            "[SSOT-ACCELERATION] No top-level 'acceleration' config — "
            "using acceleration=1 (no undersampling). If this is a "
            "k-space-undersampling experiment, add an 'acceleration:' "
            "section to the YAML."
        )

    # `preserve_complex` is no longer needed to be extracted from `model_kwargs` dynamically
    # as it should not be accessed from the `data` config. `DataConfigSchema` doesn't have `model`.
    # Any physics complex handling should rely on config settings, but since `model` is not in `proxy_config`,
    # `hasattr(config, "model")` would be false anyway.
    # However, for robustness if `config` happens to be `TrainingSettings` we can check it safely.
    preserve_complex = False
    if hasattr(config, "model") and config.model and config.model.model_kwargs:
        preserve_complex = config.model.model_kwargs.get(
            "use_complex_conv", False
        ) or config.model.model_kwargs.get("force_pure_kspace", False)

    # Root-cause fix for the May 2026 experiment_130_universal_multitask
    # SVD-double-application failure: ``num_virtual_coils`` is a TOP-LEVEL
    # data-config field, not a nested entry under ``normalization_kwargs``.
    # The earlier ``normalization_kwargs.get("num_virtual_coils", 4)``
    # always missed and fell back to the schema default ``4``, which
    # desynced from the subject builder's value (e.g. ``1`` in exp_130).
    # The downstream svd compression dedup check then
    # compared ``shape[0]=2`` against ``2*4=8`` and the strict raise
    # fired even though the data was already correctly compressed.
    # Read directly from the data config; only fall back to the legacy
    # nested location for backward compatibility.
    num_virtual_coils = config.coils.num_virtual_coils
    if num_virtual_coils is None:
        num_virtual_coils = normalization_kwargs.get("num_virtual_coils", 4)

    # Legacy ``_data`` field: absent on the current schema, so getattr falls
    # back to ``config`` itself. Resolved to a local first so this is a single
    # getattr on a resolved object, not a nested config getattr chain.
    _data_cfg = getattr(config, "_data", config)

    # Transversal Digital-Twin degradation: opt-in via
    # physics.digital_twin.apply_as_transform. `physics` is a run-level block,
    # so it is present only when the caller went through `from_settings`.
    dt_cfg = None
    dt_apply = False
    dt_degradation_only = True
    dt_field_strength_t = None
    _physics = getattr(config, "physics", None)
    _dt = getattr(_physics, "digital_twin", None) if _physics is not None else None
    if _dt is not None and getattr(_dt, "apply_as_transform", False):
        dt_cfg = _dt
        dt_apply = True
        dt_degradation_only = getattr(_dt, "transform_degradation_only", True)
        dt_field_strength_t = _physics.field_strength

    _reads = [getattr(_physics, "data_consistency", None), getattr(_physics, "kspace", None)]
    _pairing = getattr(config, "pairing", None)
    _served = {
        *(getattr(_pairing, "contrasts", None) or ()),
        *(getattr(_pairing, "target_contrasts", None) or ()),
    }

    # Hoist optional sub-configs once (config may be a TrainingSettings, a
    # `from_settings` view, or a bare DataConfigSchema, so read defensively), then
    # access their fields with single (non-nested) getattr below.
    _resample = getattr(config, "resample", None)
    _crop_or_pad = getattr(config, "crop_or_pad", None)
    _acq_meta = getattr(config, "acquisition_metadata", None)
    _emit_coords = getattr(config, "emit_coordinates", None)
    _quant = getattr(config, "quantitative", None)

    return TransformChainConfig(
        patch_size=patch_size,
        augmentation_config=augmentation_config,
        trajectory_type=trajectory,
        acceleration=acceleration,
        center_fraction=center_fraction,
        mask_direction=mask_direction,
        phase_encode_axis=_phase_encode_axis_of(config),
        output_domain=config.domain.output,
        sampling_pattern=sampling_pattern,
        image_undersampling=bool(getattr(config, "image_undersampling", False)),
        digital_twin_config=dt_cfg,
        digital_twin_apply=dt_apply,
        stamp_acquired_extent=bool(getattr(_dt, "enabled", False)),
        kspace_truncation=config.sampling.kspace_truncation,
        digital_twin_degradation_only=dt_degradation_only,
        digital_twin_field_strength_t=dt_field_strength_t,
        run_seed=_run_seed_of(config),
        served_contrasts=tuple(sorted(_served)) or None,
        repetition_time_s=(
            config.fmri.tr_seconds if getattr(config, "dataset_type", None) == "fmri" else None
        ),
        reads_measurement=bool(
            getattr(_reads[0], "enabled", False) or getattr(_reads[1], "enable_kspace_recon", False)
        ),
        nufft_backend=config.nufft_backend,
        normalize_kspace=normalize_kspace,
        kspace_percentile=kspace_percentile,
        log_scaling=log_scaling,
        log_scaling_center_fraction=log_scaling_center_fraction,
        kspace_scale_domain=kspace_scale_domain,
        kspace_scale_reference=kspace_scale_reference,
        normalization_type=normalization_type,
        normalization_kwargs=normalization_kwargs,
        normalize_images=normalize_images,
        normalization_declared=declared_knobs(config.processing),
        noise_gate=resolve_noise_gate(config),
        enable_graph_encoding=enable_graph_encoding,
        extra_transforms=extra_transforms,
        graph_config=graph_config,
        dataset_type=getattr(config, "dataset_type", "image"),
        **coil_inputs(config, _physics),
        coil_channel_groups=2 if config.pairing.stacked_combine == "per_contrast" else 1,
        rescale_images=rescale_images,
        # Declared field with a schema default -- read it directly. The old
        # `if hasattr(config, "rescale_percentiles") else (0.0, 100.0)`
        # restated a default that the schema already owns, which is how the
        # neighbouring `coil_processing_mode` fallback came to say "svd"
        # while the schema says "none".
        rescale_percentiles=config.processing.rescale_percentiles,
        preserve_complex=preserve_complex,
        num_virtual_coils=num_virtual_coils,
        svd_calibration_lines=config.coils.svd_calibration_lines,
        coil_whitening_enabled=config.coils.whitening.enabled,
        coil_whitening_source=config.coils.whitening.source,
        coil_dropout_probability=config.coils.dropout.probability,
        coil_dropout_min_coils=config.coils.dropout.min_coils,
        coil_eval_keep=(None if config.coils.eval_keep is None else tuple(config.coils.eval_keep)),
        coil_eval_keep_reference=config.coils.eval_keep_reference,
        keep_measurement=config.coils.keep_measurement,
        # ── Phase 4: resampling configurability ───────────────────────
        # Read from data.resample.* and data.crop_or_pad.*. The proxy's
        # __getattr__ forwards to data_config, so these resolve cleanly
        # whether config is a TrainingSettings, the `from_settings` view, or a
        # bare DataConfigSchema.
        resample_enabled=bool(getattr(_resample, "enabled", False)),
        resample_strategy=str(getattr(_resample, "strategy", "reference")),
        resample_target_spacing=getattr(_resample, "target_spacing", None),
        resample_interpolation=str(getattr(_resample, "interpolation", "bspline")),
        resample_anti_aliasing=bool(getattr(_resample, "anti_aliasing", True)),
        crop_or_pad_enabled=bool(getattr(_crop_or_pad, "enabled", False)),
        crop_or_pad_target_shape=getattr(_crop_or_pad, "target_shape", None),
        crop_or_pad_padding_mode=str(getattr(_crop_or_pad, "padding_mode", "reflect")),
        crop_or_pad_crop_strategy=str(getattr(_crop_or_pad, "crop_strategy", "center")),
        # ── Phase 4b: acquisition metadata ────────────────────────────
        acquisition_metadata_config=(_acq_meta if getattr(_acq_meta, "enabled", False) else None),
        publish_acquisition_params=bool(getattr(config.expose, "acquisition_params", False)),
        # ── Phase 4f Amendment I: coordinate grid emission ────────────
        coordinate_emission_config=(
            _emit_coords if getattr(_emit_coords, "enabled", False) else None
        ),
        # ── Phase 4b-extra: multi-echo bundling ───────────────────────
        multi_echo_enabled=bool(getattr(_quant, "enabled", False)),
        complex_images=getattr(_quant, "input_holds", "magnitude") == "complex",
        # ── Phase 4b-extra: DWI metadata loader ───────────────────────
        # Activate when acquisition_metadata is enabled AND the user
        # declares one of the DWI fields (b_value / bvec). Keeps the
        # transform off for non-DWI scans automatically.
        dwi_metadata_enabled=bool(
            getattr(_acq_meta, "enabled", False)
            and any(f in (getattr(_acq_meta, "fields", []) or []) for f in ("b_value", "bvec"))
        ),
        dwi_metadata_strict=bool(getattr(_acq_meta, "strict", False)),
    )
