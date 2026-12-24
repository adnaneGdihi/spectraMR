"""Removed keys of the data, physics, logging, metrics and validation blocks.

One of the record groups :mod:`removals` concatenates into ``REMOVALS``.
"""

from __future__ import annotations

from .removals_record import RemovalRecord

RECORDS: list[RemovalRecord] = [
    RemovalRecord(
        "data.augmentation.enable_forward_operator",
        "2026-12-03",
        "The high-field-to-ULF image simulator it drove (simulate_ulf_from_hf) was removed "
        "by owner decision; its replacement will compose the Sim2Rank degradations.",
        mount="data.augmentation",
        was_read=True,
    ),
    RemovalRecord(
        "data.augmentation.prob_forward_operator",
        "2026-12-03",
        "The high-field-to-ULF image simulator it drove (simulate_ulf_from_hf) was removed "
        "by owner decision; its replacement will compose the Sim2Rank degradations.",
        mount="data.augmentation",
        was_read=True,
    ),
    RemovalRecord(
        "data.augmentation.forward_operator_kwargs",
        "2026-12-03",
        "The high-field-to-ULF image simulator it drove (simulate_ulf_from_hf) was removed "
        "by owner decision; its replacement will compose the Sim2Rank degradations.",
        mount="data.augmentation",
        was_read=True,
    ),
    # Advertised augmentation knobs no factory read (pitfall 15); the drainer set
    # retire_unread_augmentation removed them from the corpus.
    RemovalRecord(
        "data.augmentation.enable_mixup",
        "2026-11-06",
        "Mixup is a batch-level operation the per-sample factory never built.",
        mount="data.augmentation",
    ),
    RemovalRecord(
        "data.augmentation.mixup_alpha",
        "2026-11-06",
        "Mixup is a batch-level operation the per-sample factory never built.",
        mount="data.augmentation",
    ),
    RemovalRecord(
        "data.augmentation.enable_cutmix",
        "2026-11-06",
        "CutMix is a batch-level operation the per-sample factory never built.",
        mount="data.augmentation",
    ),
    RemovalRecord(
        "data.augmentation.cutmix_alpha",
        "2026-11-06",
        "CutMix is a batch-level operation the per-sample factory never built.",
        mount="data.augmentation",
    ),
    RemovalRecord(
        "data.augmentation.elastic_sigma",
        "2026-11-06",
        "RandomElasticDeformation is built from elastic_alpha and prob_elastic only.",
        mount="data.augmentation",
    ),
    # Declared by seven VF / physics-driven arms; the twin never read it, so they ran on
    # snr_min/snr_max. A range converted to power dB would change the noise each ran with.
    RemovalRecord(
        "physics.digital_twin.snr_range",
        "2026-11-06",
        "The twin draws its SNR from snr_min/snr_max only, so the key was dropped and the "
        "arms ran on the defaults.",
        live="physics.digital_twin.snr_min",
        mount="physics.digital_twin",
    ),
    # The twin's pixel-unit knobs became physical units (2026-11-27). A value in pixels is a
    # different distance at every voxel size, so none of them is carried over.
    RemovalRecord(
        "physics.digital_twin.max_translation",
        "2026-11-27",
        "The rigid translation is declared in millimetres and converted with the voxel size; "
        "a pixel value is a different distance at every voxel size.",
        live="physics.digital_twin.max_translation_mm",
        mount="physics.digital_twin",
        was_read=True,
    ),
    RemovalRecord(
        "physics.digital_twin.motion_amplitude",
        "2026-11-27",
        "The motion amplitude is declared in millimetres and converted with the voxel size; "
        "a pixel value is a different distance at every voxel size.",
        live="physics.digital_twin.motion_amplitude_mm",
        mount="physics.digital_twin",
        was_read=True,
    ),
    RemovalRecord(
        "physics.digital_twin.chemical_shift_pixels",
        "2026-11-27",
        "The fat-water shift is declared in Hz; its pixel size is Hz x readout length x "
        "dwell, so it follows the matrix.",
        live="physics.digital_twin.chemical_shift_hz",
        mount="physics.digital_twin",
        was_read=True,
    ),
    RemovalRecord(
        "data.augmentation.intensity_range",
        "2026-11-06",
        "Intensity normalisation is owned by data.processing.",
        mount="data.augmentation",
    ),
    # Its value must not be carried to `coil_maps_root`, the training store.
    RemovalRecord(
        "data.coil_maps_reference_root",
        "2026-11-01",
        "The all-repetitions scoring store leaked the leave-one-out reference into Rep-BV "
        "and SENSE metrics; scoring now uses the training maps in data.coil_maps_root "
        "(input-repetition store). Delete this key; it has no replacement.",
        live="data.coil_maps_root",
        was_read=True,
    ),
    # One owner of the sample size: a legacy spelling beside a declared patch size was
    # ignored, and alone it failed on a type error naming neither.
    *(
        RemovalRecord(
            f"data.{key}",
            "2026-11-27",
            "A legacy spelling of the patch size.",
            live="data.sampling.patch_size",
            was_read=True,
            refusal=(
                f"`data.{key}` was retired (2026-11-27): the sample size is declared once, as "
                "`data.sampling.patch_size: [H, W, D]` (D=1 for 2-D). Delete this key and "
                "declare the size there; it is refused beside a declared patch size too, so "
                "a disagreeing pair is never resolved silently."
            ),
        )
        for key in ("img_size", "target_size", "image_size")
    ),
    RemovalRecord(
        "data.use_async_dataloader",
        "2026-12-04",
        "Only the retired ConsolidatedDatasetFactory read it; async prefetch is "
        "`data.loader.prefetch_factor` and `data.loader.persistent_workers`.",
    ),
    RemovalRecord(
        "logging.save_images_per_epoch",
        "2026-11-13",
        "No image writer read the count, so no run saved images by it.",
    ),
    RemovalRecord(
        "logging.log_weights",
        "2026-11-13",
        "No logger wrote weight statistics.",
    ),
    RemovalRecord(
        "logging.log_activations",
        "2026-11-13",
        "No logger wrote activation statistics.",
    ),
    RemovalRecord(
        "metrics.enable_paradigm_specific",
        "2026-11-13",
        "Metric selection never consulted it.",
        live="metrics.compute",
    ),
    RemovalRecord(
        "metrics.paradigm_specific_metrics",
        "2026-11-13",
        "Metric selection never consulted it.",
        live="metrics.compute",
    ),
    RemovalRecord(
        "validation.validation_metric",
        "2026-11-13",
        "Best-model tracking never consulted it.",
        live="metrics.best_metric_name",
    ),
    # The LCAH network is built from model.model_kwargs; these two repeated it.
    RemovalRecord(
        "training.acq_hypernetwork.hyper_hidden",
        "2026-11-13",
        "The hypernetwork width is built from model.model_kwargs only.",
        live="model.model_kwargs.hyper_hidden",
        mount="training.acq_hypernetwork",
    ),
    RemovalRecord(
        "training.acq_hypernetwork.spectral_norm",
        "2026-11-13",
        "Only the Tier-1 certificate check read it, while the network is spectral-normalised "
        "from model.model_kwargs, so the check could pass on a network built without it.",
        live="model.model_kwargs.spectral_norm",
        mount="training.acq_hypernetwork",
        was_read=True,
    ),
    # Physics keys with no reader anywhere in src (2026-11-13 audit). The three blocks
    # held only fields that were refused or inert, so the blocks go, not their flags.
    RemovalRecord(
        "physics.b0_correction",
        "2026-11-13",
        "No pipeline applies a B0 correction or a shim fit from this block.",
    ),
    RemovalRecord(
        "physics.phase_correction",
        "2026-11-13",
        "No pipeline estimates or removes a phase error from this block.",
    ),
    RemovalRecord(
        "physics.iterative_refinement",
        "2026-11-13",
        "No inference path applies the model repeatedly with DC between passes.",
    ),
    RemovalRecord(
        "physics.regularization.enable_sparsity",
        "2026-11-13",
        "No loss or operator reads a sparsity regulariser from this block.",
        mount="physics.regularization",
    ),
    RemovalRecord(
        "physics.regularization.sparsity_weight",
        "2026-11-13",
        "No loss or operator reads a sparsity regulariser from this block.",
        mount="physics.regularization",
    ),
    RemovalRecord(
        "physics.regularization.sparsity_type",
        "2026-11-13",
        "No loss or operator reads a sparsity regulariser from this block.",
        mount="physics.regularization",
    ),
    RemovalRecord(
        "physics.bloch_simulation.target_te",
        "2026-11-13",
        "The Bloch simulator takes its timings from the sequence it is given, not from here.",
        mount="physics.bloch_simulation",
    ),
    RemovalRecord(
        "physics.bloch_simulation.target_tr",
        "2026-11-13",
        "The Bloch simulator takes its timings from the sequence it is given, not from here.",
        mount="physics.bloch_simulation",
    ),
    RemovalRecord(
        "physics.coil_sensitivity.calibration_region_size",
        "2026-11-13",
        "The coil-map estimator never read it.",
        mount="physics.coil_sensitivity",
    ),
    RemovalRecord(
        "physics.compressed_sensing.reconstruction_algorithm",
        "2026-11-13",
        "No solver is selected by it.",
        mount="physics.compressed_sensing",
    ),
    RemovalRecord(
        "physics.digital_twin.transform_seeding",
        "2026-12-22",
        "The transform always draws from the SeedPlan data_sample stream, keyed on the sample; "
        "'per_pass' and 'unseeded' were already refused by the data plane.",
        live="run.seed",
        mount="physics.digital_twin",
        was_read=True,
    ),
]
