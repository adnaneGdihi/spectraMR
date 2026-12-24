"""Subject keys and record values the plane stages and their torchio twins both write or stamp."""

from __future__ import annotations

#: The complex per-coil maps, under the spelling the validation context reads first.
COIL_MAPS_KEY = "sensitivity_complex"

#: ``[C]`` bool subject key: the physical coils this sample kept.
COIL_KEEP_KEY: str = "coil_keep"

#: The unmasked target an ``eval_keep_reference: full`` pass scores its image metrics against.
#: Normalised with the target, never whitened (the whitener of a subset zeroes dropped coils).
FULL_COIL_REFERENCE_KEY: str = "target_full_coil"

#: ``data.coils.eval_keep_reference``.
EVAL_KEEP_REFERENCES: tuple[str, ...] = ("full", "subset")

#: ``[C, C]`` complex ``Sigma^{1/2}`` of this sample: predict maps its output back to raw units.
UNWHITENER_KEY: str = "coil_unwhitener"

#: ``(H, W)`` of the acquisition grid; present only on a batch that kept its measurement.
MEASUREMENT_GRID_KEY = "measurement_grid"

#: Repetition files the stored maps were estimated from (store ``meta``), and whether the
#: served record is one of them: under ``input_repetition`` repetitions 02/03 of a group
#: carry the maps of 01.
MAPS_ESTIMATED_FROM_KEY = "coil_maps_estimated_from"
MAPS_INCLUDE_RECORD_KEY = "coil_maps_include_record"

#: The loader-masked key of the ESPIRiT calibration; the others hold fully sampled k-space.
ESPIRIT_MASKED_KEY = "input"

#: Stamped into the snapshot provenance through :meth:`PhysicsSynchronization.applied_record`.
KSPACE_DEFINITION = "fft2c(input)/interleaved"

AUGMENTATION_RANDOMNESS = (
    "train_only"  # validation stays on clean data; draws are still per-sample seeded
)

#: Fixed-point iterations of the hardware unwarp's inverse map.
HARDWARE_UNWARP_INVERSE_ITERATIONS = 6

#: Images ``KSpaceNormalizationTransform`` scales. ``input_alt`` (``data.emit_alternate_input``)
#: must share the input's scale, or the model is graded on a second input ~20x off its training
#: range; the held-out repetitions, ``target_alt`` and coil_subset's ``target_full_coil`` share it.
KSPACE_NORMALIZATION_KEYS = {
    "kspace",
    "kspace_sub",
    "kspace_full",
    "measured_kspace",
    "input",
    "input_alt",
    "heldout_a",
    "heldout_b",
    "target",
    "target_alt",
    "target_full_coil",
}

#: Image-domain keys ``KSpaceNormalizationTransform`` leaves unscaled.
KSPACE_NORMALIZATION_IMAGE_KEYS = {"image", "mri", "gt"}

#: Image-domain keys ``ImageNormalizationTransform`` owns.
IMAGE_NORMALIZATION_KEYS = {"input", "target", "image", "mri", "gt"}

#: Images ``ComplexToRealTransform`` interleaves (k-space data).
COMPLEX_TO_REAL_KEYS = {
    "kspace",
    "kspace_sub",
    "kspace_full",
    "measured_kspace",
    "input",
    "target",
}
