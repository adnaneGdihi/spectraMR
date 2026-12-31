"""Which options of each transform the transform signature records."""

from __future__ import annotations

__all__ = ["LOAD_BEARING_KWARGS"]

# Per-transform-class, the kwargs that materially change the output.
# Any kwarg NOT listed here is dropped from the signature — keeps the
# hash stable when an unrelated default changes between TorchIO versions.
# A step on whole volumes names its own (`VolumeStep.signature_options`).
LOAD_BEARING_KWARGS: dict[str, tuple[str, ...]] = {
    "Resample": ("target", "image_interpolation", "label_interpolation"),
    "CropOrPad": ("target_shape", "padding_mode", "mask_name"),
    "RescaleIntensity": ("out_min_max", "percentiles"),
    "ZNormalization": ("masking_method", "zero_std", "eps"),
    "ToCanonical": (),
    "EnsureShapeMultiple": ("target_multiple",),
    "_ResampleToReferenceTransform": ("target_shape",),
    "_EnsureMinimumSpatialSize": ("min_size",),
    "CoilCombineTransform": ("method",),
    "KSpaceTruncation": ("size", "kspace_dataset"),
    "CoilSubset": ("kept_coils", "reference"),
    "NoiseGateTransform": ("keys", "threshold_percentile", "mask_value"),
    "Compose": (),  # Composite — children handled by recursion.
}
