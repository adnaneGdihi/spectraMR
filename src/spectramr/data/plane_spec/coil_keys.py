"""The key names the coil stages share: the images that are not per-coil, and the k-space keys."""

from __future__ import annotations

#: Images that are not coil-carrying and pass through untouched.
NON_COIL_KEYS: tuple[str, ...] = ("mask", "loss_mask", "support_mask")


#: Where the ESPIRiT calibration looks for k-space, in order. Unlike the loader mask it does not
#: look for ``measured_kspace``: on M4Raw ``kspace`` is the repetition average, the target.
_KSPACE_KEYS: tuple[str, ...] = ("kspace_raw", "kspace", "input")


#: The masked multi-coil measurement ``y``, kept under its own name for the consumers that read it.
MEASURED_KSPACE_KEY: str = "measured_kspace"


#: The keys ``CoilCombineTransform`` combines; ``kspace_source`` (the separate-layout source
#: contrast) is combined like the target, so both are cropped as images of the same geometry.
COIL_COMBINE_KSPACE_KEYS: tuple[str, ...] = (
    "kspace", "kspace_sub", "kspace_full", MEASURED_KSPACE_KEY, "input", "target", "kspace_source"
)  # fmt: skip
