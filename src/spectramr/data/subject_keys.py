"""Subject keys the loader stages stamp and code above ``data/`` reads.

The reading side's home, so a strategy, guard or provenance record names a key without
importing the stage that writes it.
"""

from __future__ import annotations

#: N / sampled lines of the mask actually applied; the declared acceleration covers
#: the non-ACS lines only (#2382), and the stamp travels with the batch from the workers.
REALISED_ACCELERATION_KEY = "realised_acceleration"

#: The k-space key the loader mask was applied to, stamped by the Rust stage on items that serve
#: their measured input apart from the reference ``kspace`` (M4Raw's input repetition).
MASK_SOURCE_KEY = "mask_source_key"

#: The acquired phase-encode support, as a mask in ``mask``'s layout. Its
#: complement is the structural zero fill, known to be zero without any reference.
SUPPORT_MASK_KEY = "support_mask"

#: Subject keys stamped when ``decimate`` is on; read by SliceToVolumeStrategy.
SLICE_PROFILE_RATIO_KEY = "slice_profile_ratio"
SLICE_PROFILE_Z_AXIS_KEY = "slice_profile_z_axis"

#: Subject keys stating what the ESPIRiT calibration actually read (rule 14).
CALIBRATION_SOURCE_KEY = "espirit_calibration_source"
ACS_SAMPLED_FRACTION_KEY = "espirit_acs_sampled_fraction"

#: What SVD coil compression did to the sample; the Rust stage and its shell write it.
COIL_COMPRESSION_KEY = "coil_compression"

__all__ = [
    "ACS_SAMPLED_FRACTION_KEY",
    "CALIBRATION_SOURCE_KEY",
    "COIL_COMPRESSION_KEY",
    "MASK_SOURCE_KEY",
    "REALISED_ACCELERATION_KEY",
    "SLICE_PROFILE_RATIO_KEY",
    "SLICE_PROFILE_Z_AXIS_KEY",
    "SUPPORT_MASK_KEY",
]
