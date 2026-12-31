"""The attrs each Rust reader may return, declared per format; an undeclared key raises.

``base`` is the array-reader set every facade record carries. The DICOM, ISMRMRD, TWIX, ``.pt``,
BART and MAT sets are the keys their native readers emit (probed on synthetic files); a key the
extension adds without a declaration here is an error, not a silent drop.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_BASE = frozenset({
    "source_format", "shape_on_disk", "disk_dtype", "affine", "spacing",
    "scl_slope", "scl_inter", "scaling_applied",
})  # fmt: skip

# The NIfTI header keys nibabel's accessors return.
_NIFTI = _BASE | {
    "intent_code", "intent_name", "xyzt_units", "dim_info", "slice_code", "slice_duration",
    "slice_start", "slice_end",
    "tr", "qform_code", "sform_code", "extensions",
}  # fmt: skip

# SimpleITK's layout (z first, C order) and the affine frame and origin the Rust readers add.
_SITK = _BASE | {"axis_order", "affine_frame", "affine_axes", "origin"}
_METAIMAGE = _SITK | {"center_of_rotation", "anatomical_orientation", "compressed"}
_NRRD = _SITK | {"origin_declared", "encoding", "nrrd_version"}
_GIPL = _SITK | {"compressed"}

_DICOM = _BASE | {
    "series_instance_uid", "frame", "photometric", "repetition_time", "echo_time",
    "flip_angle", "magnetic_field_strength", "phase_encode_direction",
    "diffusion_b_value", "diffusion_gradient_orientation", "acquisition", "volume",
}  # fmt: skip

_ISMRMRD = frozenset({
    "source_format", "group", "n_kept", "channel_ids", "available_channels",
    "trajectory_dimensions", "encoding_space_ref", "has_waveforms", "acquisition_index",
    "flags", "is_reverse", "number_of_samples", "discard_pre", "discard_post",
    "center_sample", "k0_sample", "sample_time_us", "scan_counter",
    "acquisition_time_stamp", "position", "read_dir", "phase_dir", "slice_dir",
    "trajectory", "kspace_encode_step_1", "kspace_encode_step_2", "average", "slice",
    "contrast", "phase", "repetition", "set", "segment", "include", "include_categories",
    "xml", "header",
})  # fmt: skip

_TWIX = frozenset({
    "source_format", "format", "measurement", "n_measurements", "samples", "channels",
    "lines", "protocol_text", "protocol_channels", "base_resolution", "readout_fov_mm",
    "phase_fov_mm", "tr_us", "te_us", "flip_deg", "field_strength_t", "line_counter_names",
    "line_counters", "line_flags", "line_scan_counter", "line_timestamp",
    "imaging_line_index", "line_channel_ids",
})  # fmt: skip

_CFL = frozenset({"source_format", "bart_dims", "source_path", "disk_dtype"})

_MAT = frozenset({
    "source_format", "mat_format", "key", "matlab_dims", "matlab_class", "disk_dtype",
})  # fmt: skip

_PT = frozenset({
    "source_format", "key", "torch_dtype", "raw_bits", "shape_on_disk", "strides_on_disk",
    "storage_offset", "storage_key", "storage_numel", "storage_location", "requires_grad",
})  # fmt: skip

# The raw vendor readers: one line of every channel per row, with its k-space labels.
_LINES = frozenset({
    "source_format", "format", "n_kept", "samples", "channels", "imaging_line_index",
    "kspace_encode_step_1", "slice", "contrast", "disk_dtype",
})  # fmt: skip

_BRUKER = _LINES | {
    "averages", "base_resolution", "echo_times_ms", "echo_train_length", "encoded_matrix",
    "encoding_dimensions", "flip_deg", "group_delay_samples", "kspace_center_step",
    "kspace_encode_step_2", "ky", "kz", "line_order", "method", "method_text", "object",
    "objects", "patient_position", "phase_fov_mm", "protocol_text", "pulse_program",
    "readout_fov_mm", "recon_fov_mm", "recon_matrix", "repetition", "repetitions",
    "sample_time_us", "slice_offset_mm", "slice_thickness_mm", "slices", "software_version",
    "te_us", "tr_us", "transmitter_frequency_mhz",
}  # fmt: skip

_PHILIPS = _LINES | {
    "average", "channel_ids", "enc", "extr1", "extr2", "general_info", "grad", "is_reverse",
    "kspace_center_step", "kspace_encode_step_2", "kx", "kx_range", "ky", "ky_range", "kz",
    "kz_range", "mix", "phase", "repetition", "rf", "rr", "rtop", "sign", "vector_type", "vectors",
}  # fmt: skip

_GE = _LINES | {
    "channel_ids", "echoes", "frames", "line_order", "sample_time_us", "slices",
    "software_version",
}  # fmt: skip

# The vendor image readers: LPS affine or None, one slope and offset per frame.
_FRAMES = frozenset({
    "source_format", "shape_on_disk", "disk_dtype", "affine", "spacing", "frame",
    "scl_slopes", "scl_inters", "scaling_applied", "patient_position", "protocol_name",
    "protocol_text", "repetition_time_ms", "flip_deg",
})  # fmt: skip

_BRUKER_2DSEQ = _FRAMES | {
    "echo_times_ms", "frame_groups", "frame_orientations", "frame_positions", "sequence_name",
    "slice_thickness_mm", "software_version", "transposed",
}  # fmt: skip

_PARREC = _FRAMES | {"version", "volumes", "scan_matrix", "fov_ap_fh_rl_mm"}

DECLARED: dict[str, frozenset[str]] = {
    "nifti": _NIFTI,
    "dicom": _DICOM,
    "hdf5": _BASE | {"key", "h5_attrs", "file_attrs"},
    "npy": _BASE | {"key"},
    "npz": _BASE | {"key"},
    "png": _BASE,
    "jpeg": _BASE,
    "metaimage": _METAIMAGE,
    "nrrd": _NRRD,
    "gipl": _GIPL,
    "ismrmrd": _ISMRMRD,
    "twix": _TWIX,
    "pt": _PT,
    "cfl": _CFL,
    "mat": _MAT,
    "bruker": _BRUKER,
    "bruker_2dseq": _BRUKER_2DSEQ,
    "philips": _PHILIPS,
    "parrec": _PARREC,
    "ge": _GE,
}


def checked(format_name: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    """``meta`` as an attrs dict; a key the format does not declare raises (rule 3)."""
    declared = DECLARED[format_name]
    unknown = sorted(set(meta) - declared)
    if unknown:
        raise ValueError(
            f"{format_name} reader returned undeclared attrs {unknown}; declare them in "
            "spectramr.data.readers.native_attrs"
        )
    return dict(meta)


__all__ = ["DECLARED", "checked"]
