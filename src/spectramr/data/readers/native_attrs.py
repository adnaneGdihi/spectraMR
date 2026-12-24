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
    "diffusion_b_value", "diffusion_gradient_orientation", "acquisition",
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
