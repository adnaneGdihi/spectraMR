"""``BundleMultiEcho`` on the plane.

The owner reads the sibling files here, so the shell does too, through the native NIfTI reader
(``readers.native.read_nifti``, no second reader); the cast, the stack, ``n_echoes`` and the TE
check are the Rust stage ``transforms::project::multi_echo``. In a chain it is a Python step (the
reads are per subject). Bitwise on both backends. Not served: a scaled sibling under a float64
compute (the reader scales in float32, nibabel's ``get_fdata`` in float64), refused by name.
"""

from __future__ import annotations

from pathlib import Path

import torch

from spectramr.data.index.file_lookup import parse_echo_index_from_filename
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform
from spectramr.data.precision import active_precision
from spectramr.data.readers.native import read_nifti
from spectramr.data.readers.selector import Selector

__all__ = ["BundleMultiEcho", "parse_echo_index_from_filename"]


class _StackEchoes(Transform):
    """The stage that stacks the read echoes (not a transform of its own)."""

    _plane_stage = "BundleMultiEcho"

    def apply_transform(self, subject: Subject) -> Subject:
        raise TypeError("_StackEchoes runs only through BundleMultiEcho")


_STACK = _StackEchoes()


class BundleMultiEcho(Transform):
    """``complex_channels``: an echo is two channels, its real and its imaginary part."""

    def __init__(
        self,
        echo_axis_in: int = 3,
        validate_metadata: bool = True,
        complex_channels: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.echo_axis_in = echo_axis_in
        self.validate_metadata = validate_metadata
        self.complex_channels = complex_channels

    def apply_transform(self, subject: Subject) -> Subject:
        compute = active_precision().compute
        echoes = []
        paths = subject.get("sibling_echo_paths")
        if isinstance(paths, (list, tuple)) and len(paths) > 0:
            for path in paths:
                record = read_nifti(Path(str(path)), Selector(), None)
                if record.attrs.get("scaling_applied") and compute != torch.float32:
                    raise ValueError(
                        f"BundleMultiEcho: {path} is scaled (scl_slope/scl_inter) and the compute "
                        f"dtype is {compute}; the native reader scales in float32, so a float64 "
                        "compute of a scaled echo is not served"
                    )
                x = record.array.permute(*range(record.array.dim() - 1, -1, -1))
                # Fortran-ordered reads reverse to a C array without a copy; anything else is copied.
                echoes.append(x if x.is_contiguous() else x.contiguous())
        metadata = subject.get("acquisition_metadata")
        te = metadata.get("TE") if isinstance(metadata, dict) else None
        per_echo = 2 if self.complex_channels else 1
        overrides = {
            "echoes": echoes,
            "compute": str(compute).removeprefix("torch."),
            "te_len": per_echo * len(te) if isinstance(te, list) else None,
            "validate": self.validate_metadata,
        }
        out = native.plane_stage_apply(_STACK, subject, overrides)
        if "n_echoes" in out:
            out["n_echoes"] //= per_echo
        return out
