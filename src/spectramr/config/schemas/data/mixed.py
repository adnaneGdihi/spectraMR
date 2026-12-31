"""``data.mixed``: a training run that draws batches from real scans as well as simulated ones."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.real_sessions import RealSessionsSchema
from spectramr.config.schemas.data.scanner_twin_grid import pair as twin_grid
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.session_files import SessionFilesSchema, check_session_files
from spectramr.config.schemas.data.simulated_input import (
    SimulatedInputSchema,
    check_simulated_input,
    simulated_pixel,
)

__all__ = ["PAIRED_ROUTE", "MixedDataConfigSchema", "check_mixed", "real_data_config"]

#: Routes whose training batch is the multi-coil k-space a simulated scan is served as.
REAL_ROUTES = ("m4raw",)
#: The route of measured pairs of images, beside scans with a ``target_scan``.
PAIRED_ROUTE = "nifti_paired"


class MixedDataConfigSchema(BaseModel):
    """The real side of a mixed run; the enclosing ``data`` block is the simulated side."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    real_share: float = Field(
        gt=0.0,
        lt=1.0,
        description="Share of an epoch's training batches that hold real scans, rounded to a whole "
        "number of batches (at least one). Each batch holds one side only.",
    )
    real: dict[str, Any] | None = Field(
        None,
        description="A complete data block, read as data is, that serves the real training scans "
        "beside item: scan. Its validation and test records are kept out of training; the "
        "validation records are scored with validate_real.",
    )
    real_sessions: RealSessionsSchema | None = Field(
        None,
        description="Measured multi-contrast sessions beside item: session. Exactly one of real, "
        "real_sessions and session_files.",
    )
    session_files: SessionFilesSchema | None = Field(
        None,
        description="Session files beside item: session, for example those serve --save-sessions "
        "kept. A file without a reference has no image target.",
        json_schema_extra=LATE,
    )

    allow_different_line_axes: bool = Field(
        False,
        description="Mix scans whose lines step along different axes of the k-space, so that they "
        "alias in different directions; refused otherwise.",
    )

    validate_real: bool = Field(
        False,
        description="Score held-out real records too, in a second validation pass whose metrics "
        "are val_real_*. real: its validation split. real_sessions: validation_manifest.",
    )

    simulated_input: SimulatedInputSchema | None = Field(
        None,
        description="real of measured image pairs: a drawn share of its training slices gets a new "
        "SIMULATED low-field input made from the measured target.",
        json_schema_extra=LATE,
    )

    @model_validator(mode="after")
    def _one_side(self) -> MixedDataConfigSchema:
        if sum(s is not None for s in (self.real, self.real_sessions, self.session_files)) != 1:
            raise ValueError("data.mixed needs exactly one of real, real_sessions and session_files")
        if self.session_files is not None and self.validate_real:
            raise ValueError("data.mixed.validate_real is not read beside data.mixed.session_files")
        if self.simulated_input is not None and self.real is None:
            raise ValueError("data.mixed.simulated_input is read beside data.mixed.real only")
        sessions = self.real_sessions
        if sessions and self.validate_real != (sessions.validation_manifest is not None):
            raise ValueError(
                "data.mixed.validate_real and data.mixed.real_sessions.validation_manifest are "
                "declared together"
            )
        return self


def real_data_config(data: Any) -> Any:
    """``data.mixed.real`` as a data config of its own."""
    schema = type(data)
    if unknown := sorted(set(data.mixed.real) - set(schema.model_fields)):
        raise ValueError(f"data.mixed.real has unknown keys {unknown}")
    return schema.model_validate(data.mixed.real)


def check_mixed(data: Any) -> None:
    """Refuse the two declarations one training loop cannot serve together."""
    if data.mixed is None:
        return
    if data.mixed.real is None:
        _check_sessions(data)
        return
    if data.dataset_type != "scanner_twin" or data.scanner_twin.item != "scan":
        raise ValueError(
            "data.mixed adds real scans to dataset_type 'scanner_twin' with scanner_twin.item "
            f"'scan', got {data.dataset_type!r} with item {data.scanner_twin.item!r}"
        )
    real = real_data_config(data)
    if real.dataset_type == PAIRED_ROUTE:
        _check_pairs(data, real)
    elif not data.domain.output.serves_kspace:
        raise ValueError("data.mixed serves k-space on both sides: set data.domain.output: kspace")
    elif real.dataset_type not in REAL_ROUTES:
        raise ValueError(
            f"data.mixed.real.dataset_type {real.dataset_type!r} is not one of {[*REAL_ROUTES, PAIRED_ROUTE]}"
        )
    check_simulated_input(data, real, real.dataset_type == PAIRED_ROUTE)
    for name, asked in (
        ("multi_domain", real.multi_domain.enabled or data.multi_domain.enabled),
        ("groups", bool(real.groups.required_axes or data.groups.required_axes)),
        ("enable_test_split", real.enable_test_split),
    ):
        if asked:
            raise ValueError(f"data.mixed.real does not combine with {name}")
    for name, own, other in (
        ("loader.batch_size", data.loader.batch_size, real.loader.batch_size),
        ("precision.mode", data.precision.mode, real.precision.mode),
        ("domain.target_channels", data.domain.target_channels, real.domain.target_channels),
    ):
        if own != other:
            raise ValueError(f"data.mixed.real.{name} is {other}, and data.{name} is {own}")


def _check_pairs(data: Any, real: Any) -> None:
    """Refuse measured pairs whose slices would not be the view and grid of the simulated ones."""
    twin, steps = data.scanner_twin, [t.name for t in real.processing.transforms]
    if twin.target_scan is None or data.domain.output.serves_kspace:
        raise ValueError(
            "data.mixed.real of dataset_type nifti_paired holds images at two fields: declare "
            "data.scanner_twin.target_scan and data.domain.output: image"
        )
    rows, columns = twin_grid(twin.matrix)
    pixel = simulated_pixel(twin)[::-1]
    grid, crop = (columns, rows), real.crop_or_pad
    held = tuple(crop.target_shape[:2]) if crop.enabled and crop.target_shape else None
    wanted = {
        "processing.transforms": (
            "canonical_orientation" in steps, "a list with canonical_orientation, which fixes the view",
        ),
        "sampling.enable_slice_2d": (real.sampling.enable_slice_2d, "true"),
        "crop_or_pad.target_shape": (held == grid, f"[{columns}, {rows}, slices], enabled: x, then y"),
        "resample.target_spacing": (
            real.resample.enabled and np.allclose((real.resample.target_spacing or (0, 0))[:2], pixel),
            f"[{pixel[0]:g}, {pixel[1]:g}, slice], enabled: the simulated pixel in mm, x, then y",
        ),
        "sampling.patch_size": (
            tuple(real.sampling.patch_size) == (*grid, 1), f"[{columns}, {rows}, 1]",
        ),
    }  # fmt: skip
    for name, (ok, want) in wanted.items():
        if not ok:
            raise ValueError(f"data.mixed.real.{name} must be {want}")


def _check_sessions(data: Any) -> None:
    """Refuse a session side the simulated side cannot share a training loop with."""
    sessions = data.mixed.real_sessions
    where = "data.mixed.real_sessions" if sessions else "data.mixed.session_files"
    if data.dataset_type != "scanner_twin" or data.scanner_twin.item != "session":
        raise ValueError(
            f"{where} adds measured sessions to dataset_type 'scanner_twin' with "
            f"scanner_twin.item 'session', got {data.dataset_type!r}"
        )
    if data.domain.output.serves_kspace:
        raise ValueError(f"{where} serves images: set data.domain.output: image")
    for name, asked in (("multi_domain", data.multi_domain.enabled), ("groups", bool(data.groups.required_axes))):
        if asked:
            raise ValueError(f"{where} does not combine with {name}")
    if sessions and data.scanner_twin.phase_encode_axis != -1 and not data.mixed.allow_different_line_axes:
        raise ValueError(
            "the measured sessions' lines are columns: set data.scanner_twin.phase_encode_axis: "
            "-1, or allow it with data.mixed.allow_different_line_axes: true"
        )
    if data.scanner_twin.target_protocol is not None:
        raise ValueError(f"{where} has no scan that is the target alone")
    if sessions is None:
        check_session_files(data)
        return
    names = [c.protocol for c in sessions.contrasts]
    (anatomy,) = data.scanner_twin.protocol_of
    if names != (expected := data.scanner_twin.protocol_of[anatomy]):
        raise ValueError(
            f"data.mixed.real_sessions.contrasts correspond to protocols {names}; the simulated "
            f"sessions hold {expected}, in that order"
        )
