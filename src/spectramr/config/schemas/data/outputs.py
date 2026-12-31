"""Writer-output blocks for the infer route."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

WriterFormat = Literal["nifti", "h5", "npy", "dicom"]

OutputDtype = Literal["float32", "float16", "int16", "uint16"]


class OutputChannelSchema(BaseModel):
    """Per-channel naming + denormalization for multi-channel inference.

    Used when the model emits a (B, C, ...) tensor and each channel
    needs to land on disk as a separately-named, separately-scaled
    artifact. Index in the parent list = channel index.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    name: str = Field(
        ...,
        description="Filename suffix and identity (e.g. 't1', 't2', 'pd', "
        "'lr_pred', 'magnitude'). The OutputWriter uses this to name the "
        "per-channel file.",
    )
    scale: float = Field(
        default=1.0,
        description="Multiplicative factor applied at write time "
        "(post-denorm value = raw_value * scale + offset). For physical "
        "units (T1 in ms, T2 in ms, PD in [0,1]), set the scale that "
        "inverts the train-time normalization for THIS channel.",
    )
    offset: float = Field(
        default=0.0,
        description="Additive offset applied at write time (post = raw * scale + offset).",
    )
    dtype: OutputDtype = Field(
        default="float32",
        description="On-disk dtype. ``int16``/``uint16`` clip after "
        "scale+offset — useful for DICOM-compatible 16-bit storage.",
    )
    label_measures: bool = Field(
        default=False,
        description="The channel is a label map: write the volume, surface and extents of every "
        "label beside it as ``<file>_measures.json``. Needs an integer dtype, no scale or offset.",
    )

    @model_validator(mode="after")
    def validate_label_map(self) -> "OutputChannelSchema":
        changed = self.scale != 1.0 or self.offset != 0.0
        if self.label_measures and (changed or self.dtype not in ("int16", "uint16")):
            raise ValueError(
                f"output channel {self.name!r}: label_measures reads whole-number labels; set dtype "
                "int16 or uint16 and leave scale and offset at their defaults."
            )
        return self


class MultiChannelOutputSchema(BaseModel):
    """Output discipline for multi-channel models (Phase 4b / 4d).

    When enabled, the inference writer splits the channel axis of the
    output tensor into separately-named files, applying per-channel
    scale/offset/dtype. When disabled (default), the writer treats the
    output as a single intensity volume (legacy behavior).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, legacy single-channel "
        "write path is used (preserves pre-Phase-4d behavior).",
    )
    channels: list[OutputChannelSchema] = Field(
        default_factory=list,
        description="Ordered per-channel write specs. Index = output tensor channel index.",
    )

    @model_validator(mode="after")
    def validate_channels_when_enabled(self) -> "MultiChannelOutputSchema":
        if self.enabled and not self.channels:
            raise ValueError(
                "output.multi_channel.enabled=true requires a non-empty "
                "output.multi_channel.channels list."
            )
        return self


class TemporalOutputSchema(BaseModel):
    """Output discipline for cine 4D inference (Phase 4c / 4d).

    This block declares the on-disk shape of a frame-ordered cine
    volume — frame-axis position + filename pattern.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, frame-aware writing is "
        "skipped (preserves pre-Phase-4d behavior).",
    )
    frame_axis_out: Literal[0, 1, 2, 3] = Field(
        default=3,
        description="Which axis of the on-disk tensor holds the frame index. "
        "ACDC NIfTI 4D convention is axis 3 (last).",
    )
    preserve_frame_order: bool = Field(
        default=True,
        description="When True, the writer reads ``subject['frame_order']`` "
        "and permutes the output so frames are emitted in original index "
        "order. The aggregator already restores order — leave True unless "
        "you have a non-standard frame source.",
    )


class ModeOutputSchema(BaseModel):
    """Aggregated inference output config (under ``modes.infer.output``)."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    format: WriterFormat = Field(
        default="nifti",
        description="On-disk format. ``nifti`` is the default for 3D/4D "
        "anatomical data; ``h5`` for k-space / multi-coil intermediates; "
        "``npy`` for fastest IO when the consumer is internal; ``dicom`` for a "
        "folder per volume of 16-bit MR slices marked as derived and not for "
        "clinical use, which needs the input's geometry.",
    )
    filename_template: str = Field(
        default="{subject_id}_{name}",
        description="Filename pattern (without extension). Supported "
        "placeholders: ``{subject_id}``, ``{file_id}``, ``{name}`` "
        "(per-channel name), ``{idx}`` (sample index).",
    )
    dicom_identity: Literal["none", "source"] = Field(
        default="none",
        description="``format: dicom`` only. ``none`` copies nothing that identifies the patient "
        "of a DICOM input: patient, dates, physician and accession number are empty, and study and "
        "frame of reference are new; geometry and timing are kept. ``source`` copies patient, "
        "study and frame of reference from the input's files, so the output is as identifying as "
        "they are.",
    )
    multi_channel: MultiChannelOutputSchema = Field(
        default_factory=MultiChannelOutputSchema,
        description="Per-channel naming + denormalization. See :class:`MultiChannelOutputSchema`.",
    )
    temporal: TemporalOutputSchema = Field(
        default_factory=TemporalOutputSchema,
        description="Frame-ordered cine output. See :class:`TemporalOutputSchema`.",
    )

    @model_validator(mode="after")
    def _dicom_holds_volumes(self) -> "ModeOutputSchema":
        if self.format != "dicom" and self.dicom_identity != "none":
            raise ValueError(
                f"output.dicom_identity: {self.dicom_identity} needs output.format: dicom, not "
                f"{self.format}."
            )
        if self.format == "dicom" and self.temporal.enabled:
            raise ValueError(
                "output.format: dicom writes one series per 3-D volume; output.temporal needs "
                "nifti, h5 or npy."
            )
        return self
