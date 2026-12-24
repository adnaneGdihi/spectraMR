"""BIDS, PNG and field-reference paired-ingestion blocks."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BidsPairedConfigSchema(BaseModel):
    """BIDS low-field/high-field paired-NIfTI ingestion — spec E5.

    Activated by ``dataset_type='bids_paired'``. Indexes a BIDS tree with two
    field-strength subtrees (default ``64mT_data`` / ``3T_data``) and pairs by
    (subject, contrast) for low-field → high-field domain adaptation. A contrast
    present in only one field is excluded — never paired with a fabricated
    partner (pitfall #9).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False, description="Master toggle for BIDS paired-field ingestion."
    )
    low_field_dir: str = Field(
        default="64mT_data",
        description="Name of the low-field subtree directory (the input domain).",
    )
    high_field_dir: str = Field(
        default="3T_data",
        description="Name of the high-field subtree directory (the target domain).",
    )
    contrasts: list[str] = Field(
        default_factory=lambda: ["T1w", "T2w", "FLAIR"],
        description="BIDS suffixes to pair (e.g. T1w/T2w/FLAIR). Only contrasts "
        "present in BOTH fields for a subject are kept.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "BidsPairedConfigSchema":
        if not self.enabled:
            return self
        if not self.contrasts:
            raise ValueError("bids_paired.enabled=true requires a non-empty contrasts list.")
        if self.low_field_dir == self.high_field_dir:
            raise ValueError(
                "bids_paired.low_field_dir and high_field_dir must differ "
                f"(both are {self.low_field_dir!r})."
            )
        return self


class PngPairedConfigSchema(BaseModel):
    """Paired-PNG super-resolution ingestion — spec brats_sr.

    Activated by ``dataset_type='png_paired'``. Pairs a low-res/undersampled PNG
    directory (``lr_dir``, default ``A_LRSI``) against a high-res/fully-sampled
    one (``hr_dir``, default ``A_HRSI``) by common filename; an optional
    ``lesion_dir`` carries a segmentation map. A filename present in only one
    field is excluded — never fake-paired (pitfall #9).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(default=False, description="Master toggle for paired-PNG ingestion.")
    lr_dir: str = Field(
        default="A_LRSI",
        description="Low-res / undersampled PNG directory (the model input).",
    )
    hr_dir: str = Field(
        default="A_HRSI",
        description="High-res / fully-sampled PNG directory (the target).",
    )
    lesion_dir: str | None = Field(
        default=None,
        description="Optional lesion-/segmentation-map PNG directory; attached as "
        "a tio.LabelMap when a matching filename exists.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "PngPairedConfigSchema":
        if self.enabled and self.lr_dir == self.hr_dir:
            raise ValueError(
                f"png_paired.lr_dir and hr_dir must differ (both are {self.lr_dir!r})."
            )
        return self


class FieldRefConfigSchema(BaseModel):
    """NIfTI field-reference ingestion (kasper / traveling_heads).

    Activated by ``dataset_type='field_ref'``. Pairs each anatomy NIfTI
    (``anatomy_glob``) with a real field map (``b0_map`` and/or ``b1_map``, paths
    relative to ``data_root`` or absolute) carried on the batch for the VF
    real-reference field-scoring seam — the derivation-free counterpart to BART
    ``b0_from_echo`` / ``b1_from_dam`` (the map is already in Hz / efficiency).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False, description="Master toggle for NIfTI field-reference ingestion."
    )
    anatomy_glob: str = Field(
        default="**/*.nii",
        description="Glob (under data_root) for the anatomy NIfTI files (the VF target).",
    )
    b0_map: str | None = Field(
        default=None,
        description="Path to a real B0 map NIfTI (Hz), relative to data_root or "
        "absolute — carried as batch b0_map.",
    )
    b1_map: str | None = Field(
        default=None,
        description="Path to a real B1+ map NIfTI (efficiency) — carried as batch b1_map.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "FieldRefConfigSchema":
        if self.enabled and self.b0_map is None and self.b1_map is None:
            raise ValueError(
                "field_ref.enabled=true requires b0_map and/or b1_map (the real "
                "field the run grades against)."
            )
        return self
