"""``data.scanner_twin.scan``: real magnitude scans as the objects the twin scans again."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = [
    "FitLimitsSchema",
    "SCAN_ANATOMIES",
    "ScanLabelsSchema",
    "ScanSourceSchema",
    "ScannedPatientsSchema",
    "check_scan",
]

_FROZEN = ConfigDict(extra="forbid", frozen=True)
#: The anatomies ``<anatomy>/scan`` can name.
SCAN_ANATOMIES = ("brain", "knee")
#: The keys each label source reads, besides ``source`` and ``contrast``.
_LABEL_KEYS = {
    "files": ("pattern", "names"),
    "clustering": ("order",),
    "model": ("model_type", "checkpoint", "sha256", "training_people", "names"),
}
if TYPE_CHECKING:
    Anatomy = str
    LabelSource = str
else:
    Anatomy = Literal[SCAN_ANATOMIES]
    LabelSource = Literal[tuple(_LABEL_KEYS)]


class ScanContrastSchema(BaseModel):
    """The protocol that made the images of one contrast; the headers are not read for it."""

    model_config = _FROZEN

    family: Literal["spin_echo", "gradient_echo", "inversion_recovery", "fast_spin_echo"]
    tr_ms: float = Field(gt=0)
    te_ms: float = Field(gt=0)
    flip_deg: float = Field(90.0, gt=0)
    refocus_deg: float = Field(180.0, gt=0)
    ti_ms: float | None = Field(None, gt=0)
    etl: int | None = Field(None, ge=1)
    esp_ms: float | None = Field(None, gt=0)


class ScanSourceSchema(BaseModel):
    """The records of one anatomy: a manifest v1, or a directory the crate scans by profile."""

    model_config = _FROZEN

    manifest: str | None = None
    root: str | None = None
    profile: str | None = None
    contrast_key: Literal["manifest", "acquisition"] = Field(
        "manifest",
        description="A record's contrast: the manifest's column, or the file's acquisition attribute.",
    )
    contrasts: dict[str, ScanContrastSchema] = Field(
        min_length=1, description="The contrasts used, each with the protocol that made it."
    )

    @model_validator(mode="after")
    def one_source(self) -> ScanSourceSchema:
        if (self.manifest is None) == (self.root is None and self.profile is None):
            raise ValueError("scanner_twin.scan.sources: give a manifest, or root and profile")
        if (self.root is None) != (self.profile is None):
            raise ValueError("scanner_twin.scan.sources: root and profile go together")
        return self


class ScanLabelsSchema(BaseModel):
    """Where the tissue labels of ``object: labels`` come from."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    source: LabelSource
    contrast: str = Field(description="The contrast that is segmented.")
    pattern: str | None = Field(
        None, description="files: a label NIfTI (row, column, slice) of {subject_id} or {file_id}."
    )
    names: list[str] | None = Field(
        None, description="files, model: the tissue of each label value or output channel."
    )
    order: list[Literal["csf", "cortical_grey", "white_matter"]] | None = Field(
        None, description="clustering: the three brain tissues from dim to bright in this contrast."
    )
    model_type: str | None = Field(None, description="model: a registered segmentation model.")
    checkpoint: str | None = None
    sha256: str | None = None
    training_people: list[str] | None = Field(
        None, description="model: the subjects the checkpoint was trained on; none may be scored."
    )

    @model_validator(mode="after")
    def keys_of_the_source(self) -> ScanLabelsSchema:
        every = {k for keys in _LABEL_KEYS.values() for k in keys}
        own = set(_LABEL_KEYS[self.source])
        given = {k for k in every if getattr(self, k) is not None}
        if missing := sorted(own - given):
            raise ValueError(f"scanner_twin.scan.labels.source {self.source} needs {missing}")
        if unread := sorted(given - own):
            raise ValueError(
                f"scanner_twin.scan.labels.source {self.source} does not read {unread}"
            )
        if self.order is not None and sorted(self.order) != [
            "cortical_grey",
            "csf",
            "white_matter",
        ]:
            raise ValueError("scanner_twin.scan.labels.order names each of the three tissues once")
        return self


class TissueValueSchema(BaseModel):
    """Effective relaxation times of one tissue at ``scan.field_t``, ms."""

    model_config = _FROZEN

    t1_ms: float = Field(gt=0)
    t2_ms: float = Field(gt=0)


class FitLimitsSchema(BaseModel):
    """What ``spectramr_io.measured_fit`` calls undetermined; unset: the library's value."""

    model_config = _FROZEN

    max_relative_std: float | None = Field(
        None, gt=0, description="Largest error bound of a fitted value, as a share of it (0.5)."
    )
    max_misfit: float | None = Field(
        None, gt=0, description="Largest squared misfit per contrast, in noise units (9)."
    )
    min_signal: float | None = Field(
        None, gt=0, lt=1, description="Least signal of the best contrast, of the density's (0.05)."
    )
    max_density: float | None = Field(
        None, gt=0, description="Largest density, of the 99th percentile of the head (2)."
    )


class ScannedPatientsSchema(BaseModel):
    """The patients of ``brain/scan`` and ``knee/scan``. Every acquisition of them is SIMULATED."""

    model_config = _FROZEN

    object: Literal["frozen", "labels", "fit"] = Field(
        description="frozen: the image is the object and only the scanner changes. labels: tissue "
        "classes and their values. fit: T1, T2 and density fitted to a person's contrasts."
    )
    field_t: float = Field(gt=0, description="Field of the source scans; other scans are left out.")
    sources: dict[Anatomy, ScanSourceSchema] = Field(min_length=1)
    probe_fraction: float = Field(0.1, gt=0, lt=1, description="Share of the people in probe.")
    heldout_fraction: float = Field(0.1, gt=0, lt=1, description="Share of the people held out.")
    slices: tuple[int, int] = Field(description="First and last slice an object is drawn from.")
    slice_mm: float = Field(5.0, gt=0, description="Slice thickness played by the sequence.")
    labels: ScanLabelsSchema | None = None
    tissue_values: dict[str, TissueValueSchema] | None = Field(
        None, description="labels: effective T1 and T2 per tissue; unset: the tissue table's."
    )
    fit_noise_fraction: float | None = Field(
        None, gt=0, lt=1, description="fit: noise per component, as a share of the 99th percentile."
    )

    fit_max_undetermined: float | None = Field(
        None,
        ge=0,
        le=1,
        description="fit: refuse an object with a larger undetermined share of the head.",
    )
    fit_limits: FitLimitsSchema | None = Field(
        None, description="fit: which voxels count as undetermined.", json_schema_extra=LATE
    )

    @model_validator(mode="after")
    def keys_of_the_object(self) -> ScannedPatientsSchema:
        for key, mode in (
            ("labels", "labels"),
            ("fit_noise_fraction", "fit"),
            ("fit_max_undetermined", "fit"),
        ):
            if (getattr(self, key) is not None) != (self.object == mode):
                raise ValueError(f"scanner_twin.scan.{key} is read by object: {mode}, and needed")
        if self.fit_limits is not None and self.object != "fit":
            raise ValueError("scanner_twin.scan.fit_limits is read by object: fit")
        if self.tissue_values is not None and self.object != "labels":
            raise ValueError("scanner_twin.scan.tissue_values is read by object: labels")
        if self.probe_fraction + self.heldout_fraction >= 1:
            raise ValueError(
                "scanner_twin.scan: probe and held-out shares leave no training person"
            )
        if not 0 <= self.slices[0] <= self.slices[1]:
            raise ValueError(f"scanner_twin.scan.slices must be 0 <= first <= last: {self.slices}")
        for anatomy, source in self.sources.items():
            if self.object == "frozen" and len(source.contrasts) != 1:
                raise ValueError(
                    f"scanner_twin.scan: object: frozen keeps one contrast; {anatomy} names "
                    f"{sorted(source.contrasts)}"
                )
            if self.object == "fit" and len(source.contrasts) < 2:
                raise ValueError(f"scanner_twin.scan: object: fit needs contrasts of {anatomy}")
            if self.labels is None:
                continue
            if self.labels.contrast not in source.contrasts:
                raise ValueError(
                    f"scanner_twin.scan.labels.contrast {self.labels.contrast!r} is not in "
                    f"sources.{anatomy}.contrasts"
                )
            if self.labels.source == "clustering" and anatomy != "brain":
                raise ValueError("scanner_twin.scan.labels.source clustering knows the brain only")
        return self


def check_scan(config: Any) -> None:
    """The ``<anatomy>/scan`` patients and the block behind them are declared together."""
    named = sorted(p.split("/")[0] for p in config.patients if p.split("/")[1:2] == ["scan"])
    if any(len(p.split("/")) != 2 for p in config.patients if p.split("/")[1:2] == ["scan"]):
        raise ValueError("scanner_twin.patients: a scan class has no stage")
    declared = [] if config.scan is None else sorted(config.scan.sources)
    if named != declared:
        raise ValueError(
            f"scanner_twin.scan.sources {declared} must be the anatomies of the patients "
            f"<anatomy>/scan: {named}"
        )
    if config.scan is None:
        return
    if config.measured is not None:
        raise ValueError("scanner_twin: declare measured or scan, not both")
    fields = {s.field_t or config.field_t for s in config.scanners.values()}
    retargets = config.scan.object == "labels" and config.scan.tissue_values is None
    if not retargets and fields != {config.scan.field_t}:
        raise ValueError(
            f"scanner_twin: scanner fields {sorted(fields)} differ from scan.field_t "
            f"{config.scan.field_t}: only object: labels with table values changes the field"
        )
