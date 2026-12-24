"""fMRI, ISMRMRD and oracle-bSSFP ingestion blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FmriConfigSchema(BaseModel):
    """4-D BOLD series ingestion.

    Activated by ``dataset_type='fmri'``, which routes to
    :class:`~spectramr.data.plane.datasets.fmri_bold_series.FMRIBoldSeriesDataset` -- the
    only loader in the repo that keeps a time axis legible (frame order, frame
    count and TR ride on the Subject). ``dataset_type: nifti`` folds a 4-D
    volume's trailing axis into channels and drops those semantics, which is why
    ``axis_exposure`` annotates ``nifti`` as exposing no non-spatial axis and
    ``fmri`` as exposing ``TEMPORAL``.

    It is the temporal loader that lets ``mri_functional`` / ``mri_dynamic`` /
    ``mri_perfusion`` -- every regime whose ``required_axes`` is ``{TEMPORAL}`` --
    pass ``check_workflow_required_axes`` (issue #998).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(default=False, description="Master toggle for 4-D BOLD ingestion.")
    volume_glob: str = Field(
        default="**/*.nii*",
        description="Glob (under data_root) for the 4-D BOLD volumes.",
    )
    tr_seconds: float = Field(
        default=0.72,
        gt=0,
        description="Repetition time in seconds, carried on the Subject as ``tr`` "
        "so HRF/temporal strategies can read it. Previously reachable only as a "
        "FMRIVolumeDataset constructor default, with no way to set it from config.",
    )
    phase_encode_axis: int = Field(
        default=-2,
        description="Phase-encode axis index, carried on the Subject for the EPI "
        "distortion strategy.",
    )
    target_source: Literal["sibling"] | None = Field(
        default=None,
        description=(
            "How the arm's TARGET is obtained, and it must be DECLARED -- never "
            "inferred from another field's silence. 'sibling' pairs each volume "
            "with a companion file named by ``target_suffix`` (blip-up/blip-down "
            "opposite phase-encode polarity is the standard fMRI answer, and what "
            "topup/eddy consume). There is deliberately no 'self' option: with "
            "input == target, BeltramiEPIDistortionStrategy is minimised "
            "analytically at Delta_B0 = 0 (residual and mu_reg vanish together) "
            "and SpatiotemporalAdaptiveSFCRecon becomes the identity -- both "
            "train smoothly to a worthless answer. See "
            "TODO/inprogress/backlog_fmri_serving_path_2026_08_05.md #2."
        ),
    )
    target_suffix: str = Field(
        default="_target",
        description="Filename suffix identifying a 'sibling' target beside each "
        "input volume, e.g. sub-01_bold.nii -> sub-01_bold_target.nii.",
    )


#: The non-imaging ISMRMRD categories a reader may keep; the native reader knows the same ten.
IsmrmrdIncludeCategory = Literal[
    "noise",
    "calibration",
    "navigation",
    "phasecorr",
    "hpfeedback",
    "dummyscan",
    "rtfeedback",
    "surfacecoilcorrection",
    "phase_stabilization_reference",
    "phase_stabilization",
]


class IsmrmrdConfigSchema(BaseModel):
    """ISMRMRD measured-trajectory k-space ingestion (kasper monitored spiral).

    Activated by ``dataset_type='ismrmrd_kspace'``. Reconstructs from raw ISMRMRD
    acquisitions using the file's OWN measured trajectory (closing the
    ``trajectory_source='ismrmrd'`` branch ``BartKspaceDataset`` raises on) via the
    existing ``NUFFTForwardModel`` / NUFFT-owner DCF — never a new gridding path.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle for ISMRMRD measured-trajectory ingestion.",
    )
    im_size: list[int] | Literal["reconspace"] | None = Field(
        default=None,
        description="Recon image size [H, W]. None ⇒ taken from the ISMRMRD XML "
        "encodedSpace matrixSize; 'reconspace' ⇒ the reconSpace matrixSize (plane only).",
    )
    density_compensation: Literal["none", "iterative", "radial"] = Field(
        default="iterative",
        description="Density-compensation for the non-Cartesian adjoint. 'iterative' "
        "(Pipe-Menon) suits arbitrary spiral/non-Cartesian trajectories.",
    )
    trajectory_scale: float | Literal["reconspace"] = Field(
        default=6.283185307179586,  # 2*pi
        description="Multiplier applied to the stored trajectory to reach the "
        "torchkbnufft [-pi, pi] convention. 2*pi maps the common normalized "
        "[-0.5, 0.5] (1/FOV) ISMRMRD trajectory; 'reconspace' scales each axis by the "
        "reconSpace FOV/N in metres, for a trajectory stored in rad/m (plane only; it "
        "requires im_size 'reconspace' or the same matrix).",
    )
    emit_paired_trajectory: bool = Field(
        default=False,
        description="Emit both the measured trajectory (the primary file's) and "
        "the paired nominal trajectory (resolved via nominal_file_glob) as "
        "subject['trajectory_measured'] / subject['trajectory_nominal'], so a "
        "trajectory-recovery arm (vf_35) can supervise Δk against the measured "
        "deviation Δk_true = measured - nominal. The nominal files are excluded "
        "from the primary index by the same glob.",
    )
    nominal_file_glob: str | None = Field(
        default=None,
        description="Filename glob (e.g. '*nominal*') that BOTH excludes nominal "
        "files from the primary index AND resolves each measured file's paired "
        "nominal sibling. Required when emit_paired_trajectory=true.",
    )
    include: list[IsmrmrdIncludeCategory] = Field(
        default_factory=list,
        description="Non-imaging ISMRMRD categories to keep besides the imaging rows "
        "(noise, calibration, navigation, ...). Empty keeps imaging rows only.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "IsmrmrdConfigSchema":
        if self.enabled and isinstance(self.im_size, list) and len(self.im_size) != 2:
            raise ValueError("ismrmrd.im_size must be [H, W] (two ints) or null.")
        if len(set(self.include)) != len(self.include):
            raise ValueError(f"ismrmrd.include repeats a category: {self.include}.")
        if self.include and not self.enabled:
            raise ValueError("ismrmrd.include is set but ismrmrd.enabled is false (no-op).")
        if self.enabled and self.emit_paired_trajectory and not self.nominal_file_glob:
            raise ValueError(
                "ismrmrd.emit_paired_trajectory=true requires nominal_file_glob "
                "(e.g. '*nominal*') — no silent no-op (pitfall #15)."
            )
        return self


class OracleBssfpConfigSchema(BaseModel):
    """Phase-cycled bSSFP + analytical Hz B0 ingestion (oracle_bssfp, Plaehn 2025).

    Activated by ``dataset_type='oracle_bssfp'`` — the real-data Path A for the
    bSSFP→ΔB0 arm. Loads the EXTRACTED form: a real-interleaved phase-cycled stack
    NIfTI ``[H, W, 2N]`` (per ``stack_glob``) + a Hz B0 NIfTI (``b0_map``) carried
    as the real reference. The raw Siemens TWIX must be extracted/converted on the
    cluster first; a TWIX reader exists in-repo (``TwixStrategy``, over
    ``spectramr_io``) to decode the raw k-space, but this ingestion consumes the
    extracted NIfTI form and raises if those files are absent.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(default=False, description="Master toggle for oracle_bssfp ingestion.")
    stack_glob: str = Field(
        default="**/*bssfp*stack*.nii*",
        description="Glob (under data_root) for the real-interleaved [H,W,2N] "
        "phase-cycled-stack NIfTI files.",
    )
    b0_map: str | None = Field(
        default=None,
        description="Path to the analytical Hz B0 map NIfTI (relative to data_root "
        "or absolute) — carried as batch b0_map. Required when enabled.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "OracleBssfpConfigSchema":
        if self.enabled and not self.b0_map:
            raise ValueError(
                "oracle_bssfp.enabled=true requires b0_map (the real off-resonance "
                "field the run grades against)."
            )
        return self
