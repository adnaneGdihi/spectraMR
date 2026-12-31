"""Quantitative-map and phase-contrast blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .map_names import QuantitativeInputMap, QuantitativeMap

AcquisitionMetadataSource = Literal[
    "bids_json",  # Sibling .json sidecars (BIDS-style)
    "dicom",  # DICOM headers (TE = DICOM tag (0018, 0081), etc.)
    "h5_attrs",  # HDF5 root attributes (FastMRI-style)
    "ismrmrd_header",  # ISMRMRD XML header of an .h5 (M4Raw)
    "yaml_inline",  # Explicit dict on the config (smoke / synthetic / unit-test)
]


class QuantitativeConfigSchema(BaseModel):
    """Quantitative parameter-map ingestion (T1 / T2 / PD / ...).

    When ``enabled=true``, :class:`~spectramr.data.plane.datasets.quantitative.
    QuantitativeMapDataset` yields a Subject that collates to::

        {
            "input":  Tensor[B, C_in, X, Y, Z],   # stacked ``input_paths``
            "target": Tensor[B, C_out, X, Y, Z],  # ``target_maps``, in order
            "t1":     Tensor[B, 1, X, Y, Z],      # if "t1" in target_maps
            "t2":     Tensor[B, 1, X, Y, Z],
            "pd":     Tensor[B, 1, X, Y, Z],
        }

    Under ``units: physical`` the maps are served as the file stores them. The
    losses, metrics and fits read T1, T2 and T2* in ms, R2* in 1/ms, ADC in
    mm²/s, susceptibility (chi) and its input field map in ppm, B1 as achieved over
    nominal flip angle, PD and FA unitless 0-1, CBF in ml/100g/min, arterial transit
    time (att) in s, MTR and MTsat in percent, R1 in 1/s, the water line (shift) in ppm,
    mtr_asym, amide and noe as fractions of S0, temperature change in degC with one
    volume per frame. A file in another unit (vendor ADC maps usually are, BIDS R2* maps
    are in 1/s and TB1 maps in percent) is converted before it is indexed.
    The dataset does NOT rescale to [-1, 1] — Bloch-aware losses need physical
    magnitudes.

    Used by:

    - Bloch consistency losses (``models/losses/bloch_consistency_loss.py``)
    - Parameter-map generators
    - Quantitative-MRI eval campaigns (per-map PSNR / RMSE)

    The batch carries ``input`` and ``target`` (the declared maps, stacked in
    ``target_maps`` order), the two canonical keys ``BatchAdapter.from_dict``
    requires.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, no parameter maps are loaded "
        "or emitted on the batch (preserves pre-Phase-4b behavior).",
    )
    target_maps: list[QuantitativeMap] = Field(
        default_factory=list,
        description="Which parameter maps to load and emit on every batch. "
        "Each entry yields a separate dict key in the batch.",
    )
    map_paths: dict[str, str] = Field(
        default_factory=dict,
        description="Optional explicit path template per map (e.g. "
        "{'t1': '{subject}/{session}/anat/{subject}_{session}_T1map.nii.gz'}). "
        "When absent, the dataset falls back to glob-by-suffix.",
    )
    units: Literal["physical", "normalized"] = Field(
        default="physical",
        description="``physical`` keeps maps in SI-derived units (ms, mm²/s); "
        "``normalized`` z-scores or min-max scales for visualization. "
        "Bloch losses require ``physical``.",
    )
    input_source: Literal["contrasts", "maps"] | None = Field(
        default=None,
        description="What each record's ``input_paths`` actually are, and "
        "therefore whether ``input`` and ``target`` are the same tensor. "
        "``contrasts``: separate weighted images (T1w/T2w/PDw) the maps are "
        "predicted from -- the parameter-mapping task, input != target. "
        "``maps``: the input_paths ARE the target maps, so input == target -- "
        "correct for generative modelling of the map distribution (a diffusion "
        "strategy noises the target itself), and what "
        "scripts/data/build_nist_mrf_manifest.py emits. There is no default: "
        "the two are indistinguishable from the config alone, and guessing "
        "``contrasts`` on a maps-style manifest silently trains the identity.",
    )
    input_maps: list[QuantitativeInputMap] = Field(
        default_factory=list,
        description="Measured maps handed to the fit beside the images: b1 (achieved over nominal "
        "flip angle), t1 (ms), m0 (in the images' units), shift (the water line, ppm) and "
        "drift_reference (nonzero where tissue is not heated, for the solver's drift_order). "
        "Every record names each one's file under map_paths; a voxel without a finite value "
        "reads 0, and without a finite shift is not valid.",
    )
    input_holds: Literal["magnitude", "signed", "complex"] = Field(
        default="magnitude",
        description="What the numbers of ``input_paths`` say of the signal. ``signed``: real "
        "values with the signal's sign, such as ASL difference images, or magnitudes of a signal "
        "that is never negative. ``complex``: magnitudes whose phase (rad) each record lists under "
        "``phase_paths``, one file per input path; ``input`` then holds real and imaginary "
        "channels in turn, twice as many as there are images. A fit that needs a sign or a phase "
        "the images do not hold is refused.",
    )
    voxel_size_mm: tuple[float, float, float] | None = Field(
        default=None,
        description="Voxel size (row, column, slice) of the volumes. Required with the target map "
        "chi, whose records must state the same one; refused without it.",
    )
    field_direction: tuple[float, float, float] | None = Field(
        default=None,
        description="Unit vector of B0 along (row, column, slice) of the stored volumes. Required "
        "with the target map chi, whose records must state the same one; refused without it.",
    )

    @model_validator(mode="after")
    def validate_field_geometry(self) -> "QuantitativeConfigSchema":
        """A susceptibility map needs both; no other map reads them."""
        stated = [k for k in ("voxel_size_mm", "field_direction") if getattr(self, k) is not None]
        if "chi" not in self.target_maps:
            if stated:
                raise ValueError(f"quantitative.{stated} are read for the target map chi only.")
            return self
        if len(stated) < 2:
            raise ValueError(
                "quantitative.target_maps: [chi] requires quantitative.voxel_size_mm and "
                "quantitative.field_direction, both (row, column, slice)."
            )
        if self.target_maps != ["chi"]:
            raise ValueError("quantitative.target_maps: chi is the only map of its arm.")
        if self.input_source == "maps" or self.units != "physical":
            raise ValueError("quantitative: chi needs input_source: contrasts and units: physical.")
        if not all(v > 0 for v in self.voxel_size_mm):
            raise ValueError(f"quantitative.voxel_size_mm must be positive: {self.voxel_size_mm}.")
        if abs(sum(v * v for v in self.field_direction) - 1.0) > 1e-3:
            raise ValueError(
                f"quantitative.field_direction must be a unit vector: {self.field_direction}."
            )
        return self

    @model_validator(mode="after")
    def validate_input_holds(self) -> "QuantitativeConfigSchema":
        """Only measured images have a sign or a phase to state."""
        if self.input_holds != "magnitude" and (
            not self.enabled
            or self.input_source != "contrasts"
            or self.units != "physical"
            or "chi" in self.target_maps
        ):
            raise ValueError(
                f"quantitative.input_holds: {self.input_holds} needs enabled: true, input_source: "
                "contrasts and units: physical, and is not read for the target map chi."
            )
        return self

    @model_validator(mode="after")
    def validate_input_maps(self) -> "QuantitativeConfigSchema":
        """An input map is a measurement of its own, in physical units, and never the target."""
        if not self.input_maps:
            return self
        if len(set(self.input_maps)) < len(self.input_maps):
            raise ValueError(f"quantitative.input_maps repeats a map: {self.input_maps}.")
        if both := sorted(set(self.input_maps) & set(self.target_maps)):
            raise ValueError(
                f"quantitative.input_maps and target_maps both name {both}: the fit would read "
                "the map it is scored on."
            )
        if "chi" in self.target_maps:
            raise ValueError("quantitative.input_maps: no method for chi reads one.")
        if not self.enabled or self.input_source != "contrasts" or self.units != "physical":
            raise ValueError(
                "quantitative.input_maps needs enabled: true, input_source: contrasts and "
                "units: physical."
            )
        return self

    @model_validator(mode="after")
    def validate_target_maps_when_enabled(self) -> "QuantitativeConfigSchema":
        if self.enabled and not self.target_maps:
            raise ValueError(
                "quantitative.enabled=true requires quantitative.target_maps "
                "to be a non-empty list (e.g. ['t1', 't2', 'pd'])."
            )
        return self

    @model_validator(mode="after")
    def validate_input_source_is_declared(self) -> "QuantitativeConfigSchema":
        """Refuse to infer input==target from the shape of the index."""
        if self.enabled and self.input_source is None:
            raise ValueError(
                "quantitative.enabled=true requires an explicit "
                "quantitative.input_source. Use 'contrasts' when input_paths "
                "are weighted images the maps are predicted from, or 'maps' "
                "when input_paths ARE the target maps (generative modelling "
                "of the map distribution; what build_nist_mrf_manifest.py "
                "writes). QuantitativeMapDataset enforces the declaration "
                "against the index, so a mislabelled manifest raises instead "
                "of quietly training input -> input."
            )
        return self


class PhaseContrastConfigSchema(BaseModel):
    """Phase-contrast / 4D-flow velocity encoding (regime: ``mri_flow``).

    NOTE ON THE NAME. This is phase-contrast MRI, **not** flow matching. In this
    repository "flow" overwhelmingly means rectified/normalising flow —
    ``training.flow`` is already taken by ``FlowConfig`` (an ODE sampler), and
    there are ``models/blocks/flow/``, ``flow_matching_losses.py``,
    ``rectified_flow_strategy.py`` and ``field_flow_strategy.py``. This block is
    named for its physics, matching the registered ``phase_contrast`` signal model
    and ``PhaseContrastVelocityLoss``, so the two can never be confused.

    When ``enabled=true`` the dataset yields a batch dict like::

        {
            "input":       Tensor[B, 4, H, W],   # 4-point encoded phases (ref,x,y,z)
            "target":      Tensor[B, 3, H, W],   # (vx, vy, vz), PHYSICAL units (m/s)
            "inlet_mask":  Tensor[B, 1, H, W],   # only if flux_conservation
            "outlet_mask": Tensor[B, 1, H, W],   # only if flux_conservation
        }

    The velocity field IS this arm's target, so it rides the canonical ``target``
    key — ``BatchAdapter.from_dict`` raises without one, so a batch that spelled
    it only ``velocity`` could not traverse the normal pipeline at all.
    ``velocity`` is accepted as an explicit alias and takes precedence. Either
    way the strategy enforces a 3-component shape, so pointing a flow arm at a
    magnitude-image dataset fails loudly instead of grading velocity against an
    image (pitfall #18).

    Velocity is emitted in m/s and is NOT rescaled to [-1, 1]: the encoding
    ``phi = pi * v / venc`` and the ``|v| > venc`` unwrap hinge are only
    meaningful in physical units (cf. ``QuantitativeConfigSchema.units``).

    Used by: ``PhaseContrastFlowStrategy``, ``models/losses/flow_losses.py``,
    ``core/metrics/flow_metrics.py``.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False the block is inert and no "
        "velocity encoding is loaded or emitted.",
    )
    venc: float = Field(
        default=1.0,
        gt=0,
        description="Velocity-encoding value (m/s). Sets phi = pi*v/venc, so "
        "|v| > venc phase-wraps. Must match the acquisition.",
    )
    encoding_scheme: Literal["four_point_reference", "two_point"] = Field(
        default="four_point_reference",
        description="Velocity-encoding scheme: a reference and three directions, or a "
        "reference and one (two_point, served by dataset_type scanner_twin and read by "
        "phase_contrast_recon). Sizes encodings and directions through "
        "flow_encoding.encoding_directions. A closed Literal, so 'hadamard' "
        "raises at config load rather than silently degrading (pitfall #9).",
    )
    through_plane_axis: Literal["x", "y", "z"] = Field(
        default="z",
        description="Which velocity component is through-plane, for the flux-conservation term.",
    )
    voxel_area: float = Field(
        default=1.0,
        gt=0,
        description="In-plane voxel area (mm^2) for the flux integral. It lives "
        "here rather than on the loss because ThroughPlaneFluxConservationLoss "
        "has no __init__, so the LossBuilder cannot set it — the strategy "
        "threads it through per call.",
    )
    flux_conservation: bool = Field(
        default=False,
        description="Enable the inlet/outlet flux-conservation term. Requires "
        "the dataset to emit inlet_mask and outlet_mask.",
    )

    @model_validator(mode="after")
    def validate_flux_requires_enabled(self) -> "PhaseContrastConfigSchema":
        if self.flux_conservation and not self.enabled:
            raise ValueError(
                "phase_contrast.flux_conservation=true requires "
                "phase_contrast.enabled=true — the block is otherwise inert and "
                "the flux term would silently never fire."
            )
        return self
