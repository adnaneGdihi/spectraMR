"""BART dimension-role table and block."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Allowed semantic roles for a BART dimension. BART arrays are a fixed 16-element
# hypercube whose dims carry no labels, so the role of each non-singleton dim is
# declared explicitly per dataset (the loader never guesses — pitfalls #9 / #15).
# The order is the canonical leading→trailing axis order of the k-space tensor (spatial
# roles last); the dataset and the plane options read it from here.
BART_ROLE_ORDER: tuple[str, ...] = (
    "coil",  # receive channels
    "echo",  # multi-echo / contrast index (TE)
    "flip",  # flip-angle index (e.g. double-angle B1 mapping: 2 flips)
    "frame",  # cardiac / temporal frame (cine, real-time)
    "repetition",  # signal averages / repetitions
    "slice",  # 2D slice index
    "map",  # ESPIRiT map / sensitivity set
    "readout",  # frequency-encode / radial-spiral readout samples
    "phase",  # Cartesian phase-encode 1
    "phase2",  # Cartesian phase-encode 2 (3D)
    "spoke",  # non-Cartesian readout index (radial spokes / spiral interleaves)
)
_BART_DIM_ROLES = frozenset(BART_ROLE_ORDER)


class BartConfigSchema(BaseModel):
    """BART ``.cfl``/``.hdr`` (non-Cartesian / multi-coil) k-space ingestion — spec E2.

    Activated by ``dataset_type='bart_kspace'``. BART stores a complex array as a
    16-element hypercube whose dimensions are *unlabeled*; the same role lands in
    different dim slots across datasets (e.g. readout is dim0 in
    ``cardiac_radial_ir_flash`` but dim1 in ``multiecho_radial_b0_r2star``). The
    loader therefore refuses to infer roles — each non-singleton dim's meaning is
    declared per dataset in ``bart_dim_map`` and validated here (raise on unknown
    role / out-of-range index / duplicate slot). The resolved map is stamped into
    run provenance.

    The reader (``BartCflStrategy``) returns the raw complex array + dim vector;
    this config tells the ``BartKspaceDataset`` how to canonicalize it and, for
    non-Cartesian sampling, how to obtain the trajectory + density compensation
    (feeding the existing ``NUFFTForwardModel`` / ``RadialDCF`` — never a new
    gridding implementation).
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, no BART ingestion occurs.",
    )
    bart_dim_map: dict[str, int] = Field(
        default_factory=dict,
        description="Maps a semantic role (readout/phase/coil/echo/frame/spoke/"
        "slice/...) to its BART dimension index (0-15). Declared per dataset; "
        "required when enabled.",
    )
    sampling: Literal["cartesian", "radial", "spiral", "non_cartesian"] = Field(
        default="cartesian",
        description="Acquisition trajectory family. Non-Cartesian families require "
        "a trajectory_source so the NUFFT operator can be built.",
    )
    trajectory_source: Literal["none", "golden_angle", "sibling_cfl", "ismrmrd"] = Field(
        default="none",
        description="Where the measured/derived k-space trajectory comes from. "
        "'none' is valid only for Cartesian. 'golden_angle' synthesizes a "
        "radial trajectory; 'sibling_cfl' reads a paired *_traj.cfl; 'ismrmrd' "
        "pulls the stored trajectory from the .mrd header (spec E1).",
    )
    density_compensation: Literal["none", "radial", "iterative"] = Field(
        default="none",
        description="Density-compensation weighting for non-Cartesian adjoint "
        "recon. 'radial' is RadialDCF, 'iterative' the NUFFT owner's Pipe-Menon prefix DCF.",
    )
    b0_from_echo: bool = Field(
        default=False,
        description="Derive a REAL B0 field map (Hz) from the multi-echo data "
        "(per-coil conjugate-product phase difference between the first two "
        "echoes) and emit it as the batch 'b0_map'. Feeds the VF real-reference "
        "field-scoring seam. Requires an 'echo' role and a delta_te.",
    )
    delta_te: float | None = Field(
        default=None,
        description="Echo spacing ΔTE in seconds — required when b0_from_echo is "
        "set, since absolute B0 in Hz = phase_diff / (2π·ΔTE). No silent guess.",
    )
    b1_from_dam: bool = Field(
        default=False,
        description="Derive a REAL B1+ transmit efficiency map from a double-angle "
        "(DAM) acquisition: arccos(|S_2alpha| / (2·|S_alpha|)) / alpha_nominal, over the two "
        "'flip' measurements. Emits batch 'b1_map'. Requires a 'flip' role + "
        "b1_nominal_flip_deg. Feeds the multi-acquisition B1 real-reference seam.",
    )
    b1_nominal_flip_deg: float | None = Field(
        default=None,
        description="Nominal flip angle alpha (degrees) of the first DAM measurement — "
        "required when b1_from_dam is set (B1 efficiency = alpha_actual / alpha_nominal).",
    )
    file_pattern: str | None = Field(
        default=None,
        description="Optional substring filter on the .cfl basename (e.g. 'b1map') "
        "so a mixed dataset directory loads only the matching arrays — the others "
        "(different dim layout) would otherwise fail canonicalization.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "BartConfigSchema":
        if not self.enabled:
            return self
        if not self.bart_dim_map:
            raise ValueError(
                "bart.enabled=true requires a non-empty bart_dim_map "
                "(e.g. {'readout': 1, 'coil': 3, 'spoke': 2}). BART dims are "
                "unlabeled — refusing to guess (pitfall #9)."
            )
        unknown = sorted(set(self.bart_dim_map) - _BART_DIM_ROLES)
        if unknown:
            raise ValueError(
                f"bart_dim_map has unknown role(s) {unknown}; allowed roles: "
                f"{sorted(_BART_DIM_ROLES)}."
            )
        for role, idx in self.bart_dim_map.items():
            if not 0 <= idx <= 15:
                raise ValueError(
                    f"bart_dim_map['{role}']={idx} is outside the BART dim range [0, 15]."
                )
        if len(set(self.bart_dim_map.values())) != len(self.bart_dim_map):
            raise ValueError(
                f"bart_dim_map assigns the same BART dim index to two roles: {self.bart_dim_map}."
            )
        if self.sampling != "cartesian" and self.trajectory_source == "none":
            raise ValueError(
                f"bart.sampling='{self.sampling}' is non-Cartesian and requires a "
                "trajectory_source (golden_angle / sibling_cfl / ismrmrd) so the "
                "NUFFT operator can be constructed."
            )
        if self.b0_from_echo:
            if "echo" not in self.bart_dim_map:
                raise ValueError(
                    "bart.b0_from_echo=true requires an 'echo' role in "
                    "bart_dim_map (the B0 map is derived from the phase "
                    "evolution between echoes)."
                )
            if not self.delta_te or self.delta_te <= 0:
                raise ValueError(
                    "bart.b0_from_echo=true requires a positive delta_te "
                    "(seconds); absolute B0 in Hz cannot be derived without ΔTE."
                )
        if self.b1_from_dam:
            if "flip" not in self.bart_dim_map:
                raise ValueError(
                    "bart.b1_from_dam=true requires a 'flip' role in bart_dim_map "
                    "(the two double-angle measurements)."
                )
            if not self.b1_nominal_flip_deg or self.b1_nominal_flip_deg <= 0:
                raise ValueError(
                    "bart.b1_from_dam=true requires a positive b1_nominal_flip_deg "
                    "(degrees); B1 efficiency = alpha_actual / alpha_nominal."
                )
        return self
