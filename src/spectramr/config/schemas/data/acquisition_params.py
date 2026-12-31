"""Acquisition-parameter blocks shared by the contrast schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Typed default factories: a lambda returning a list literal infers list[str],
# which a list[Literal[...]] field rejects under strict mypy (#2659).
_ReferenceTissue = Literal["gm", "wm", "csf", "fat", "lesion_t1", "lesion_t2"]


_ScanField = Literal[
    "TE",
    "TR",
    "TI",
    "FA",
    "B0",
    "contrast_type",
    "b_value",
    "bvec",
    "PLD",  # post-label delay of pCASL, or TI of PASL, of each image: ms
    "LD",  # label duration of pCASL, or bolus duration TI1 of PASL: ms
    "asl_label",  # 1 per control (or difference) image, -1 per label image
    "offset_ppm",  # saturation offset of each image from water: ppm
    "mt_state",  # 1 per image acquired with the MT pulse, 0 without
]


def _default_reference_tissues() -> list[_ReferenceTissue]:
    return ["gm", "wm", "csf"]


def _default_scan_fields() -> list[_ScanField]:
    return ["TE", "TR", "FA"]


class AcquisitionParamsSchema(BaseModel):
    """Physical acquisition parameters for a single contrast.

    Used by ``AcquisitionEmbedding`` (encodes the vector into a
    learnable embedding) and by ``BlochConsistencyLoss`` (drives
    parameter-map generators). Setting this block enables
    physics-informed conditioning beyond a bare contrast-id lookup.

    Field units follow the SI convention used everywhere in
    ``src/infrastructure/physics/``:

    - ``TE``, ``TR``, ``TI``  in milliseconds
    - ``FA``                   in degrees
    - ``B0``                   in tesla
    - ``contrast_type``        ``spin_echo`` | ``inversion_recovery`` | ``gradient_echo`` | ``diffusion_weighted``
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    name: str = Field(..., description="Contrast label (T1w / T2w / FLAIR / PDw / SWI / ...).")
    TE: float = Field(..., gt=0.0, description="Echo time in milliseconds.")
    TR: float = Field(..., gt=0.0, description="Repetition time in milliseconds.")
    TI: float = Field(
        default=-1.0,
        description=("Inversion time in milliseconds, or -1 sentinel for sequences without IR."),
    )
    FA: float = Field(default=90.0, gt=0.0, le=180.0, description="Flip angle in degrees.")
    B0: float = Field(default=3.0, gt=0.0, description="Main field strength in tesla.")
    contrast_type: Literal[
        "spin_echo",
        "inversion_recovery",
        "gradient_echo",
        "diffusion_weighted",
        "ssfp",
        "mprage",
    ] = Field(
        default="spin_echo",
        description="Pulse-sequence family — selects the Bloch equation variant.",
    )
    include_concomitant: bool | None = Field(
        default=None,
        description=(
            "Whether to fold the Maxwell concomitant phase into the Bloch "
            "forward (PMPS Phase-0). ``None`` defers to the auto-rule "
            "(enabled when ``B0 < 0.5`` T); ``True``/``False`` pins the "
            "behaviour explicitly. The Tier-1 check "
            "``concomitant_required_at_ulf`` enforces this auto-rule at "
            "YAML-validation time."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _auto_set_concomitant_at_ulf(cls, data: Any) -> Any:
        """Auto-set ``include_concomitant=True`` when ``B0 < 0.5`` T.

        The 1/B0 scaling of the concomitant phase (Bernstein 1998) makes
        the correction dominant below 0.1 T and material below 0.5 T. We
        enforce it at schema-validation so a downstream YAML cannot
        silently omit the correction at ULF. Explicit ``include_concomitant``
        overrides the auto-rule. Uses ``mode="before"`` so the field is
        seeded on the raw dict before frozen-model validation.
        """
        if isinstance(data, dict):  # noqa: SIM102
            if data.get("include_concomitant") is None:
                b0 = data.get("B0", 3.0)
                try:
                    b0_t = float(b0)
                except (TypeError, ValueError):
                    return data
                if b0_t < 0.5:
                    data = {**data, "include_concomitant": True}
        return data


class ReferenceTissuePanelConfig(BaseModel):
    """Reference-tissue panel for :class:`BlochSignalEncoder` (PMPS Phase-0).

    Configures the fixed tissue set whose Bloch signatures form the
    basis of the acquisition-vector embedding. ``tissues`` selects entries
    by name from the default panel
    (``gm | wm | csf | fat | lesion_t1 | lesion_t2``); custom tissue
    physical parameters are added in a future revision.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    tissues: list[_ReferenceTissue] = Field(
        default_factory=_default_reference_tissues,
        description="Reference-tissue names selected from the default panel.",
    )
    n_samples_per_tissue: int = Field(
        default=8,
        ge=1,
        description=(
            "Number of perturbed samples per tissue when training the "
            "BlochSignalEncoder. Higher values smooth the embedding "
            "manifold; 8 is sufficient for protocol-design discrimination."
        ),
    )

    @field_validator("tissues")
    @classmethod
    def _at_least_one_tissue(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("reference_panel.tissues must list at least one tissue.")
        return v
