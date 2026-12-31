"""``scan_agent.settings``: the ranges a policy sets a scan in. SIMULATED data only."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_protocol import _READS, ScannerTwinProtocolSchema

__all__ = ["CHOICES", "LEAST_B", "ScanFamilySchema", "ScanSettingsSchema"]

#: Below this b-value (s/mm^2) a draw plays none: the imaging gradients alone give about 1, so the
#: writer cannot make a smaller positive one.
LEAST_B = 25.0
#: Settings a family may offer as a list of values, in the order the policy picks them.
CHOICES = ("matrix", "dwell_us", "slice_mm", "echo_train", "echo_spacing_ms", "refocus_deg")

_FROZEN = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())
_Matrix = Annotated[int, Field(ge=8)]
_Size = Annotated[float, Field(gt=0)]


class ScanFamilySchema(BaseModel):
    """``[lowest, highest]`` of each setting of one family, and the values offered of the others. A
    value that no scan of the ranges can have is refused at the start."""

    model_config = _FROZEN

    tr_ms: tuple[float, float]
    te_ms: tuple[float, float] | None = Field(
        None,
        description="Unset for balanced_ssfp alone. Of fast_spin_echo, the echoes of the train in it.",
    )
    ti_ms: tuple[float, float] | None = None
    flip_deg: tuple[float, float] | None = None
    b_value: tuple[float, float] | None = None
    averages: tuple[int, int] = (1, 1)
    matrix: _Matrix | list[_Matrix] | None = Field(
        None, description="Acquired matrix, or those the policy picks from; unset: the targets'."
    )
    dwell_us: list[_Size] | None = Field(
        None,
        description="Readout dwell times offered: the bandwidth is their inverse. Unset: the protocol's 20.",
    )
    slice_mm: list[_Size] | None = Field(
        None, description="Slice thicknesses offered; unset: the patient's."
    )
    echo_train: list[Annotated[int, Field(ge=2)]] | None = Field(
        None, description="fast_spin_echo: echoes per excitation offered; each divides the matrix."
    )
    echo_spacing_ms: list[_Size] | None = Field(
        None, description="fast_spin_echo: echo spacings offered."
    )
    refocus_deg: list[Annotated[float, Field(gt=0, le=180)]] | None = Field(
        None, description="fast_spin_echo: refocusing angles offered; unset: 180."
    )
    ideal_spoiling: bool = Field(
        False,
        description="Assume that nothing transverse is left at each excitation, as "
        "``data.scanner_twin.protocols.*.ideal_spoiling`` does.",
    )

    def protocol(self, family: str, values: dict[str, float]) -> ScannerTwinProtocolSchema:
        """The scan of ``values``, with what the ranges fix."""
        matrix = None if isinstance(self.matrix, list) else self.matrix
        fixed = {"matrix": matrix, "ideal_spoiling": self.ideal_spoiling}
        played = {k: v for k, v in values.items() if k != "slice_mm"}  # that is the patient's
        return ScannerTwinProtocolSchema.model_validate({"family": family, **fixed, **played})

    @property
    def offered(self) -> dict[str, list]:
        """The settings given as lists of values."""
        return {n: v for n in CHOICES if isinstance(v := getattr(self, n), list)}

    @model_validator(mode="after")
    def validate_ranges(self) -> ScanFamilySchema:
        for name in ("tr_ms", "te_ms", "ti_ms", "flip_deg", "b_value", "averages"):
            if (pair := getattr(self, name)) is None:
                continue
            low = 0 if name == "b_value" else 1e-9
            if not low <= pair[0] <= pair[1]:
                raise ValueError(f"scan_agent.settings: {name} needs 0 < lowest <= highest, {pair}")
        for name, values in self.offered.items():
            if not values or len(set(values)) != len(values):
                raise ValueError(f"scan_agent.settings: {name} needs distinct values, got {values}")
        if self.b_value is not None and 0 < self.b_value[0] < LEAST_B:
            raise ValueError(
                f"scan_agent.settings: the lowest b_value is 0 or at least {LEAST_B:g}"
            )
        if self.flip_deg is not None and self.flip_deg[1] > 180:
            raise ValueError("scan_agent.settings: flip_deg is at most 180")
        return self


class ScanSettingsSchema(BaseModel):
    """The policy picks a family and sets it; other families are not offered."""

    model_config = _FROZEN

    families: dict[
        Literal[
            "spin_echo", "gradient_echo", "inversion_recovery", "fast_spin_echo", "balanced_ssfp",
            "echo_planar", "spin_echo_planar",
        ],
        ScanFamilySchema,
    ] = Field(min_length=1)  # fmt: skip
    slots: int = Field(
        12, ge=2, description="Most different scans of one patient; the episode ends there."
    )
    max_scans: int = Field(
        32,
        ge=1,
        description="Most set scans of one patient, repeats included: a policy repeating its "
        "shortest scan would otherwise take hundreds.",
    )
    init_std: float = Field(
        1.0, gt=0, description="Spread of an untrained policy's settings before the sigmoid."
    )

    @model_validator(mode="after")
    def validate_families(self) -> ScanSettingsSchema:
        for name, row in self.families.items():
            needs, reads = _READS[name]
            # The others are not settings.
            reads = reads & {"b_value", "ideal_spoiling", "ti_ms", "flip_deg", "refocus_deg"}
            named = ("tr_ms", "te_ms", "ti_ms", "flip_deg", "b_value", "ideal_spoiling",
                     "echo_train", "echo_spacing_ms", "refocus_deg")  # fmt: skip
            given = {n for n in named if getattr(row, n)}
            if missing := sorted(needs - given):
                raise ValueError(f"scan_agent.settings.families.{name} needs {missing}")
            if unread := sorted(given - needs - reads):
                raise ValueError(f"scan_agent.settings.families.{name} does not read {unread}")
        return self
