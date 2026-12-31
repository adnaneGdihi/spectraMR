"""``data.scanner_twin.protocols``: what a scan plays, a written sequence family or a Pulseq file."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_draw import (
    ProtocolDrawSchema,
    check_protocol_draw,
)
from spectramr.config.schemas.data.scanner_twin_families import (
    FAMILY_ROWS,
    GRADIENT_ECHOES,
    check_sequence,
    reads_of,
    refuse_unserved,
    written_with,
)
from spectramr.config.schemas.data.scanner_twin_fat import ScannerTwinFatPulseSchema, Share
from spectramr.config.schemas.data.scanner_twin_options import LATE, RECEPTION, SEQUENCE
from spectramr.config.schemas.data.scanner_twin_shape import SequenceShapeSchema
from spectramr.config.schemas.data.scanner_twin_trajectories import NONCARTESIAN, PLANAR

__all__ = ["ScannerTwinProtocolSchema", "default_protocols"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_Angle = Annotated[float, Field(gt=0, le=180)]

#: Above what clinical and low-field protocols use; a moving scan simulates every one.
MAX_AVERAGES = 32

#: The timing each family needs, and what it also reads. ``matrix``, ``dwell_us``,
#: ``min_amplitude``, ``averages``, ``fat_suppression`` and the motion knobs hold for all.
_READS: dict[str, tuple[set[str], set[str]]] = {
    "spin_echo": ({"tr_ms", "te_ms"}, {"b_value", "b_axis", "ideal_spoiling"}),
    "gradient_echo": ({"tr_ms", "te_ms", "flip_deg"}, {"dummies", "ideal_spoiling", "rf_spoil_deg"}),
    "balanced_ssfp": ({"tr_ms", "flip_deg"}, {"dummies"}),
    "inversion_recovery": ({"tr_ms", "te_ms", "ti_ms"}, {"dummies"}),
    "fast_spin_echo": (
        {"tr_ms", "te_ms", "echo_train", "echo_spacing_ms"},
        {"refocus_deg", "selective", "view_order", "ti_ms", "dummies", "ideal_spoiling"},
    ),
    **dict.fromkeys(PLANAR, ({"tr_ms", "te_ms"}, {"flip_deg", "dummies"})),
    "phase_contrast": ({"tr_ms", "te_ms", "flip_deg"}, {"dummies", "rf_spoil_deg", "ideal_spoiling"}),
    "radial": (
        {"tr_ms", "te_ms", "flip_deg"},
        {"spokes", "golden_angle", "half_spokes", "selective", "rf_spoil_deg", "dummies", "ideal_spoiling"},
    ),
    "spiral": (
        {"tr_ms", "te_ms", "flip_deg", "interleaves"}, {"rf_spoil_deg", "dummies", "ideal_spoiling"},
    ),
}  # fmt: skip


_GRADIENT_ECHOES = {
    "gradient_echo", "echo_planar", "radial", "spiral", "phase_contrast", *GRADIENT_ECHOES,
}  # fmt: skip


if TYPE_CHECKING:
    Family = str
else:
    Family = Literal[(*_READS, *FAMILY_ROWS)]


#: The limits and the pulse length that every written sequence takes.
_SHAPE = {"max_grad_mt_m", "max_slew_t_m_s", "pulse_ms"}


class ScannerTwinProtocolSchema(SequenceShapeSchema):
    """One protocol: a ``family`` of ``spectramr_io.sequence_library`` with its options, or a
    ``file``. An option the family does not read is refused."""

    model_config = _FROZEN

    family: Family = Field(
        "spin_echo", description="Sequence family; every line, spoke or interleave is one "
              "readout. radial and spiral are spoiled gradient echoes, gridded as recon says.")  # fmt: skip
    file: str | None = Field(
        None,
        description="Path of a Pulseq .seq file played instead of a family; its timing is read.",
    )
    tr_ms: float | None = Field(None, gt=0, description="Repetition time.")
    te_ms: float | None = Field(
        None, gt=0, description="Echo time; of a fast spin echo, that of the k-space centre."
    )
    ti_ms: float | None = Field(None, gt=0, description="Inversion to excitation.")
    flip_deg: float | None = Field(None, gt=0, le=180, description="Excitation flip angle.")
    refocus_deg: _Angle | list[_Angle] | None = Field(
        None,
        description="Refocusing flip angle of a fast spin echo, or one per echo; unset: 180.",
    )
    selective: bool = Field(
        True,
        description="item: volume, fast_spin_echo, or radial half_spokes: False plays the pulses "
        "without the slab-select gradient.",
    )
    view_order: Literal["radial", "linear"] = Field(
        "radial",
        description="item: volume, fast_spin_echo: which echo reads which ky-kz line. linear rises "
        "with ky: less ripple with te_ms mid-train, and te_ms cannot be the first or last echo.",
    )
    echo_train: int | None = Field(None, ge=1, description="Echoes per excitation.")
    echo_spacing_ms: float | None = Field(None, gt=0, description="Time between the echoes.")
    spokes: int | None = Field(
        None, ge=1, description="Spokes of radial; unset: as many as leave no gap at the edge, "
        "pi / 2 of the matrix, twice that for half spokes. Fewer are refused: the target has them "
        "all.", json_schema_extra=SEQUENCE)  # fmt: skip
    golden_angle: bool = Field(
        False, description="Turn each spoke of radial by the golden angle.", json_schema_extra=SEQUENCE)
    half_spokes: bool = Field(
        False, description="Read each spoke of radial from the centre outwards: a short te_ms.",
        json_schema_extra=SEQUENCE)
    interleaves: int | None = Field(
        None, ge=1, description="Interleaves of spiral.", json_schema_extra=SEQUENCE)
    dummies: int | None = Field(
        None, ge=0, description="Repetitions before the first line; unset: 3 s of them."
    )
    ideal_spoiling: bool = Field(
        False,
        description="Assume that nothing transverse is left at each excitation. A volume's gradient "
        "echo with exp(-TR/T2) above 0.1 is refused without it; the closed form of a slice and a slab "
        "with velocity encoding always assume it.",
    )
    b_value: float = Field(
        0.0, ge=0, description="Requested b-value in s/mm^2 of a spin echo's gradient pair."
    )
    b_axis: Literal["x", "y", "z", "trace"] = Field(
        "x",
        description="Axis of the diffusion pair; trace (with diffusion_tensor or fibres): the mean diffusivity, "
        "the geometric mean of the three axes.",
    )
    asl: Literal["control", "label"] | None = Field(
        None, description="Image of a pseudo-continuous arterial spin labelling pair."
    )
    asl_label_s: float = Field(1.8, gt=0, description="Duration of the label.")
    asl_delay_s: float = Field(1.8, ge=0, description="Post-labelling delay.")
    contrast_minutes: float | None = Field(
        None, ge=0, description="Minutes after a bolus of contrast agent; unset: none was given."
    )
    contrast_dose_mmol_kg: float = Field(0.1, gt=0, description="Dose of that bolus.")
    dwell_us: float = Field(20.0, gt=0, description="Readout dwell time.")
    matrix: int | None = Field(
        None, ge=8, description="Acquired matrix, both axes; unset: that of the target images."
    )
    acquired_lines: int | None = Field(
        None,
        ge=8,
        description="Central lines measured, of matrix; the others are 0 in input and target. "
        "Unset: all.",
        json_schema_extra=RECEPTION,
    )
    echo_shift: float = Field(
        0.0,
        gt=-32,
        lt=32,
        description="Readout samples by which the echo comes after the centre of the readout: a "
        "phase linear along it, in input and target.",
        json_schema_extra=RECEPTION,
    )
    target_averages: int | None = Field(
        None,
        ge=1,
        le=MAX_AVERAGES,
        description="The target is the mean of this many further scans with their own noise; unset: "
        "noise-free.",
        json_schema_extra=RECEPTION,
    )
    averages: int = Field(
        1, ge=1, le=MAX_AVERAGES,
        description="Signal averages (NEX): whole scans repeated and averaged. The scan takes that "
        "many times as long, and its noise falls by the square root.", json_schema_extra=LATE)  # fmt: skip
    fat_suppression: Share | ScannerTwinFatPulseSchema = Field(
        0.0, description="Share of the fat signal removed, or a pulse; in the input and the target."
    )
    ecg_gated: bool = Field(
        False, description="Excite at a fixed delay after the R wave, in mid-diastole."
    )
    gate_ms: float | None = Field(
        None, ge=0, description="Delay of a gated scan after the R wave; unset: 0.7 of the beat, and "
        "0 in a prospective cine.", json_schema_extra=LATE)  # fmt: skip
    shots_per_beat: int = Field(
        1, ge=1, description="Excitations after each R wave of a gated scan, one TR apart."
    )
    breath_hold: bool = Field(False, description="Scan with the breath held at end-expiration.")
    min_amplitude: float = Field(
        1e-3, gt=0, le=0.1,
        description="Coherences below this share of the equilibrium magnetisation are left out when "
        "the sequence is played: larger is faster and less exact.",
    )  # fmt: skip
    draw: ProtocolDrawSchema | None = Field(
        None, description="Ranges of the timing, drawn per item.", json_schema_extra=LATE)

    @property
    def averaged(self) -> bool:
        """Whether any item averages several scans of it."""
        return self.averages > 1 or bool(self.draw and self.draw.averages)

    @property
    def closed_form(self) -> bool:
        """Whether ``scanner_twin.scan`` can image it; anything else is played."""
        return self.file is None and self.family == "spin_echo" and self.pulses is None

    @property
    def gradient_echo(self) -> bool:
        """Whether it reads a gradient's echo, from which T2' takes signal."""
        return self.file is None and self.family in _GRADIENT_ECHOES

    def _read(self) -> tuple[set[str], set[str]]:
        """The options the family needs, and those it also reads."""
        return _READS.get(self.family) or reads_of(self.family, type(self).model_fields)

    def options(self, *, whole: bool = False) -> dict[str, Any]:
        """What the family's writer is given, without the geometry; ``whole``: with every sample."""
        needs, reads = self._read()
        fields = type(self).model_fields
        unsent = {"ideal_spoiling"}
        plain = ("selective", "view_order", "golden_angle", "half_spokes")
        unsent |= {n for n in plain if getattr(self, n) == fields[n].default}
        sent = needs | reads | _SHAPE
        values = {name: getattr(self, name) for name in sorted(sent - unsent)}
        if values.get("b_axis") == "trace":
            values["b_axis"] = "x"  # the mean diffusivity is put in the maps, whatever the axis
        given = written_with(self, whole)
        return {name: value for name, value in values.items() if value is not None} | given

    @field_validator("family", mode="before")
    @classmethod
    def served(cls, value: Any) -> Any:
        return refuse_unserved(value)

    @model_validator(mode="after")
    def validate_family(self) -> ScannerTwinProtocolSchema:
        needs, reads = self._read()
        what = f"family {self.family}"
        if self.file is not None:
            needs, reads, what = set(), set(), "a file"
        if missing := sorted(name for name in needs if getattr(self, name) is None):
            raise ValueError(f"scanner_twin.protocols: {what} needs {missing}")
        fields = type(self).model_fields
        every = {
            "file",
            "family",
            "matrix",
            "min_amplitude",
            "averages",
            "acquired_lines",
            "echo_shift",
            "target_averages",
            "fat_suppression",
            "ecg_gated",
            "gate_ms",
            "shots_per_beat",
            "breath_hold",
            "asl",
            "contrast_minutes",
            "draw",
            "pulses",
            "sequence",
            "image",
            *(("asl_label_s", "asl_delay_s") if self.asl else ()),
            *(("contrast_dose_mmol_kg",) if self.contrast_minutes is not None else ()),
            *(() if self.file is not None else ("dwell_us", *_SHAPE)),
            *(("recon",) if self.file is not None or self.family in NONCARTESIAN else ()),
        }
        if isinstance(self.refocus_deg, list) and len(self.refocus_deg) != self.echo_train:
            raise ValueError("scanner_twin.protocols: refocus_deg needs one angle per echo_train")
        if not self.selective and self.family == "radial" and not self.half_spokes:
            raise ValueError("scanner_twin.protocols: selective: false of radial needs half_spokes")
        if self.shots_per_beat > 1 and not self.ecg_gated:
            raise ValueError("scanner_twin.protocols: shots_per_beat is read by an ecg_gated scan")
        # Compared with the defaults, not with what was set: a dumped config sets everything.
        unread = sorted(
            name
            for name in set(fields) - needs - reads - every
            if getattr(self, name) != fields[name].default
        )
        if self.file is not None and self.family != fields["family"].default:
            unread.append("family")
        if unread:
            raise ValueError(f"scanner_twin.protocols: {what} does not read {unread}")
        check_sequence(self)
        check_protocol_draw(self, needs | reads)
        return self


def default_protocols() -> dict[str, ScannerTwinProtocolSchema]:
    """The protocols of the brain and knee when a config names none."""
    rows: dict[str, dict[str, Any]] = {
        "t1w": {"tr_ms": 500, "te_ms": 15},
        "dwi_b0": {"tr_ms": 4000, "te_ms": 90},
        "dwi_b1000": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000},
        "t2w_knee": {"tr_ms": 3500, "te_ms": 45},
    }
    return {name: ScannerTwinProtocolSchema(**row) for name, row in rows.items()}
