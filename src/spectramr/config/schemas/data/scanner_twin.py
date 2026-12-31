"""``data.scanner_twin``: the simulated patients, protocols and scanners of ``dataset_type: scanner_twin``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field, ValidationInfo, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES, Anatomy, late_entries
from spectramr.config.schemas.data.scanner_twin_checks import check_references
from spectramr.config.schemas.data.scanner_twin_cine import ScannerTwinCineSchema
from spectramr.config.schemas.data.scanner_twin_connected_body import ConnectedBodySchema
from spectramr.config.schemas.data.scanner_twin_contrast_sets import ScannerTwinContrastSetsSchema
from spectramr.config.schemas.data.scanner_twin_course import ScannerTwinCourseSchema
from spectramr.config.schemas.data.scanner_twin_draw_patient import PatientDrawSchema
from spectramr.config.schemas.data.scanner_twin_errors import (
    ScannerTwinErrorsSchema,
    ScannerTwinMotionSchema,
    ScannerTwinNonlinearitySchema,
)
from spectramr.config.schemas.data.scanner_twin_functional import ScannerTwinFunctionalSchema
from spectramr.config.schemas.data.scanner_twin_generators import Generator
from spectramr.config.schemas.data.scanner_twin_geometry import GeometryCheckSchema
from spectramr.config.schemas.data.scanner_twin_grid import (
    FieldOfView,
    Matrix,
    default_fields_of_view,
)
from spectramr.config.schemas.data.scanner_twin_head import HeadPatientsSchema
from spectramr.config.schemas.data.scanner_twin_implants import ImplantSchema
from spectramr.config.schemas.data.scanner_twin_inserted import InsertedLesionSchema
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.schemas.data.scanner_twin_labelled import LabelledPatientsSchema
from spectramr.config.schemas.data.scanner_twin_limits import SequenceLimitsSchema
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import MagneticTissueSchema
from spectramr.config.schemas.data.scanner_twin_measured import MeasuredPatientsSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_patient_options import PatientOptionsSchema
from spectramr.config.schemas.data.scanner_twin_patients import default_patients
from spectramr.config.schemas.data.scanner_twin_phase_contrast import ScannerTwinPhaseContrastSchema
from spectramr.config.schemas.data.scanner_twin_physics import ScannerTwinPhysicsSchema
from spectramr.config.schemas.data.scanner_twin_physiology import ScannerTwinPhysiologySchema
from spectramr.config.schemas.data.scanner_twin_preset import (
    ScannerTwinCoilSchema,
    ScannerTwinPresetSchema,
)
from spectramr.config.schemas.data.scanner_twin_protocol import (
    ScannerTwinProtocolSchema,
    default_protocols,
)
from spectramr.config.schemas.data.scanner_twin_published import PublishedTable
from spectramr.config.schemas.data.scanner_twin_quantity import ScannerTwinQuantitySchema
from spectramr.config.schemas.data.scanner_twin_rodent import RodentSchema
from spectramr.config.schemas.data.scanner_twin_saturation import ScannerTwinSaturationSchema
from spectramr.config.schemas.data.scanner_twin_scan import ScannedPatientsSchema
from spectramr.config.schemas.data.scanner_twin_target_scan import TargetScan
from spectramr.config.schemas.data.scanner_twin_task import Task
from spectramr.config.schemas.data.scanner_twin_tissue import ScannerTwinIvimSchema
from spectramr.config.schemas.data.scanner_twin_tracer import ScannerTwinTracerSchema
from spectramr.config.schemas.data.scanner_twin_volume import ScannerTwinVolumeSchema

__all__ = [
    "MeasuredPatientsSchema",
    "ScannerTwinCoilSchema",
    "ScannerTwinConfigSchema",
    "ScannerTwinErrorsSchema",
    "ScannerTwinIvimSchema",
    "ScannerTwinMotionSchema",
    "ScannerTwinNonlinearitySchema",
    "ScannerTwinPhysiologySchema",
    "ScannerTwinPresetSchema",
    "ScannerTwinProtocolSchema",
    "ScannerTwinVolumeSchema",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

if TYPE_CHECKING:
    ItemKind = str
else:
    ItemKind = Literal[tuple(ITEM_KINDS)]


class ScannerTwinConfigSchema(ScannerTwinPhysicsSchema):
    """Every item is SIMULATED: a seeded virtual patient played through a Pulseq sequence."""

    model_config = _FROZEN

    matrix: Matrix = Field(
        128, description="Image matrix of every anatomy, even: one number or [rows, columns].")  # fmt: skip
    fov_mm: dict[Anatomy, FieldOfView] = Field(
        default_factory=default_fields_of_view,
        description="Field of view per anatomy: one number or [rows, columns].",
        json_schema_extra=late_entries("fov_mm"),
    )
    slice_mm: dict[Anatomy, float] | None = Field(
        None,
        description="Slice thickness per anatomy, mm; an anatomy it does not name keeps the library's. "
        "The slab of item: volume, a series and scanned, measured or labelled patients state their own.",
        json_schema_extra=LATE,
    )
    field_t: float = Field(
        3.0, gt=0, description="Field strength of patient and scanner, unless the preset sets it."
    )
    n_coils: int = Field(4, ge=1, description="Coil channels of every item.")
    patients: list[str] = Field(
        default_factory=default_patients,
        min_length=1,
        description="Patient classes, anatomy/pathology[/stage][+pathology[/stage]...].",
    )
    tissue_cv: float | tuple[float, float, float, float] | None = Field(
        None, description="Between-patient spread of T1, T2, PD and ADC; None: the library's 0.04.",
        json_schema_extra=LATE)  # fmt: skip
    head_height_cv: float | None = Field(
        None, gt=0, le=0.1,
        description="Between-patient spread of the height of a brain, 0.05 in men of 20 to 30 years; None: one height.",
        json_schema_extra=LATE,
    )  # fmt: skip
    knee_adc: bool = Field(
        False,
        description="Give the simulated knee a diffusion map, with assumed values; without it it has none.",
        json_schema_extra=LATE,
    )
    patient_options: PatientOptionsSchema | None = Field(
        None, description="Finer structures, age and sex of a patient.", json_schema_extra=LATE)  # fmt: skip
    rodent: RodentSchema | None = Field(
        None, description="The animals of the mouse and rat classes.", json_schema_extra=LATE)  # fmt: skip
    connected_body: ConnectedBodySchema | None = Field(
        None, description="Plane and diseases of a body from head to pelvis.", json_schema_extra=LATE)  # fmt: skip
    inserted_lesions: dict[str, InsertedLesionSchema] = Field(
        default_factory=dict,
        description="A synthetic lesion put into the maps of a patient class or class prefix, such as "
        "brain/measured.",
        json_schema_extra=LATE,
    )
    magnetic_tissue: MagneticTissueSchema | None = Field(
        None, description="Blood, iron and calcium in the brain, and their field.", json_schema_extra=LATE)  # fmt: skip
    implants: dict[str, ImplantSchema] = Field(
        default_factory=dict, description="Metal in a patient class or class prefix.", json_schema_extra=LATE)  # fmt: skip
    published_values: list[PublishedTable] | None = Field(
        None, min_length=1, description="Measured values in place of assumptions.", json_schema_extra=LATE)  # fmt: skip
    patients_draw: PatientDrawSchema | None = Field(
        None, description="Slice and disease drawn per item.", json_schema_extra=LATE)  # fmt: skip
    measured: MeasuredPatientsSchema | None = Field(
        None, description="Volumes behind the classes brain/measured and brain/measured/tumour."
    )
    scan: ScannedPatientsSchema | None = Field(
        None, description="Real scans behind the classes brain/scan and knee/scan."
    )
    labelled: LabelledPatientsSchema | None = Field(
        None, description="Label volumes behind brain/labelled or knee/labelled.", json_schema_extra=LATE)  # fmt: skip
    head: HeadPatientsSchema | None = Field(
        None, description="T1-weighted volumes behind brain/head.", json_schema_extra=LATE)
    item: ItemKind = Field(
        "scan",
        description="scan: one protocol per item. session: every protocol of the anatomy, on one "
        "shared intensity scale, with the tissue maps as targets. course: the tissue maps of one patient "
        "now and later. volume: one protocol, a 3-D encoded slab. phase_contrast: one velocity-encoded "
        "protocol, still or cine. series: one protocol repeated, a functional (BOLD) run. saturation: a "
        "magnetisation transfer pair or a CEST offset series. cine: the frames of a beating heart. "
        "tracer: images while a contrast bolus passes or at several delays after blood was labelled. "
        "quantity: a scan of another nucleus, of the stiffness, the heat or the gas of a tissue, or its "
        "spectra.",
    )
    item_mix: dict[ItemKind, float] | None = Field(
        None,
        description="Kinds whose batches join those of item, and their share of an epoch's "
        "batches; unset: item alone.",
        json_schema_extra=LATE,
    )
    target_protocol: str | None = Field(
        None,
        description="item: session: the scan that is the target instead of an input, such as the "
        "one after contrast agent. Unset: every scan is an input and its full version a target.",
    )
    target_scan: TargetScan = None
    contrast_sets: ScannerTwinContrastSetsSchema | None = Field(
        None,
        description="item: session: which protocols each patient gets; unset: all.",
        json_schema_extra=LATE,
    )
    volume: ScannerTwinVolumeSchema | None = Field(None, description="The slab of item: volume.")
    neighbor_slices: int | None = Field(
        None, ge=1, le=4, description="Slices on either side item: stack serves; refused elsewhere."
    )
    course: ScannerTwinCourseSchema | None = Field(
        None, description="The days and treatments of item: course; refused elsewhere."
    )
    phase_contrast: ScannerTwinPhaseContrastSchema | None = Field(
        None, description="The scan of item: phase_contrast.", json_schema_extra=LATE
    )
    functional: ScannerTwinFunctionalSchema | None = Field(
        None, description="The BOLD run of item: series.", json_schema_extra=LATE
    )
    saturation: ScannerTwinSaturationSchema | None = Field(
        None, description="The scan of item: saturation.", json_schema_extra=LATE)  # fmt: skip
    tracer: ScannerTwinTracerSchema | None = Field(
        None, description="The images of item: tracer.", json_schema_extra=LATE)  # fmt: skip
    cine: ScannerTwinCineSchema | None = Field(
        None, description="The cine of item: cine.", json_schema_extra=LATE)  # fmt: skip
    quantity: ScannerTwinQuantitySchema | None = Field(
        None, description="The scan of item: quantity.", json_schema_extra=LATE)  # fmt: skip
    growth_grid_mm: float | None = Field(
        None, gt=0, le=2.0, description="Cell (mm) a disease is grown on; None: the object grid."
    )
    generators: dict[str, list[Generator]] = Field(
        default_factory=dict,
        description="Lesion generator per patient class or class prefix; one mapping, or a list "
        "drawn from by weight. Unset: the patient twin's shape, fisher_kpp where it grows.",
    )
    protocols: dict[str, ScannerTwinProtocolSchema] = Field(
        default_factory=default_protocols, description="Named protocols."
    )
    protocol_of: dict[Anatomy, list[str]] = Field(
        default_factory=lambda: {
            name: list(row.protocols) for name, row in ANATOMIES.items() if row.protocols
        },
        description="Protocols run on each anatomy.",
    )
    geometry_check: GeometryCheckSchema | None = Field(
        None,
        description="Scan a phantom of vials on every preset and record how far it is distorted.",
        json_schema_extra=LATE,
    )
    sequence_limits: SequenceLimitsSchema | None = Field(
        None,
        description="Refuse a protocol, also one that a scan agent sets, beyond these estimates.",
        json_schema_extra=LATE,
    )
    scanners: dict[str, ScannerTwinPresetSchema] = Field(
        default_factory=lambda: {
            "nominal": ScannerTwinPresetSchema(
                snr0={name: row.snr0 for name, row in ANATOMIES.items()}
            )
        },
        min_length=1,
        description="Named scanner presets.",
    )
    heldout_scanners: list[str] = Field(
        default_factory=list,
        description="Names of scanners kept out of training, probe and controller; the held-out "
        "patients are scanned on them too, once after training.",
        json_schema_extra=LATE,
    )
    hidden_lesions: Literal["refuse", "report"] = Field(
        "refuse",
        description="An item of several scans none of which shows a pathology of the run: refuse it, "
        "or serve it and log which. A single scan is always served.",
        json_schema_extra=LATE,
    )
    corrects: list[Task] | None = Field(
        None,
        description="The errors that are the task: in the input, not in the target. Any other "
        "error must be in both or neither.",
        json_schema_extra=LATE,
    )
    scan_record: bool = Field(
        False,
        description="item: scan, session or stack: serve what each scan was played with: the strength of "
        "every fault, whether it is known, and the path of a motion.",
        json_schema_extra=LATE,
    )
    play_memory_gib: float | None = Field(
        None, gt=0, description="Memory a played sequence may take for its amplitudes and workspace; unset: "
        "all its cells at once where the device has room.", json_schema_extra=LATE)  # fmt: skip
    train_patients: int = Field(64, ge=1, description="Training patients per patient class.")
    probe_patients: int = Field(
        2, ge=1, description="Patients per class whose scores feed the condition controller."
    )
    heldout_patients: int = Field(
        4, ge=1, description="Patients per class scored once after training, never fed back."
    )
    epoch_items: int = Field(256, ge=1, description="Scans drawn per training epoch.")
    # Both are set only by a model_copy, which does not revalidate: the test pass and item_mix.
    held_out_as_validation: bool = Field(False, exclude=True, repr=False)
    drawn_side: bool = Field(False, exclude=True, repr=False)

    @field_validator("generators", mode="before")
    @classmethod
    def one_is_a_list(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        return {k: v if isinstance(v, list) else [v] for k, v in value.items()}

    @field_validator("held_out_as_validation", "drawn_side")
    @classmethod
    def refuse_declared(cls, value: bool, info: ValidationInfo) -> bool:
        if value:
            why = {
                "held_out_as_validation": "the test pass, not by a config: held-out patients on "
                "the validation loader would feed the controller.",
                "drawn_side": "item_mix, not by a config",
            }[str(info.field_name)]
            raise ValueError(f"scanner_twin.{info.field_name} is set by {why}")
        return value

    @model_validator(mode="after")
    def validate_references(self) -> ScannerTwinConfigSchema:
        check_references(self)
        return self
