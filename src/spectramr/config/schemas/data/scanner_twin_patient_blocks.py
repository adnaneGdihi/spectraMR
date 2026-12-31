"""The schema classes of the ``data.scanner_twin`` blocks about a patient, as the package exposes them."""

from spectramr.config.schemas.data.scanner_twin_connected_body import ConnectedBodySchema
from spectramr.config.schemas.data.scanner_twin_course_diseases import (
    BleedingCourseSchema,
    CourseDiseasesSchema,
    DementiaCourseSchema,
    StrokeCourseSchema,
    TumourCourseSchema,
    WhiteMatterCourseSchema,
)
from spectramr.config.schemas.data.scanner_twin_fibres import FibresSchema
from spectramr.config.schemas.data.scanner_twin_head import HeadPatientsSchema
from spectramr.config.schemas.data.scanner_twin_implants import ImplantSchema, ShieldingSchema
from spectramr.config.schemas.data.scanner_twin_labelled import (
    LabelledPatientsSchema,
    LabelValuesSchema,
)
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import (
    BleedSchema,
    HaematomaSchema,
    MagneticTissueSchema,
    MicrobleedsSchema,
)
from spectramr.config.schemas.data.scanner_twin_patient_options import (
    PatientLungsSchema,
    PatientOptionsSchema,
)

__all__ = [
    "BleedSchema",
    "BleedingCourseSchema",
    "ConnectedBodySchema",
    "CourseDiseasesSchema",
    "DementiaCourseSchema",
    "FibresSchema",
    "HaematomaSchema",
    "HeadPatientsSchema",
    "ImplantSchema",
    "LabelValuesSchema",
    "LabelledPatientsSchema",
    "MagneticTissueSchema",
    "MicrobleedsSchema",
    "PatientLungsSchema",
    "PatientOptionsSchema",
    "ShieldingSchema",
    "StrokeCourseSchema",
    "TumourCourseSchema",
    "WhiteMatterCourseSchema",
]
