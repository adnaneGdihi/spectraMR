"""The classes of ``data.scanner_twin``, which ``schemas.data`` offers beside its own."""
# ruff: noqa: F401

from spectramr.config.schemas.data.scanner_twin import (
    ScannerTwinCoilSchema,
    ScannerTwinConfigSchema,
    ScannerTwinErrorsSchema,
    ScannerTwinIvimSchema,
    ScannerTwinMotionSchema,
    ScannerTwinNonlinearitySchema,
    ScannerTwinPhysiologySchema,
    ScannerTwinPresetSchema,
    ScannerTwinProtocolSchema,
    ScannerTwinVolumeSchema,
)
from spectramr.config.schemas.data.scanner_twin_bold import (
    ScannerTwinBalloonSchema,
    ScannerTwinNoiseSchema,
    ScannerTwinRunMotionSchema,
    ScannerTwinVeinsSchema,
)
from spectramr.config.schemas.data.scanner_twin_cine import (
    ScannerTwinCineSchema,
)
from spectramr.config.schemas.data.scanner_twin_contrast_sets import (
    ScannerTwinContrastSetsSchema,
)
from spectramr.config.schemas.data.scanner_twin_course import (
    ScannerTwinCourseSchema,
)
from spectramr.config.schemas.data.scanner_twin_csf import (
    ScannerTwinCsfBreathSchema,
    ScannerTwinCsfSchema,
)
from spectramr.config.schemas.data.scanner_twin_dielectric import DielectricSchema
from spectramr.config.schemas.data.scanner_twin_digitiser import DigitiserSchema
from spectramr.config.schemas.data.scanner_twin_eeg import ScannerTwinEegSchema
from spectramr.config.schemas.data.scanner_twin_errors import (
    ScannerTwinErrorDrawSchema,
    ScannerTwinErrorScalesSchema,
)
from spectramr.config.schemas.data.scanner_twin_families import FamilyRow
from spectramr.config.schemas.data.scanner_twin_fat import ScannerTwinFatPulseSchema
from spectramr.config.schemas.data.scanner_twin_flow_field import (
    ScannerTwinFlowFieldSchema,
)
from spectramr.config.schemas.data.scanner_twin_functional import (
    ScannerTwinFunctionalSchema,
    ScannerTwinNuisanceSchema,
)
from spectramr.config.schemas.data.scanner_twin_generators import (
    AnalyticGenerator,
    FisherKppGenerator,
    GrowthFieldsSchema,
    HeterogeneousGenerator,
    KanGenerator,
    LearnedGenerator,
)
from spectramr.config.schemas.data.scanner_twin_geometry import GeometryCheckSchema
from spectramr.config.schemas.data.scanner_twin_great_vessels import (
    AortaDiseaseSchema,
    GreatVesselsSchema,
)
from spectramr.config.schemas.data.scanner_twin_head_motion import (
    ScannerTwinHeadMotionSchema,
)
from spectramr.config.schemas.data.scanner_twin_heart import (
    ScannerTwinHeartFunctionSchema,
    ScannerTwinRhythmSchema,
)
from spectramr.config.schemas.data.scanner_twin_inserted import InsertedLesionSchema
from spectramr.config.schemas.data.scanner_twin_limits import (
    SafeAxisSchema,
    SequenceLimitsSchema,
)
from spectramr.config.schemas.data.scanner_twin_line_terms import (
    FieldDriftSchema,
    LineTermsSchema,
    WarmingSchema,
)
from spectramr.config.schemas.data.scanner_twin_magnet import (
    MagnetSchema,
    PassiveShimSchema,
    PrescanSchema,
    SolverSchema,
)
from spectramr.config.schemas.data.scanner_twin_measured import (
    MeasuredLayoutFacts,
    MeasuredPatientsSchema,
)
from spectramr.config.schemas.data.scanner_twin_navigator import (
    ScannerTwinNavigatorSchema,
)
from spectramr.config.schemas.data.scanner_twin_option_rows import OptionRow
from spectramr.config.schemas.data.scanner_twin_paradigm import (
    ScannerTwinBlocksSchema,
    ScannerTwinEventsSchema,
    ScannerTwinRestSchema,
)
from spectramr.config.schemas.data.scanner_twin_phase_contrast import (
    ScannerTwinJetSchema,
    ScannerTwinPhaseContrastSchema,
    ScannerTwinVesselSchema,
)
from spectramr.config.schemas.data.scanner_twin_physics import ScannerTwinPhysicsSchema
from spectramr.config.schemas.data.scanner_twin_physiology import (
    ScannerTwinBloodFlowSchema,
)
from spectramr.config.schemas.data.scanner_twin_pulses import (
    DesignSchema,
    PulsesSchema,
    TransmitSchema,
)
from spectramr.config.schemas.data.scanner_twin_quantity import (
    ScannerTwinQuantitySchema,
)
from spectramr.config.schemas.data.scanner_twin_quantity_scans import (
    CarbonScanSchema,
    DefectSchema,
    DepotSchema,
    ElastographyScanSchema,
    FluorineScanSchema,
    FocusSchema,
    NeedleSchema,
    RatesSchema,
    SodiumScanSchema,
    StiffnessSchema,
    T1rhoScanSchema,
    ThermalSchema,
    ThermometryScanSchema,
    VentilationScanSchema,
    XenonScanSchema,
)
from spectramr.config.schemas.data.scanner_twin_quantity_spectra import (
    DeuteriumSchema,
    MegaPressSchema,
    PhosphorusSchema,
    PressSchema,
    SpectraScanSchema,
    SpectrumVoxelSchema,
)
from spectramr.config.schemas.data.scanner_twin_receive import (
    EchoErrorSchema,
    InterferenceSchema,
    MainsSchema,
    ReceiveBandSchema,
    Received,
    ReceiveSchema,
    SpikesSchema,
    ToneSchema,
)
from spectramr.config.schemas.data.scanner_twin_response import (
    ScannerTwinConditionSchema,
    ScannerTwinHrfSchema,
    ScannerTwinScheduleSchema,
)
from spectramr.config.schemas.data.scanner_twin_rodent import RodentSchema
from spectramr.config.schemas.data.scanner_twin_saturation import (
    ScannerTwinCestSchema,
    ScannerTwinMtSchema,
    ScannerTwinSaturationSchema,
    ScannerTwinSaturationTrainSchema,
)
from spectramr.config.schemas.data.scanner_twin_saturation_draw import (
    SaturationDrawSchema,
)
from spectramr.config.schemas.data.scanner_twin_saturation_vary import PoolValuesSchema
from spectramr.config.schemas.data.scanner_twin_scan import (
    FitLimitsSchema,
    ScanContrastSchema,
    ScanLabelsSchema,
    ScannedPatientsSchema,
    ScanSourceSchema,
    TissueValueSchema,
)
from spectramr.config.schemas.data.scanner_twin_session_drift import SessionDriftSchema
from spectramr.config.schemas.data.scanner_twin_spin import (
    ScannerTwinBloodHistorySchema,
    ScannerTwinExchangeSchema,
    ScannerTwinFibresSchema,
    ScannerTwinLabelledBloodSchema,
    ScannerTwinPerfusedSchema,
    ScannerTwinSpinPhysicsSchema,
    ScannerTwinTensorSchema,
)
from spectramr.config.schemas.data.scanner_twin_target_scan import (
    ScannerTwinTargetScanSchema,
)
from spectramr.config.schemas.data.scanner_twin_tracer import (
    ScannerTwinBolusSchema,
    ScannerTwinDelaysSchema,
    ScannerTwinTracerSchema,
)
from spectramr.config.schemas.data.scanner_twin_treatments import (
    ChemotherapyValuesSchema,
    RadiotherapyValuesSchema,
    SurgeryValuesSchema,
    TreatmentValuesSchema,
)
from spectramr.config.schemas.data.scanner_twin_vessel_disease import (
    ScannerTwinAneurysmSchema,
    ScannerTwinPlaqueSchema,
    ScannerTwinSeparationSchema,
    ScannerTwinSwirlSchema,
)
from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
)
from spectramr.config.schemas.data.scanner_twin_vessels import (
    ScannerTwinSlabVesselsSchema,
)
from spectramr.config.schemas.data.scanner_twin_volume import (
    ScannerTwinFlowVolumeSchema,
)
