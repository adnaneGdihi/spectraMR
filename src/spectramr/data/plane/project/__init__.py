"""The project transforms on the plane.

Each class keeps its owner's name and constructor (the checkpoint signature hashes class names),
so the switch is an import change. A class whose work is a Rust stage (``transforms::project``)
names it in ``_plane_stage`` and holds no voxel logic; a class that needs Python (a sidecar read,
the Python logger) is a Python step running the owner's ``apply_transform``. Nothing here is
registered; the chain builder reaches them through ``chain_classes.PLANE``.
"""

from spectramr.data.plane.project import declared_resize  # noqa: F401  (registers "resize")
from spectramr.data.plane.project.acquired_extent import (
    RefuseSpatialAugmentationOfPaddedSlice,
    StampAcquiredExtent,
)
from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement
from spectramr.data.plane.project.acquisition_metadata import LoadAcquisitionMetadata
from spectramr.data.plane.project.brain_extraction import BrainExtraction
from spectramr.data.plane.project.canonical_orientation import CanonicalOrientation
from spectramr.data.plane.project.chain_bookkeeping import (
    _KSpaceToInputTransform,
    _NoOpTransform,
    _SyncSubjectAttributes,
    _ValDebugStats,
)
from spectramr.data.plane.project.coil_subset import CoilDropout, CoilSubset
from spectramr.data.plane.project.coil_whitening import CoilWhitening
from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking
from spectramr.data.plane.project.coordinate_grid import CoordinateGridTransform
from spectramr.data.plane.project.deface import Deface
from spectramr.data.plane.project.diffusion_motion import DiffusionMotionCorrection
from spectramr.data.plane.project.digital_twin_degradation import DigitalTwinDegradation
from spectramr.data.plane.project.dwi_metadata import LoadDWIMetadata
from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform
from spectramr.data.plane.project.foreground_mask_extractor import ForegroundMaskExtractor
from spectramr.data.plane.project.geometric import (
    EnsureSpatialConsistency,
    SmartGeometricStandardization,
)
from spectramr.data.plane.project.gibbs_unringing import GibbsUnringing
from spectramr.data.plane.project.graph_encoding import GraphEncodingTransform
from spectramr.data.plane.project.hardware_unwarp import HardwareUnwarp
from spectramr.data.plane.project.homomorphic_bias_field import (
    HomomorphicBiasFieldCorrection,
    HomomorphicBiasFieldDecomposition,
)
from spectramr.data.plane.project.image_undersampling import RetrospectiveImageUndersampling
from spectramr.data.plane.project.intensity_augmentation import (
    RandomBrightness,
    RandomContrast,
    RandomMotionBlur,
    RandomRicianNoise,
)
from spectramr.data.plane.project.joint_rotation import JointKSpaceImageRotation
from spectramr.data.plane.project.kept_measurement import KeptMeasurementCheck
from spectramr.data.plane.project.kspace_coil_transforms import (
    CoilCombineTransform,
    ComplexToRealTransform,
)
from spectramr.data.plane.project.kspace_truncation import KSpaceTruncation
from spectramr.data.plane.project.meta_task import MetaTaskUndersample
from spectramr.data.plane.project.minimum_spatial_size import _EnsureMinimumSpatialSize
from spectramr.data.plane.project.multi_echo import BundleMultiEcho
from spectramr.data.plane.project.n4_bias_field import N4BiasFieldCorrection
from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform
from spectramr.data.plane.project.normalise_to_template import NormaliseToTemplate
from spectramr.data.plane.project.normalization import (
    ImageNormalizationTransform,
    KSpaceNormalizationTransform,
)
from spectramr.data.plane.project.operator_consistent_augmentation import (
    OperatorConsistentAugmentation,
)
from spectramr.data.plane.project.phase_residual import PhaseResidualTransform
from spectramr.data.plane.project.physics_sync import PhysicsSynchronization
from spectramr.data.plane.project.qmap_ulf_operator import SimulateULFFromQMaps
from spectramr.data.plane.project.realistic_degradations import RandomB0Distortion
from spectramr.data.plane.project.register_to_reference import RegisterToReference
from spectramr.data.plane.project.resample_to_reference import _ResampleToReferenceTransform
from spectramr.data.plane.project.resolution_degradation import ResolutionDegradation
from spectramr.data.plane.project.scout_acquisition import ScoutAcquisitionTransform
from spectramr.data.plane.project.series_motion import SeriesMotionCorrection
from spectramr.data.plane.project.sim2rank_degradation import Sim2RankDegradationTransform
from spectramr.data.plane.project.slab_transforms import SelectMiddleSlice, SlabToChannel
from spectramr.data.plane.project.slice_profile import SliceProfileTransform
from spectramr.data.plane.project.slice_timing import SliceTimingCorrection
from spectramr.data.plane.project.spatial_smoothing import SpatialSmoothing
from spectramr.data.plane.project.spiral_trajectory_sim import MRFSpiralTrajectorySimulation
from spectramr.data.plane.project.susceptibility_unwarp import SusceptibilityUnwarp
from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput
from spectramr.data.plane.project.synthetic_lesion import SyntheticLesionTransform
from spectramr.data.plane.project.synthetic_marker import SyntheticMarkerTransform
from spectramr.data.plane.project.target_scanner import TargetScanner
from spectramr.data.plane.project.temporal_aug import (
    FrameDropoutTransform,
    PhaseShiftTransform,
    TemporalFlipTransform,
)
from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.data.plane.project.transforms import NormalizeTransform
from spectramr.data.plane.project.ulf_noise_gate import NoiseGateTransform

__all__ = [
    "AcquiredMeasurement",
    "BrainExtraction",
    "BundleMultiEcho",
    "CanonicalOrientation",
    "CoilCombineTransform",
    "CoilDropout",
    "CoilSubset",
    "CoilWhitening",
    "ComplementaryRepMasking",
    "ComplexToRealTransform",
    "CoordinateGridTransform",
    "Deface",
    "DiffusionMotionCorrection",
    "DigitalTwinDegradation",
    "ESPIRiTSensitivityTransform",
    "EnsureSpatialConsistency",
    "ForegroundMaskExtractor",
    "FrameDropoutTransform",
    "GibbsUnringing",
    "GraphEncodingTransform",
    "HardwareUnwarp",
    "HomomorphicBiasFieldCorrection",
    "HomomorphicBiasFieldDecomposition",
    "ImageNormalizationTransform",
    "JointKSpaceImageRotation",
    "KSpaceNormalizationTransform",
    "KSpaceTruncation",
    "KeptMeasurementCheck",
    "LoadAcquisitionMetadata",
    "LoadDWIMetadata",
    "MRFSpiralTrajectorySimulation",
    "MetaTaskUndersample",
    "N4BiasFieldCorrection",
    "NoiseGateTransform",
    "NonCartesianSimulationTransform",
    "NormaliseToTemplate",
    "NormalizeTransform",
    "OperatorConsistentAugmentation",
    "PhaseResidualTransform",
    "PhaseShiftTransform",
    "PhysicsInformedMasking",
    "PhysicsSynchronization",
    "RandomB0Distortion",
    "RandomBrightness",
    "RandomContrast",
    "RandomMotionBlur",
    "RandomRicianNoise",
    "RefuseSpatialAugmentationOfPaddedSlice",
    "RegisterToReference",
    "ResolutionDegradation",
    "RetrospectiveImageUndersampling",
    "SVDCoilCompressionOnInput",
    "ScoutAcquisitionTransform",
    "SelectMiddleSlice",
    "SeriesMotionCorrection",
    "Sim2RankDegradationTransform",
    "SimulateULFFromQMaps",
    "SlabToChannel",
    "SliceProfileTransform",
    "SliceTimingCorrection",
    "SmartGeometricStandardization",
    "SpatialSmoothing",
    "StampAcquiredExtent",
    "SusceptibilityUnwarp",
    "SyntheticLesionTransform",
    "SyntheticMarkerTransform",
    "TargetScanner",
    "TemporalFlipTransform",
    "TracedCompose",
    "_EnsureMinimumSpatialSize",
    "_KSpaceToInputTransform",
    "_NoOpTransform",
    "_ResampleToReferenceTransform",
    "_SyncSubjectAttributes",
    "_ValDebugStats",
]
