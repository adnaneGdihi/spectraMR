"""ConfigHealthChecker, composed from one mixin module per theme."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckReport

from .acceleration_schedule import AccelerationScheduleHealthChecks
from .accelerator_support import AcceleratorSupportHealthChecks
from .adapter_chain import AdapterChainHealthChecks
from .adversarial import AdversarialHealthChecks
from .attribution import AttributionHealthChecks
from .bloch_arms import BlochArmHealthChecks
from .bloch_grounded import BlochGroundedHealthChecks
from .channel_audit import ChannelAuditHealthChecks
from .channel_derivation import ChannelDerivationSupport
from .channel_traits import ChannelTraitSupport
from .checkpoint_selection import CheckpointSelectionHealthChecks
from .checkpoints import CheckpointHealthChecks
from .cluster_paths import ClusterPathHealthChecks
from .coil_processing import CoilProcessingHealthChecks
from .compile_complex import CompileComplexHealthChecks
from .conditioning import ConditioningHealthChecks
from .contrast_agnostic import ContrastAgnosticHealthChecks
from .curriculum import CurriculumHealthChecks
from .data_consistency import DataConsistencyHealthChecks
from .data_contract import DataContractHealthChecks
from .data_model_compat import DataModelCompatHealthChecks
from .deepspeed import DeepSpeedHealthChecks
from .deepspeed_install import DeepSpeedInstallHealthChecks
from .deepspeed_runtime import DeepSpeedRuntimeHealthChecks
from .distributed import DistributedHealthChecks
from .domain_alignment import DomainAlignmentHealthChecks
from .domain_alignment_compare import DomainAlignmentComparisonSupport
from .domain_alignment_width import DomainAlignmentWidthSupport
from .field_physics import FieldPhysicsHealthChecks
from .identity_paths import IdentityPathHealthChecks
from .loader_workers import LoaderWorkerHealthChecks
from .loss_declarations import LossDeclarationHealthChecks
from .loss_domain import LossDomainHealthChecks
from .loss_metric_domain import LossMetricDomainHealthChecks
from .markers import MarkerHealthChecks
from .masks import MaskHealthChecks
from .metric_declarations import MetricDeclarationHealthChecks
from .metric_routing import MetricRoutingHealthChecks
from .metrics import MetricHealthChecks
from .multi_contrast import MultiContrastHealthChecks
from .namespace_axis import NamespaceAxisHealthChecks
from .nex_records import NexRecordHealthChecks
from .normalization import NormalizationHealthChecks
from .operator_id import OperatorIdHealthChecks
from .option_surface import OptionSurfaceHealthChecks
from .orchestrator import run_all_checks as _run_all_checks
from .output_dir import OutputDirHealthChecks
from .output_domain import OutputDomainHealthChecks
from .paradigm_fields import ParadigmFieldHealthChecks
from .phase3_model import Phase3ModelHealthChecks
from .physics_config import PhysicsConfigHealthChecks
from .precision import PrecisionHealthChecks
from .registry import RegistryHealthChecks
from .research_harness import ResearchHarnessHealthChecks
from .reverse_process import ReverseProcessHealthChecks
from .scientific_metadata import ScientificMetadataHealthChecks
from .score_models import ScoreModelHealthChecks
from .self_supervised import SelfSupervisedHealthChecks
from .spatial_layout import SpatialLayoutHealthChecks
from .support import HealthCheckSupport
from .timesteps import TimestepHealthChecks
from .trajectory import TrajectoryHealthChecks
from .tta import TestTimeAdaptationHealthChecks
from .undersampling import UndersamplingHealthChecks
from .validation_cadence import ValidationCadenceHealthChecks
from .validation_wiring import ValidationWiringHealthChecks
from .vendor import VendorHealthChecks
from .vf_family import VirtualFiducialHealthChecks
from .workflow import WorkflowHealthChecks
from .workflow_axes import WorkflowAxisHealthChecks
from .workflow_dataset import WorkflowDatasetHealthChecks
from .workflow_signal import WorkflowSignalHealthChecks


class ConfigHealthChecker(
    HealthCheckSupport,
    ChannelTraitSupport,
    ChannelDerivationSupport,
    DomainAlignmentHealthChecks,
    DomainAlignmentWidthSupport,
    DomainAlignmentComparisonSupport,
    RegistryHealthChecks,
    ValidationWiringHealthChecks,
    NamespaceAxisHealthChecks,
    Phase3ModelHealthChecks,
    DataContractHealthChecks,
    SpatialLayoutHealthChecks,
    LossDeclarationHealthChecks,
    LossDomainHealthChecks,
    LossMetricDomainHealthChecks,
    OutputDomainHealthChecks,
    PhysicsConfigHealthChecks,
    OptionSurfaceHealthChecks,
    PrecisionHealthChecks,
    CheckpointSelectionHealthChecks,
    ScientificMetadataHealthChecks,
    MetricHealthChecks,
    MetricDeclarationHealthChecks,
    MetricRoutingHealthChecks,
    ParadigmFieldHealthChecks,
    CoilProcessingHealthChecks,
    UndersamplingHealthChecks,
    AttributionHealthChecks,
    MaskHealthChecks,
    ReverseProcessHealthChecks,
    DataConsistencyHealthChecks,
    MultiContrastHealthChecks,
    VendorHealthChecks,
    DataModelCompatHealthChecks,
    AdversarialHealthChecks,
    AccelerationScheduleHealthChecks,
    TimestepHealthChecks,
    ValidationCadenceHealthChecks,
    NexRecordHealthChecks,
    AcceleratorSupportHealthChecks,
    CompileComplexHealthChecks,
    WorkflowHealthChecks,
    WorkflowAxisHealthChecks,
    WorkflowSignalHealthChecks,
    WorkflowDatasetHealthChecks,
    NormalizationHealthChecks,
    DistributedHealthChecks,
    DeepSpeedHealthChecks,
    DeepSpeedRuntimeHealthChecks,
    DeepSpeedInstallHealthChecks,
    ChannelAuditHealthChecks,
    ClusterPathHealthChecks,
    AdapterChainHealthChecks,
    IdentityPathHealthChecks,
    OutputDirHealthChecks,
    FieldPhysicsHealthChecks,
    BlochGroundedHealthChecks,
    ResearchHarnessHealthChecks,
    VirtualFiducialHealthChecks,
    MarkerHealthChecks,
    CheckpointHealthChecks,
    ConditioningHealthChecks,
    TestTimeAdaptationHealthChecks,
    ScoreModelHealthChecks,
    SelfSupervisedHealthChecks,
    TrajectoryHealthChecks,
    OperatorIdHealthChecks,
    ContrastAgnosticHealthChecks,
    BlochArmHealthChecks,
    CurriculumHealthChecks,
    LoaderWorkerHealthChecks,
):
    """Validates configuration completeness and compatibility.

    Checks include:
    - Required fields presence
    - Model type registry lookup
    - Strategy registry compatibility
    - Loss weight sanity checks
    - Physics configuration validation
    """

    def __init__(self) -> None:
        self._model_registry: set[str] | None = None
        self._strategy_registry: set[str] | None = None
        self._loss_registry: set[str] | None = None

    run_all_checks = _run_all_checks


def validate_config_health(
    config: TrainingSettings, *, log_summary: bool = True
) -> HealthCheckReport:
    """Convenience function to validate config at pipeline start.

    Runs all health checks and logs a summary. Callers can inspect
    ``report.passed`` for an overall pass/fail and ``report.errors`` /
    ``report.warnings`` for actionable details (e.g. to filter for
    domain-alignment errors and abort the pipeline before bootstrap).

    Args:
        log_summary: emit the ``Config Health: n/m checks passed`` line and the
            per-failure records. Pass ``False`` when the caller republishes the
            results through its own surface (the witness adapter does).
    """
    checker = ConfigHealthChecker()
    report = checker.run_all_checks(config)
    if log_summary:
        report.log_summary()
    return report
