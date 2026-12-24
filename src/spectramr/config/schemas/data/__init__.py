"""Data configuration schema.

This module contains the unified configuration for data loading: one
``source.root`` plus one ``dataset_type`` describe where the data is and how it
is structured.
"""

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.config.schemas.collation import CollationConfigSchema
from spectramr.config.schemas.data.acquisition_params import (
    AcquisitionParamsSchema,
    ReferenceTissuePanelConfig,
)
from spectramr.config.schemas.data.auxiliary import (
    CoordinateEmissionConfigSchema,
    LatentDiffusionConfigSchema,
    MetaLearningConfigSchema,
)
from spectramr.config.schemas.data.bart import (  # noqa: F401
    BartConfigSchema,
)
from spectramr.config.schemas.data.coils import (  # noqa: F401
    CoilDropoutConfigSchema,
    CoilsConfigSchema,
    CoilWhiteningConfigSchema,
)
from spectramr.config.schemas.data.constants import (  # noqa: F401
    CANONICAL_DATASET_TYPES,
    DATASET_TYPE_ALIASES,
    M4RAW_DATASET_TYPES,
)
from spectramr.config.schemas.data.contrast import (
    ContrastConfigSchema,
    ManifestRoleConfigSchema,
    MultiContrastConfigSchema,
)
from spectramr.config.schemas.data.expose import (  # noqa: F401
    DataExposeConfigSchema,
    DataStagingConfigSchema,
)
from spectramr.config.schemas.data.geometry import (  # noqa: F401
    CropOrPadConfigSchema,
    CropStrategy,
    Interpolation,
    PaddingMode,
    ResampleConfigSchema,
    ResampleStrategy,
)
from spectramr.config.schemas.data.groups import DataGroupsConfigSchema
from spectramr.config.schemas.data.ingestion_native import (  # noqa: F401
    FmriConfigSchema,
    IsmrmrdConfigSchema,
    OracleBssfpConfigSchema,
)
from spectramr.config.schemas.data.ingestion_paired import (  # noqa: F401
    BidsPairedConfigSchema,
    FieldRefConfigSchema,
    PngPairedConfigSchema,
)
from spectramr.config.schemas.data.layout_check import LayoutCheckConfigSchema  # noqa: F401
from spectramr.config.schemas.data.loader import (  # noqa: F401
    PREFETCH_AUTO,
    DataLoaderConfigSchema,
    validate_prefetch_factor,
)
from spectramr.config.schemas.data.modality_maps import (  # noqa: F401
    AcquisitionMetadataSource,
    PhaseContrastConfigSchema,
    QuantitativeConfigSchema,
    QuantitativeMap,
)
from spectramr.config.schemas.data.modality_signal import (  # noqa: F401
    AcquisitionMetadataConfigSchema,
    PerfusionConfigSchema,
    SpectroscopyConfigSchema,
)
from spectramr.config.schemas.data.modes import (  # noqa: F401
    DataModesSchema,
    ModeConfigSchema,
    ModeSamplerSchema,
    SamplerType,
)
from spectramr.config.schemas.data.mrixfields import (
    MRIxFieldsDataConfigSchema,
)
from spectramr.config.schemas.data.multidomain import (  # noqa: F401
    DomainBalancingStrategy,
    DomainConfigSchema,
    MultiDomainConfigSchema,
)
from spectramr.config.schemas.data.outputs import (  # noqa: F401
    ModeOutputSchema,
    MultiChannelOutputSchema,
    OutputChannelSchema,
    TemporalOutputSchema,
    WriterFormat,
)
from spectramr.config.schemas.data.pairing import (  # noqa: F401
    DataPairingConfigSchema,
)
from spectramr.config.schemas.data.precision import PrecisionConfigSchema  # noqa: F401
from spectramr.config.schemas.data.processing import (  # noqa: F401
    DataProcessingConfigSchema,
    TransformSpecSchema,
)
from spectramr.config.schemas.data.root import (
    DataConfigSchema,
)
from spectramr.config.schemas.data.sampling import (  # noqa: F401
    DataSamplingConfigSchema,
)
from spectramr.config.schemas.data.source_block import (  # noqa: F401
    DataSourceConfigSchema,
)
from spectramr.config.schemas.data.sources import (
    CachingPolicy,
    DatasetSourceSchema,
    PriorLoadingConfigSchema,
)
from spectramr.config.schemas.data.split_domain import (  # noqa: F401
    DataDomainConfigSchema,
    DataSplitConfigSchema,
    FewShotConfigSchema,
)
from spectramr.config.schemas.data.temporal import (
    TemporalConfigSchema,
)
from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema

__all__ = [
    "AcquisitionMetadataConfigSchema",
    "AcquisitionParamsSchema",
    "AugmentationConfigSchema",
    "CachingPolicy",
    "CoilsConfigSchema",
    "CollationConfigSchema",
    "ContrastConfigSchema",
    "CoordinateEmissionConfigSchema",
    "DataAcquisitionSchema",
    "DataConfigSchema",
    "DataExposeConfigSchema",
    "DataGroupsConfigSchema",
    "DataLoaderConfigSchema",
    "DatasetSourceSchema",
    "DomainConfigSchema",
    "LatentDiffusionConfigSchema",
    "MRIxFieldsDataConfigSchema",
    "ManifestRoleConfigSchema",
    "MetaLearningConfigSchema",
    "ModeOutputSchema",
    "MultiChannelOutputSchema",
    "MultiContrastConfigSchema",
    "MultiDomainConfigSchema",
    "OutputChannelSchema",
    "PriorLoadingConfigSchema",
    "QuantitativeConfigSchema",
    "ReferenceTissuePanelConfig",
    "TemporalConfigSchema",
    "TemporalOutputSchema",
]
