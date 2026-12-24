from spectramr.config.schemas.data.constants import PAIRED_NIFTI_DATASET_TYPES
from spectramr.infrastructure.validation.config_health import loader_workers


def test_one_sample_per_record_set_is_the_paired_types_plus_mrixfields() -> None:
    assert (
        PAIRED_NIFTI_DATASET_TYPES | {"mrixfields"} == loader_workers._PAIRED_NIFTI_PLUS_MRIXFIELDS
    )
