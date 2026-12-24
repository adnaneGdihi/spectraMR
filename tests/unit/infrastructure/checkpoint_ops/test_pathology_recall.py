"""SPEC-LIFECYCLE-001 U2: pathology_recall is declared and refuses by name until a lesion detector exists."""

import pytest

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.pathology_recall_op import PathologyRecallOpConfig
from spectramr.infrastructure.checkpoint_ops import pathology_recall as op
from spectramr.infrastructure.checkpoint_ops import registry
from tests.fixtures.calibration_cohort import Scale, cohort
from tests.unit.infrastructure.checkpoint_ops._calibration_support import ctx_of

pytestmark = pytest.mark.unit


def test_registered_and_refused_by_name_before_any_weight_is_loaded(tmp_path):
    entry = registry.get_checkpoint_op("pathology_recall")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.cls.max_sources == 1
    ctx = ctx_of(PathologyRecallOpConfig(), Scale(0.9), Scale(0.0), cohort(), tmp_path)
    loaded = []
    object.__setattr__(ctx, "load_weights", lambda i, part: loaded.append(part))
    with pytest.raises(NotImplementedError, match=r"lesion detector.*infarct"):
        op.PathologyRecall().run(ctx)
    assert loaded == []


def test_unknown_knobs_are_refused():
    with pytest.raises(ValueError, match="extra_forbidden"):
        PathologyRecallOpConfig(output_artefact="x.json")
