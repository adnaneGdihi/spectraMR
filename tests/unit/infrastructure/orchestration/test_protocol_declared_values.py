"""SPEC-LIFECYCLE-001 F4, F5: values a campaign must declare itself are refused when absent or placeholders."""

import pytest

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.protocol_admission import refuse_protocol_violations
from spectramr.infrastructure.orchestration.protocol_declared_values import (
    refuse_anchor_without_source_retention,
    refuse_unnamed_or_mismatched_site,
)

pytestmark = pytest.mark.unit

PLACEHOLDER = "REQUIRED:held_out_site"
_ANCHOR = {"training": {"fine_tune": {"anchor": {"importance": "fisher", "weight": 0.1}}}}


def _campaign(evaluation=None):
    body = {
        "name": "c",
        "execution": "sequential",
        "stage_groups": [{"name": "g", "experiments": [{"name": "a", "config": "a.yaml"}]}],
    }
    if evaluation is not None:
        body["evaluation"] = evaluation
    return CampaignConfigSchema.model_validate(body)


def _reader(raw):
    return lambda _config: raw


def test_an_anchor_arm_without_source_retention_is_refused_naming_the_arm():
    with pytest.raises(ConfigurationError, match=r"\['a'\].*source_retention"):
        refuse_anchor_without_source_retention(_campaign(), _reader(_ANCHOR))


def test_an_arm_without_an_anchor_needs_no_source_retention():
    refuse_anchor_without_source_retention(_campaign(), _reader({"training": {}}))


def test_source_retention_with_a_known_direction_passes_and_an_unknown_metric_is_refused():
    ok = _campaign({"source_retention": {"metrics": ["psnr"], "max_drop": 0.5}})
    refuse_anchor_without_source_retention(ok, _reader(_ANCHOR))
    bad = _campaign({"source_retention": {"metrics": ["not_a_metric"], "max_drop": 0.5}})
    with pytest.raises(ConfigurationError, match="not_a_metric"):
        refuse_anchor_without_source_retention(bad, _reader(_ANCHOR))


def test_source_retention_has_no_default_tolerance():
    with pytest.raises(ValueError, match="max_drop"):
        _campaign({"source_retention": {"metrics": ["psnr"]}})


def test_the_placeholder_site_is_refused_in_the_evaluation_block_and_in_an_arm():
    with pytest.raises(ConfigurationError, match="placeholder"):
        refuse_unnamed_or_mismatched_site(_campaign({"held_out_site": PLACEHOLDER}), _reader({}))
    arm = {"data": {"split": {"test_sites": [PLACEHOLDER]}}}
    with pytest.raises(ConfigurationError, match=r"data\.split\.test_sites"):
        refuse_unnamed_or_mismatched_site(_campaign({"held_out_site": "S"}), _reader(arm))


def test_an_arm_site_must_equal_the_declared_held_out_site():
    arm = {"data": {"split": {"train_sites": ["T"]}}}
    with pytest.raises(ConfigurationError, match=r"differs from evaluation\.held_out_site"):
        refuse_unnamed_or_mismatched_site(_campaign({"held_out_site": "S"}), _reader(arm))
    refuse_unnamed_or_mismatched_site(
        _campaign({"held_out_site": "S"}), _reader({"data": {"split": {"train_sites": ["S"]}}})
    )


def test_the_submit_time_entry_calls_both_checks():
    with pytest.raises(ConfigurationError, match="source_retention"):
        refuse_protocol_violations(_campaign(), _reader(_ANCHOR))
    with pytest.raises(ConfigurationError, match="placeholder"):
        refuse_protocol_violations(_campaign({"held_out_site": PLACEHOLDER}), _reader({}))
