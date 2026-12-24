"""SPEC-LIFECYCLE-001 X3: campaign ``kind`` and the deleted second stage vocabulary.

Decision: ``kind: operation`` under array/parallel is refused in the SCHEMA, not the preflight. It
needs only the execution mode and the arm's own ``kind`` (no registry), it matches the existing
``_overrides_need_sequential_execution`` precedent, and it is then refused at load time, before any
submit, dry-run or audit path is reached. The order itself stays in the preflight (rule 5).
"""

import importlib.util
import pathlib
import re

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.campaign import (
    CampaignConfigSchema,
    CampaignExperimentSchema,
    CheckpointFromSchema,
)

pytestmark = pytest.mark.unit


def _arm(name="a", **extra):
    return {"name": name, "config": f"{name}.yaml", **extra}


def _seq(*groups):
    return {"name": "c", "execution": "sequential", "stage_groups": list(groups)}


def _group(name, *arms, depends_on=()):
    return {"name": name, "depends_on": list(depends_on), "experiments": list(arms)}


def _rejects(data, match):
    with pytest.raises(ValidationError, match=match):
        CampaignConfigSchema.model_validate(data)


def _must_raise(exc, fn, match):
    """AssertionError when ``fn`` does not raise ``exc`` matching ``match``."""
    try:
        fn()
    except exc as err:
        assert re.search(match, str(err), re.S), f"raised for another reason: {err}"
        return
    raise AssertionError(f"{exc.__name__} not raised")


# --- green: today's _validate_execution_mode and stage-group validation ---------------------------


def test_sequential_needs_stage_groups():
    _rejects({"name": "c", "execution": "sequential"}, "require 'stage_groups'")


def test_sequential_refuses_a_flat_experiments_list():
    _rejects({**_seq(_group("g", _arm())), "experiments": [_arm("b")]}, "must use 'stage_groups'")


def test_depends_on_must_name_a_group():
    _rejects(_seq(_group("g", _arm(), depends_on=["nope"])), "unknown group 'nope'")


def test_checkpoint_from_must_name_a_group_and_an_arm():
    ref = {"stage": "nope", "experiment": "a"}
    _rejects(_seq(_group("g", _arm("b", checkpoint_from=ref))), "unknown stage 'nope'")
    ref = {"stage": "p", "experiment": "zzz"}
    _rejects(
        _seq(_group("p", _arm()), _group("g", _arm("b", checkpoint_from=ref), depends_on=["p"])),
        "unknown experiment 'zzz'",
    )


def test_array_and_parallel_shapes():
    _rejects({"name": "c", "execution": "array"}, "require 'experiments'")
    _rejects(
        {
            "name": "c",
            "execution": "array",
            "experiments": [_arm()],
            "stage_groups": [_group("g", _arm())],
        },
        "not 'stage_groups'",
    )
    _rejects({"name": "c", "execution": "parallel"}, "require 'experiments'")


def test_the_schema_has_no_order_check_so_it_accepts_an_illegal_stage_order():
    """The order lives in the preflight; the schema holds only structure (rule 5)."""
    ref = {"stage": "p", "experiment": "a"}
    cfg = CampaignConfigSchema.model_validate(
        _seq(_group("p", _arm()), _group("g", _arm("b", checkpoint_from=ref), depends_on=["p"]))
    )
    assert cfg.stage_groups[1].experiments[0].checkpoint_from.stage == "p"


def test_a_list_checkpoint_from_is_a_shape_the_schema_accepts():
    # Rewritten on purpose: the list is valid for an operation arm; a train arm's list is refused by the preflight.
    ref = [{"stage": "p", "experiment": "a"}, {"stage": "p", "experiment": "a"}]
    arm = CampaignExperimentSchema.model_validate(_arm("b", checkpoint_from=ref))
    assert len(arm.checkpoint_parents) == 2
    assert CheckpointFromSchema(stage="p", experiment="a").inject_as == "model.checkpoint_path"


def test_an_unknown_experiment_key_is_still_refused():
    # Rewritten on purpose (W0.7): `kind` is now a declared key, so the probe uses another one.
    with pytest.raises(ValidationError, match="Extra inputs"):
        CampaignExperimentSchema.model_validate(_arm(stage="operation"))


# --- green (flipped in W0.7): the kind field and where it is refused -------------------------------------------------


def test_kind_defaults_to_train():
    assert CampaignExperimentSchema.model_validate(_arm()).kind == "train"


def test_kind_operation_is_accepted_under_sequential():
    ref = {"stage": "p", "experiment": "a"}
    CampaignConfigSchema.model_validate(
        _seq(
            _group("p", _arm()),
            _group("g", _arm("b", kind="operation", checkpoint_from=ref), depends_on=["p"]),
        )
    )


def test_kind_operation_under_array_is_refused():
    data = {"name": "c", "execution": "array", "experiments": [_arm(kind="operation")]}
    _must_raise(
        ValidationError, lambda: CampaignConfigSchema.model_validate(data), "operation.*sequential"
    )


def test_kind_operation_under_parallel_is_refused():
    data = {"name": "c", "execution": "parallel", "experiments": [_arm(kind="operation")]}
    _must_raise(
        ValidationError, lambda: CampaignConfigSchema.model_validate(data), "operation.*sequential"
    )


def test_kind_operation_in_parallel_stage_groups_is_refused():
    data = {
        "name": "c",
        "execution": "parallel",
        "stage_groups": [_group("g", _arm(kind="operation"))],
    }
    _must_raise(
        ValidationError, lambda: CampaignConfigSchema.model_validate(data), "operation.*sequential"
    )


def test_an_unknown_kind_is_refused_by_name():
    _must_raise(
        ValidationError,
        lambda: CampaignExperimentSchema.model_validate(_arm(kind="evaluate")),
        "kind.*train.*operation",
    )


# --- the second stage vocabulary is gone (rule 17) --------------------------------------------------

_MODULE = "spectramr.config.schemas.multi_stage_config_validator"


def test_the_second_stage_vocabulary_is_deleted():
    assert importlib.util.find_spec(_MODULE) is None


def test_nothing_imports_the_deleted_module():
    root = pathlib.Path(__file__).resolve().parents[4]
    pattern = re.compile(r"^\s*(from|import)\s+\S*multi_stage_config_validator", re.M)
    here = pathlib.Path(__file__).resolve()
    hits = [
        str(p.relative_to(root))
        for base in ("src", "scripts", "tests")
        for p in (root / base).rglob("*.py")
        if p != here and pattern.search(p.read_text(errors="ignore"))
    ]
    assert hits == []


def test_an_operation_arm_takes_no_config_overrides():
    data = _seq(_group("g", _arm(kind="operation", config_overrides={"run.seed": 3})))
    _rejects(data, "operations, which take no config_overrides")
    campaign_wide = {
        **_seq(_group("g", _arm(kind="operation"))),
        "config_overrides": {"run.seed": 3},
    }
    _rejects(campaign_wide, "take no config_overrides")


def test_unknown_arm_kind_is_refused():
    with pytest.raises(ValidationError):
        CampaignExperimentSchema.model_validate(_arm(kind="campaign"))


def test_enum_kind_equals_its_yaml_spelling():
    from spectramr.config.schemas.enums import ConfigKind

    assert ConfigKind.OPERATION == "operation" and ConfigKind.TRAIN == "train"


def test_ablation_axes_under_sequential_execution_are_refused_naming_field_and_mode():
    data = _seq(_group("g", _arm()))
    data["ablation_axes"] = [{"config_path": "run.seed", "values": [1, 2, 3]}]
    _rejects(data, "ablation_axes.*execution: sequential")


def test_checkpoint_from_takes_a_list_in_source_order_and_an_empty_list_is_refused():
    refs = [{"stage": "a", "experiment": "x"}, {"stage": "a", "experiment": "y"}]
    cfg = CampaignConfigSchema.model_validate(
        _seq(
            _group("a", _arm("x"), _arm("y")),
            _group("b", _arm("m", kind="operation", checkpoint_from=refs), depends_on=["a"]),
        )
    )
    arm = cfg.stage_groups[1].experiments[0]
    assert [r.experiment for r in arm.checkpoint_parents] == ["x", "y"]
    _rejects(_seq(_group("a", _arm("x", checkpoint_from=[]))), "empty list")


def test_a_list_entry_naming_an_unknown_experiment_is_refused():
    refs = [{"stage": "a", "experiment": "x"}, {"stage": "a", "experiment": "nope"}]
    _rejects(
        _seq(_group("a", _arm("x")), _group("b", _arm("m", checkpoint_from=refs), depends_on=["a"])),
        "unknown experiment 'nope'",
    )
