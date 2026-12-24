"""SPEC-LIFECYCLE-001 I3: the provenance manifest, required since schema 2."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from spectramr.infrastructure.checkpointing import manifest as m
from spectramr.infrastructure.checkpointing import payload


def _valid() -> dict[str, Any]:
    return {
        "run": {
            "config_fingerprint": "0123456789ab",
            "git_sha": "a" * 40,
            "git_dirty": False,
            "seed": 1,
            "run_id": "r1",
            "library_versions": {"torch": "2"},
        },
        "data": {
            "split_hashes": {"train": "h"},
            "split_identity": "file",
            "prior_hash": "declared-none",
            "normalization": {},
            "complex_convention": "unannotated",
        },
    }


def test_sections_are_closed_and_ordered() -> None:
    assert m.MANIFEST_SECTIONS == (
        "run",
        "data",
        "lifecycle",
        "calibration",
        "certificates",
        "export",
        "converted",
    )
    assert set(m.Manifest.__annotations__) == set(m.MANIFEST_SECTIONS)


def test_run_and_data_are_required_the_rest_are_not() -> None:
    assert m.Manifest.__required_keys__ == frozenset(m.REQUIRED_SECTIONS) == {"run", "data"}
    assert m.Manifest.__optional_keys__ == {
        "lifecycle",
        "calibration",
        "certificates",
        "export",
        "converted",
    }


def test_section_fields() -> None:
    assert set(m.RunSection.__annotations__) == {
        "config_fingerprint", "git_sha", "git_dirty", "seed", "run_id",
        "library_versions", "peak_memory_gb",
    }  # fmt: skip
    assert m.RunSection.__optional_keys__ == {"peak_memory_gb"}
    assert set(m.DataSection.__annotations__) >= {
        "split_hashes", "prior_hash", "normalization", "complex_convention",
    }  # fmt: skip
    assert m.DataSection.__optional_keys__ == frozenset()
    assert m.LifecycleSection.__required_keys__ == {"stage", "parents", "history"}
    assert m.LifecycleSection.__optional_keys__ == {
        "operation", "frozen", "unfreeze", "trainable", "released_part", "adapter_key",
        "shadow_dtype",
    }  # fmt: skip
    assert set(m.CalibrationSection.__annotations__) == {
        "alpha", "n", "score", "aggregation", "tie_rule", "groups", "grouping",
        "unseen_group", "table_sha256", "weights_sha256", "input_sampling", "transform_signature",
    }  # fmt: skip
    assert set(m.ExportSection.__annotations__) == {
        "precision", "quant_spec_hash", "quant_method", "pinned_scopes", "pinned_dtype",
        "normalization_hash", "calibration_manifest_sha",
    }  # fmt: skip
    assert m.ExportSection.__required_keys__ == {"precision", "quant_spec_hash"}


def test_the_manifest_is_a_required_key_of_the_v2_meta() -> None:
    assert payload.SCHEMA_VERSION == 2
    assert "ops" in payload.PARTS
    assert "manifest" in payload.Meta.__annotations__


def test_prototype_is_not_mounted_anywhere() -> None:
    assert "manifest" not in payload.PARTS
    assert not hasattr(payload, "build_manifest")


def test_validate_refuses_version_3_as_a_newer_build() -> None:
    state = {"meta": {"schema_version": 3}, "models": {}}
    with pytest.raises(payload.SchemaVersionError, match="schema_version 3"):
        payload.validate(state, source="x.pt")


def test_valid_manifest_is_returned() -> None:
    meta = {"manifest": _valid()}
    assert m.require_manifest(meta, context="resume") == meta["manifest"]


@pytest.mark.parametrize("field", sorted(m.RunSection.__required_keys__))
def test_missing_run_field_refuses(field: str) -> None:
    meta = {"manifest": _valid()}
    del meta["manifest"]["run"][field]
    with pytest.raises(ValueError, match=field):
        m.require_manifest(meta, context="resume")


@pytest.mark.parametrize("field", sorted(m.DataSection.__required_keys__))
def test_missing_data_field_refuses(field: str) -> None:
    meta = {"manifest": _valid()}
    del meta["manifest"]["data"][field]
    with pytest.raises(ValueError, match=field):
        m.require_manifest(meta, context="resume")


@pytest.mark.parametrize("section", m.REQUIRED_SECTIONS)
def test_missing_required_section_refuses(section: str) -> None:
    meta = {"manifest": _valid()}
    del meta["manifest"][section]
    with pytest.raises(ValueError, match=section):
        m.require_manifest(meta, context="resume")


def test_a_handoff_refuses_a_missing_manifest() -> None:
    with pytest.raises(ValueError, match="manifest"):
        m.require_manifest({}, context="handoff")


# Schema 2 removes the tolerance: an absent manifest raises in every context.
@pytest.mark.parametrize("context", ["handoff", "resume", "infer"])
def test_an_absent_manifest_raises_in_every_context(context) -> None:
    with pytest.raises(ValueError, match="meta\\['manifest'\\]"):
        m.require_manifest({}, context=context)


def test_a_converted_manifest_with_a_defaulted_value_is_refused_at_handoff_only() -> None:
    manifest = _valid()
    manifest["run"]["git_sha"] = m.DEFAULTED
    manifest["converted"] = {"from_schema": 1, "tool": "t", "recovered": {}, "defaulted": ["git_sha"]}
    meta = {"manifest": manifest}
    for context in ("resume", "infer"):
        assert m.require_manifest(meta, context=context) == manifest
    with pytest.raises(ValueError, match=r"converted checkpoint.*\['git_sha'\]"):
        m.require_manifest(meta, context="handoff")


def test_recorded_fingerprint_maps_a_marker_to_none() -> None:
    meta = {"manifest": _valid()}
    assert m.recorded_fingerprint(meta) == "0123456789ab"
    meta["manifest"]["run"]["config_fingerprint"] = m.DEFAULTED
    assert m.recorded_fingerprint(meta) is None
    assert m.recorded_fingerprint({}) is None


@pytest.mark.parametrize("context", ["handoff", "resume", "infer"])
def test_a_present_but_none_manifest_is_malformed_everywhere(context) -> None:
    with pytest.raises(ValueError, match="manifest"):
        m.require_manifest({"manifest": None}, context=context)


def test_an_unknown_context_raises() -> None:
    with pytest.raises(ValueError, match="context"):
        m.require_manifest({}, context="export")  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["config_fingerprint", "git_sha"])
def test_none_in_a_required_field_refuses(field: str) -> None:
    # capture.py:182 never passes git_sha today; the fingerprint resolver fails open.
    meta = {"manifest": _valid()}
    meta["manifest"]["run"][field] = None
    with pytest.raises(ValueError, match=field):
        m.require_manifest(meta, context="resume")


def test_unknown_section_raises() -> None:
    meta = {"manifest": {**_valid(), "extras": {}}}
    with pytest.raises(ValueError, match="extras"):
        m.require_manifest(meta, context="resume")


def test_tensor_in_meta_raises() -> None:
    meta = {"manifest": copy.deepcopy(_valid())}
    meta["manifest"]["lifecycle"] = {
        "stage": "pretrain", "parents": [], "history": [], "frozen": torch.zeros(2),
    }  # fmt: skip
    with pytest.raises(ValueError, match="tensor"):
        m.require_manifest(meta, context="resume")


def test_handoff_refuses_a_defaulted_field() -> None:
    meta = {"manifest": _valid()}
    meta["manifest"]["run"]["git_sha"] = "defaulted"
    with pytest.raises(ValueError, match="defaulted"):
        m.require_manifest(meta, context="handoff")


def test_build_meta_and_validate_carry_the_manifest_and_refuse_an_unknown_section() -> None:
    kw = {
        "role": "step", "reason": "periodic", "epoch": 0, "step": 1, "fmt": "pt",
        "topology": {"world_size": 1, "parallel_strategy": "none"},
    }  # fmt: skip
    meta = payload.build_meta(**kw, manifest=_valid())
    assert meta["manifest"] == _valid()
    with pytest.raises(TypeError, match="manifest"):
        payload.build_meta(**kw)
    with pytest.raises(ValueError, match="extras"):
        payload.build_meta(**kw, manifest={**_valid(), "extras": {}})
    state = {"meta": meta, "models": {}}
    assert payload.validate(state, source="x.pt") is state
    state["meta"] = {**meta, "manifest": {**_valid(), "extras": {}}}
    with pytest.raises(ValueError, match="extras"):
        payload.validate(state, source="x.pt")
    state["meta"] = {**meta, "manifest": ["run"]}
    with pytest.raises(ValueError, match="mapping"):
        payload.validate(state, source="x.pt")


def test_split_identity_names_every_guard_source() -> None:
    """The checkpoint stamps the guard's weakest source, so every crate source is legal here."""
    from typing import get_args, get_type_hints

    from spectramr.data.splits.split_guard import SOURCE_RANK

    legal = set(get_args(get_type_hints(m.DataSection)["split_identity"]))
    assert set(SOURCE_RANK) | {"declared-none"} == legal
