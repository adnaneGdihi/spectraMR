"""The manifest builder: one record per run, and the loader's split stamped into it."""

from __future__ import annotations

from typing import Any

import pytest

from spectramr.infrastructure.checkpointing.manifest import (
    DECLARED_NONE,
    REQUIRED_SECTIONS,
    require_manifest,
)
from spectramr.data.splits.split_provenance import SplitProvenance
from spectramr.infrastructure.checkpointing.manifest_build import build_manifest, stamp_data_split
from tests.fixtures.tiny_cpu_run import tiny_config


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


def test_manifest_stamps_the_installed_plan_master_not_the_config_seed(tmp_path) -> None:
    from spectramr.core import seeding

    seeding.install_plan(seeding.SeedPlan(master=7))
    assert build_manifest(tiny_config(tmp_path, iterations=1, seed=3))["run"]["seed"] == 7


def test_build_manifest_returns_required_sections(tmp_path) -> None:
    out = build_manifest(tiny_config(tmp_path, iterations=1))
    assert set(REQUIRED_SECTIONS) <= set(out)
    assert require_manifest({"manifest": out}, context="resume") == out
    assert out["run"]["seed"] == 42  # the checkpointing conftest installs SeedPlan(master=42)
    assert len(out["run"]["config_fingerprint"]) == 12
    assert out["data"]["prior_hash"] == DECLARED_NONE
    assert out["data"]["complex_convention"] in {
        "unannotated",
        "complex64",
        "real_imag_channels",
        "magnitude",
    }


def test_a_declared_theta_prior_stamps_its_hash_and_none_stays_declared_none(tmp_path) -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig, PhysicsConfigSchema
    from spectramr.config.schemas.theta_prior import theta_prior_sha256

    config = tiny_config(tmp_path, iterations=1)
    prior = {"axes": {"noise": {"family": "uniform", "low": 1.0, "high": 1.5}}}
    twin = DigitalTwinConfig.model_validate({"enabled": True, "theta_prior": prior})
    declared = config.model_copy(update={"physics": PhysicsConfigSchema(digital_twin=twin)})
    stamped = build_manifest(declared)["data"]["prior_hash"]
    assert stamped == theta_prior_sha256(twin) and len(stamped) == 64
    assert require_manifest({"manifest": build_manifest(declared)}, context="resume")
    assert build_manifest(config)["data"]["prior_hash"] == DECLARED_NONE
    unread = DigitalTwinConfig.model_validate(
        {"enabled": True, "theta_prior": {"axes": {"gibbs": prior["axes"]["noise"]}}}
    )
    refused = config.model_copy(update={"physics": PhysicsConfigSchema(digital_twin=unread)})
    with pytest.raises(ValueError, match="does not read gibbs"):
        build_manifest(refused)


def test_the_compiled_cuda_version_is_keyed_cuda_compiled_not_a_backend_name(tmp_path) -> None:
    # A bare "cuda" key trips the vendor-name gate (test_device_backend_ssot); it records a library version.
    libs = build_manifest(tiny_config(tmp_path, iterations=1))["run"]["library_versions"]
    assert "cuda_compiled" in libs and "cuda" not in libs


def test_build_manifest_refuses_a_fail_open_fingerprint() -> None:
    # logging/provenance.py:571-588 returns None when the dump fails.
    with pytest.raises(ValueError, match="config_fingerprint"):
        build_manifest(object())


def test_the_fingerprint_is_the_resolvers_not_a_second_hash(tmp_path) -> None:
    from spectramr.infrastructure.logging.provenance import config_fingerprint

    config = tiny_config(tmp_path, iterations=1)
    assert build_manifest(config)["run"]["config_fingerprint"] == config_fingerprint(config)


def test_the_git_probe_runs_once_per_run_not_per_build(tmp_path, monkeypatch) -> None:
    from spectramr.infrastructure.logging import provenance
    from spectramr.infrastructure.training import snapshot_provenance as snap

    snap.reset_run_identity()
    calls: list[int] = []
    real = provenance.git_provenance
    monkeypatch.setattr(provenance, "git_provenance", lambda *a, **k: calls.append(1) or real())
    config = tiny_config(tmp_path, iterations=1)
    for _ in range(3):
        build_manifest(config)
    snap.reset_run_identity()
    assert len(calls) == 1


def _entry(sha: str, source: str) -> dict[str, Any]:
    return {"records_sha256": sha, "n_records": 2, "n_identities": 2, "identity_source": source}


def test_stamp_data_split_replaces_declared_none_with_the_guard_stamps() -> None:
    base = _valid()
    base["data"]["split_hashes"] = {"*": DECLARED_NONE}
    base["data"]["split_identity"] = DECLARED_NONE
    split = SplitProvenance(
        split_hashes={"train": _entry("a", "subject_field"), "val": _entry("b", "file")}
    )
    out = stamp_data_split(base, split)
    assert out["data"]["split_hashes"] == {"train": "a", "val": "b"}
    assert out["data"]["split_identity"] == "file"  # the weakest source any split used
    assert base["data"]["split_identity"] == DECLARED_NONE


def test_stamp_data_split_keeps_declared_none_without_a_stamp() -> None:
    base = _valid()
    assert stamp_data_split(base, None) is base
    assert stamp_data_split(base, SplitProvenance(groups={})) is base
    stamped = SplitProvenance(split_hashes={"train": _entry("a", "file")})
    assert stamp_data_split(None, stamped) is None
