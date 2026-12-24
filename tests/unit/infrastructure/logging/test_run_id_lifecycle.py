"""SPEC-LIFECYCLE-001 X7: where ``run_id`` is minted and stamped, and the manifest that must agree."""

import inspect
from datetime import UTC, datetime
from types import SimpleNamespace

from spectramr.infrastructure.logging.provenance import collect_run_provenance, make_run_id

_T0 = datetime(2026, 11, 28, 12, 30, 5, tzinfo=UTC)


def test_make_run_id_is_a_pure_function_of_name_time_and_git() -> None:
    assert make_run_id("arm a", _T0, "abc1234") == "arm-a-20261128_123005-abc1234"
    assert make_run_id("arm a", _T0, "abc1234") == make_run_id("arm a", _T0, "abc1234")
    assert make_run_id("arm a", _T0, None) == "arm-a-20261128_123005-nogit"


def test_make_run_id_differs_when_any_input_differs() -> None:
    base = make_run_id("a", _T0, "abc")
    later = _T0.replace(second=6)
    assert len({base, make_run_id("b", _T0, "abc"), make_run_id("a", later, "abc")}) == 3
    assert make_run_id("a", _T0, "abd") != base


def test_the_id_has_one_second_resolution_so_same_second_launches_collide() -> None:
    """Characterization: two launches of one arm inside a second mint the same id."""
    assert make_run_id("a", _T0, "abc") == make_run_id("a", _T0.replace(microsecond=9), "abc")


def test_collect_run_provenance_stamps_the_id_it_minted() -> None:
    record = collect_run_provenance(
        SimpleNamespace(), seed=3, device="cpu", run_name="arm a", started_at=_T0
    )
    git_short = record["git"].get("sha_short") if isinstance(record.get("git"), dict) else None
    assert record["run_id"] == make_run_id("arm a", _T0, git_short)


def test_the_run_id_is_stamped_by_bootstrap_and_written_by_outputs() -> None:
    from spectramr.pipelines.training.pipeline import bootstrap_phase, outputs

    assert "collect_run_provenance(" in inspect.getsource(bootstrap_phase)
    out = inspect.getsource(outputs)
    assert 'provenance.get("run_id")' in out and "provenance_run_" in out


def test_the_manifest_run_section_carries_the_run_provenance_id(tmp_path) -> None:
    # X7 satisfied by the additive manifest: build_manifest reads the published run identity.
    from spectramr.infrastructure.checkpointing.manifest_build import build_manifest
    from spectramr.infrastructure.training.snapshot_provenance import (
        reset_run_identity,
        set_run_identity,
    )
    from tests.fixtures.tiny_cpu_run import tiny_config

    record = collect_run_provenance(
        SimpleNamespace(), seed=3, device="cpu", run_name="arm a", started_at=_T0
    )
    set_run_identity(record)
    try:
        manifest = build_manifest(tiny_config(tmp_path, iterations=1))
    finally:
        reset_run_identity()
    assert manifest["run"]["run_id"] == record["run_id"]
