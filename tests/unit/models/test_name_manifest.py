"""The model name manifest is a gate: it must equal the key set of a fully populated registry.

``validate_model_type`` accepts a name on the manifest without importing any model, so a stale
manifest would accept a removed model or reject a new one. The planted tests below feed the
comparison each shape of staleness and watch it turn red.
"""

from __future__ import annotations

import functools
import json

import pytest

from spectramr.models import name_manifest
from spectramr.models.name_manifest import manifest_names, manifest_problems

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", autouse=True)
def _without_plugins():
    """An installed plugin package must not decide whether the in-tree list is checked."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("spectramr.plugins._installed_entry_point_groups", functools.cache(frozenset))
        yield


@pytest.fixture(scope="module")
def live_names() -> list[str]:
    return name_manifest.registered_in_tree_names()


def test_manifest_equals_the_populated_registry(live_names: list[str]) -> None:
    problems = manifest_problems(manifest_names(), live_names)
    assert not problems, "\n".join(problems) + f"\nregenerate: {name_manifest.REGENERATE_COMMAND}"


def test_manifest_holds_aliases_not_only_decorated_names(live_names: list[str]) -> None:
    # standard_unet and latent_diffusion are alias-pass names used by active arms.
    assert {"standard_unet", "latent_diffusion", "pinn", "vision_mamba"} <= manifest_names()


# --- planted violations: each must turn the comparison red -------------------------------


def test_plant_decorated_name_missing_from_manifest(live_names: list[str]) -> None:
    planted = set(live_names) - {"configurable_unet"}
    assert manifest_problems(planted, live_names) == [
        "registered but missing from model_names.json: 'configurable_unet'"
    ]


def test_plant_alias_missing_from_manifest(live_names: list[str]) -> None:
    planted = set(live_names) - {"standard_unet"}
    assert manifest_problems(planted, live_names) == [
        "registered but missing from model_names.json: 'standard_unet'"
    ]


def test_plant_manifest_entry_no_module_registers(live_names: list[str]) -> None:
    planted = set(live_names) | {"retired_model_xyz"}
    assert manifest_problems(planted, live_names) == [
        "listed in model_names.json but not registered by any module: 'retired_model_xyz'"
    ]


def test_plant_renamed_model_reports_both_sides() -> None:
    problems = manifest_problems({"old_name", "kept"}, {"new_name", "kept"})
    assert len(problems) == 2
    assert any("'new_name'" in p and "missing" in p for p in problems)
    assert any("'old_name'" in p and "not registered" in p for p in problems)


def test_plant_check_cli_exits_1_on_a_stale_file(live_names, tmp_path, monkeypatch, caplog) -> None:
    """The real ``--check`` entry point, not only the pure comparison."""
    stale = tmp_path / "model_names.json"
    name_manifest.write_manifest(set(live_names) - {"d2_mamba"}, path=stale)
    monkeypatch.setattr(name_manifest, "MANIFEST_PATH", stale)
    manifest_names.cache_clear()
    try:
        assert name_manifest.main(["--check"]) == 1
    finally:
        manifest_names.cache_clear()
    assert "'d2_mamba'" in caplog.text


def test_check_cli_exits_0_on_the_committed_file(live_names) -> None:
    assert name_manifest.main(["--check"]) == 0


# --- the generator refuses inputs that would make a wrong manifest ------------------------


def test_generation_refuses_with_a_plugin_source(monkeypatch) -> None:
    monkeypatch.setenv("SPECTRAMR_PLUGINS", "some_plugin_module")
    with pytest.raises(RuntimeError, match="plugin source is active"):
        name_manifest.registered_in_tree_names()


def test_generation_refuses_an_incomplete_catalog(live_names, monkeypatch) -> None:
    import spectramr.models.init_registry as init_registry

    monkeypatch.setitem(init_registry._IMPORT_FAILURES, "spectramr.models.x", "ImportError: y")
    with pytest.raises(RuntimeError, match="INCOMPLETE"):
        name_manifest.registered_in_tree_names()


def test_write_manifest_is_sorted_and_deduplicated(tmp_path) -> None:
    path = tmp_path / "m.json"
    name_manifest.write_manifest(["b", "a", "b"], path=path)
    data = json.loads(path.read_text())
    assert data["names"] == ["a", "b"]
    assert data["generated_by"] == name_manifest.REGENERATE_COMMAND
