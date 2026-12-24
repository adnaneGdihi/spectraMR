"""The ``model_type`` registry check shared by ``ModelConfigSchema`` and ``TrainingSettings``."""

from __future__ import annotations

import json
import logging
import subprocess
import sys

import pytest
import yaml
from pydantic import ValidationError

import spectramr.config.schemas.model_type_validation as mtv
from spectramr.config.schemas.model import ModelConfigSchema
from spectramr.config.schemas.model_type_validation import validate_model_type


def test_an_unregistered_model_type_raises() -> None:
    with pytest.raises(ValueError, match="not found in MODEL_REGISTRY"):
        validate_model_type("definitely_not_a_model")
    with pytest.raises(ValidationError, match="not found in MODEL_REGISTRY"):
        ModelConfigSchema(model_type="definitely_not_a_model")


def test_the_error_names_the_source_and_lists_the_registered_names() -> None:
    with pytest.raises(ValueError) as exc:
        validate_model_type("definitely_not_a_model", source="arm.yaml")
    msg = str(exc.value)
    assert "Invalid model_type: 'definitely_not_a_model' in arm.yaml" in msg
    assert "'configurable_unet'" in msg and "'standard_unet'" in msg


def test_an_early_plugin_forces_the_full_population(monkeypatch) -> None:
    """A plugin that may import before the walk leaves no fast path."""
    import spectramr.models.init_registry as init_registry

    calls: list[int] = []
    real = init_registry.populate_model_registry
    monkeypatch.setattr("spectramr.plugins.plugins_may_import_before_models", lambda: True)
    monkeypatch.setattr(init_registry, "populate_model_registry", lambda: calls.append(1) or real())
    assert validate_model_type("standard_unet") == "standard_unet"
    assert calls, "a plugin source must route through populate_model_registry"


def test_a_name_missing_from_a_stale_manifest_warns_and_still_resolves(monkeypatch, caplog) -> None:
    # A plugin that may import early would take the plugin branch, which does not warn.
    monkeypatch.setattr("spectramr.plugins.plugins_may_import_before_models", lambda: False)
    monkeypatch.setattr(
        "spectramr.models.name_manifest.manifest_names", lambda: frozenset({"unrelated"})
    )
    with caplog.at_level(logging.WARNING, logger=mtv.__name__):
        assert validate_model_type("configurable_unet") == "configurable_unet"
    assert "missing from the model name manifest" in caplog.text


_PROBE = """
import json, sys, warnings
warnings.simplefilter("ignore")
import spectramr.plugins as plugins
# What an installed ``spectramr_baselines`` looks like.
plugins._installed_entry_point_groups = lambda: frozenset(
    {"spectramr.models", "spectramr.strategies"})
from spectramr.config.settings import TrainingSettings
import spectramr.models.init_registry as init_registry
from spectramr.models.registry import MODEL_REGISTRY
types = [TrainingSettings.from_yaml(p).model.model_type for p in sys.argv[1:]]
light = {"spectramr.models.capabilities", "spectramr.models.init_registry",
         "spectramr.models.name_manifest", "spectramr.models.registry"}
heavy = sorted(m for m in sys.modules if m.startswith("spectramr.models.")
               and m not in light and not m.startswith("spectramr.models.initialization"))
print(json.dumps({"types": types, "populated": init_registry._REGISTRY_POPULATED,
                  "registry": len(MODEL_REGISTRY), "model_modules": heavy}))
"""


def test_loading_a_config_imports_no_model_module(tmp_path, monkeypatch) -> None:
    """One alias name and one decorated name, loaded in a fresh interpreter."""
    from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
    from tests.unit.config.test_settings import _base_sections

    paths = []
    for model_type in ("standard_unet", "d2_mamba"):
        cfg = _base_sections()
        cfg["config_version"] = CANONICAL_CONFIG_VERSION
        cfg["model"] = {"model_type": model_type}
        path = tmp_path / f"{model_type}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        paths.append(str(path))
    monkeypatch.delenv("SPECTRAMR_PLUGINS", raising=False)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, *paths],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    assert probe["types"] == ["standard_unet", "d2_mamba"]
    assert probe["model_modules"] == [], "config loading imported model modules"
    assert probe["populated"] is False and probe["registry"] == 0
