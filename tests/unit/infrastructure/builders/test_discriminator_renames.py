"""A renamed discriminator parameter is refused in authored YAML and lifted from a snapshot.

Planted per shape: the old ``spectral_norm`` under ``discriminator_component.kwargs`` (authored
and in a run snapshot) for the PatchGAN critic of a migrated arm.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.discriminator_kwarg_judge import DISC_PREFIX
from spectramr.infrastructure.builders.model_kwarg_relocations import misplaced_model_kwargs
from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    settings_from_resolved_config,
)

_ARM = (
    Path(__file__).resolve().parents[4]
    / "experiments/inprogress/vae_latent/experiment_50_disentangled_anatomy_contrast.yaml"
)


def _old_spelling(data: dict) -> dict:
    kw = data["model"]["discriminator_component"]["kwargs"]
    kw["spectral_norm"] = kw.pop("use_spectral_norm")
    return data


def test_the_migrated_arm_is_not_misplaced() -> None:
    assert misplaced_model_kwargs(TrainingSettings.from_yaml(_ARM)) == {}


def test_the_old_spelling_is_refused_naming_the_new_one() -> None:
    data = _old_spelling(yaml.safe_load(_ARM.read_text()))
    misplaced = misplaced_model_kwargs(TrainingSettings.settings_from_dict(data))
    assert set(misplaced) == {DISC_PREFIX + "spectral_norm"}
    assert "renamed use_spectral_norm" in misplaced[DISC_PREFIX + "spectral_norm"]


def test_a_snapshot_with_the_old_spelling_lifts_to_the_new_one(tmp_path: Path) -> None:
    current = TrainingSettings.from_yaml(_ARM)
    declared = json.loads(json.dumps(current.model_dump(mode="json", exclude_unset=True)))
    _old_spelling(declared)
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    lifted = settings_from_resolved_config(path).model.discriminator_component.kwargs
    assert lifted["use_spectral_norm"] is False and "spectral_norm" not in lifted
