"""A discriminator's flat ``inner_critic`` / ``critic_kwargs`` are refused and lifted to a node.

Planted per shape: both legacy keys in authored YAML, the same in a snapshot, a node defect in
authored YAML and in a snapshot, a bridge with no generator ``model_kwargs``, another model_type
carrying the same key, and no discriminator at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.discriminator_kwarg_judge import DISC_PREFIX
from spectramr.infrastructure.builders.model_kwarg_relocation_table import relocation_for
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    judge_model_kwargs,
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    settings_from_resolved_config,
)

_ROOT = Path(__file__).resolve().parents[4] / "experiments/inprogress"
_ARMS = (
    "kspace_filling/experiment_11_sense_bridge_critic.yaml",
    "kspace_filling_fastmri_brain/fastmri_brain_experiment_11_sense_bridge_critic.yaml",
    "kspace_filling_fastmri_knee/fastmri_knee_experiment_11_sense_bridge_critic.yaml",
)
_PARAMS = {"ndf": 64, "num_layers": 3}


def _authored(arm: str, **kwargs: object) -> TrainingSettings:
    data = yaml.safe_load((_ROOT / arm).read_text())
    kw = data["model"]["discriminator_component"]["kwargs"]
    del kw["critic"]
    kw.update(kwargs)
    return TrainingSettings.settings_from_dict(data)


def _legacy(arm: str) -> dict:
    declared = TrainingSettings.from_yaml(_ROOT / arm).model_dump(mode="json", exclude_unset=True)
    declared = json.loads(json.dumps(declared))
    kw = declared["model"]["discriminator_component"]["kwargs"]
    del kw["critic"]
    kw.update({"inner_critic": "patch_gan", "critic_kwargs": dict(_PARAMS)})
    return declared


def _snapshot(tmp_path: Path, declared: dict) -> TrainingSettings:
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    return settings_from_resolved_config(path)


@pytest.mark.parametrize("arm", _ARMS)
def test_the_migrated_arm_is_not_misplaced(arm: str) -> None:
    assert misplaced_model_kwargs(TrainingSettings.from_yaml(_ROOT / arm)) == {}


@pytest.mark.parametrize("arm", _ARMS)
def test_the_flat_spelling_is_refused_naming_the_node(arm: str) -> None:
    settings = _authored(arm, inner_critic="patch_gan", critic_kwargs=dict(_PARAMS))
    misplaced = misplaced_model_kwargs(settings)
    assert set(misplaced) == {DISC_PREFIX + "inner_critic", DISC_PREFIX + "critic_kwargs"}
    assert "moved into critic.type" in misplaced[DISC_PREFIX + "inner_critic"]
    assert (
        "model.discriminator_component.kwargs.inner_critic"
        in misplaced[DISC_PREFIX + "inner_critic"]
    )
    with pytest.raises(ValueError, match=r"critic\.params"):
        refuse_misplaced_model_kwargs(settings)


@pytest.mark.parametrize("arm", _ARMS)
def test_the_flat_snapshot_lifts_to_the_node(arm: str, tmp_path: Path) -> None:
    rebuilt = _snapshot(tmp_path, _legacy(arm))
    want = TrainingSettings.from_yaml(_ROOT / arm).model.discriminator_component.kwargs
    assert rebuilt.model.discriminator_component.kwargs == want
    assert misplaced_model_kwargs(rebuilt) == {}


def test_a_bridge_with_no_generator_model_kwargs_is_still_judged() -> None:
    settings = _authored(_ARMS[0], inner_critic="patch_gan")
    settings = settings.model_copy(
        update={"model": settings.model.model_copy(update={"model_kwargs": {}})}
    )
    assert set(judge_model_kwargs(settings)) == {DISC_PREFIX + "inner_critic"}


def test_a_node_defect_is_refused_with_its_own_message() -> None:
    settings = _authored(_ARMS[0], critic={"type": "patch_gan", "params": {"nope": 1}})
    misplaced = misplaced_model_kwargs(settings)
    assert set(misplaced) == {DISC_PREFIX + "critic.params.nope"}
    assert "declares no parameter 'nope'" in misplaced[DISC_PREFIX + "critic.params.nope"]


def test_a_node_defect_in_a_snapshot_raises_with_its_own_message(tmp_path: Path) -> None:
    declared = _legacy(_ARMS[0])
    kw = declared["model"]["discriminator_component"]["kwargs"]
    del kw["inner_critic"], kw["critic_kwargs"]
    kw["critic"] = {"type": "patch_gan", "params": {"nope": 1}}
    with pytest.raises(ValueError, match="declares no parameter 'nope'"):
        _snapshot(tmp_path, declared)


def test_a_flat_key_and_a_node_that_disagree_raise_in_a_snapshot(tmp_path: Path) -> None:
    declared = _legacy(_ARMS[0])
    declared["model"]["discriminator_component"]["kwargs"]["critic"] = {
        "type": "patch_gan",
        "params": {"ndf": 8},
    }
    with pytest.raises(
        ValueError,
        match=r"critic_kwargs\.ndf=64 disagrees with critic\.params\.ndf=8; the snapshot cannot say",
    ):
        _snapshot(tmp_path, declared)


def test_the_keys_bind_only_the_bridge_critics() -> None:
    assert relocation_for("inner_critic", "sense_bridge_patchgan") is not None
    assert relocation_for("critic_kwargs", "sense_bridge_patchgan_conditioned") is not None
    assert relocation_for("inner_critic", "patch_gan") is None


def test_an_arm_without_a_discriminator_has_nothing_to_judge() -> None:
    settings = TrainingSettings.from_yaml(_ROOT / "n2n/n2n_b_rep_pair_m4raw.yaml")
    assert not [k for k in judge_model_kwargs(settings) if k.startswith(DISC_PREFIX)]


def _with_old_spelling(data: dict) -> dict:
    kw = data["model"]["discriminator_component"]["kwargs"]
    kw["time_embed_dim"] = kw.pop("time_embedding_dim")
    return data


@pytest.mark.parametrize("arm", _ARMS)
def test_a_renamed_constructor_parameter_is_refused_and_lifted_from_a_snapshot(
    arm: str, tmp_path: Path
) -> None:
    data = _with_old_spelling(yaml.safe_load((_ROOT / arm).read_text()))
    misplaced = misplaced_model_kwargs(TrainingSettings.settings_from_dict(data))
    assert set(misplaced) == {DISC_PREFIX + "time_embed_dim"}
    assert "renamed time_embedding_dim" in misplaced[DISC_PREFIX + "time_embed_dim"]
    current = TrainingSettings.from_yaml(_ROOT / arm)
    declared = json.loads(json.dumps(current.model_dump(mode="json", exclude_unset=True)))
    _with_old_spelling(declared)
    lifted = _snapshot(tmp_path, declared).model.discriminator_component.kwargs
    assert lifted["time_embedding_dim"] == 64 and "time_embed_dim" not in lifted
