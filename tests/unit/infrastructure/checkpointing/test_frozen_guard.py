"""SPEC-LIFECYCLE-001 X5/X6: frozen-physics and anti-facade guards ."""

import dataclasses
import subprocess
import sys

import pytest
import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing import frozen_guard as fg
from spectramr.infrastructure.checkpointing.frozen_guard import (
    FrozenLayerChangedError,
    NoOpStageError,
    StageView,
    frozen_checksums,
    refuse_noop_stage,
    verify_frozen,
)
from spectramr.infrastructure.checkpointing.manifest import LifecycleSection


def _state(dc: float = 1.0) -> dict[str, dict[str, torch.Tensor]]:
    return {
        "gen": {
            "dc.weight": torch.full((2, 2), dc),
            "dc.mask": torch.ones(2),
            "body.weight": torch.ones(2, 2),
        }
    }


def test_the_error_carries_name_before_and_after() -> None:
    err = FrozenLayerChangedError("gen/dc.weight", "aa", "bb")
    assert (err.name, err.before, err.after) == ("gen/dc.weight", "aa", "bb")
    assert "gen/dc.weight" in str(err)


def test_stage_view_is_frozen() -> None:
    view = StageView(trainable={}, ops=(), sections=frozenset())
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.ops = ("x",)  # type: ignore[misc]


def test_frozen_parameter_names_is_not_declared() -> None:
    """6a.2: the set comes from the marker predicate, never from live ``requires_grad``."""
    assert not hasattr(fg, "frozen_parameter_names")


def test_the_capture_path_imports_the_guard() -> None:
    code = (
        "import sys, spectramr.infrastructure.checkpointing.capture;"
        "print('spectramr.infrastructure.checkpointing.frozen_guard' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_frozen_parameter_stepped_after_an_unfreeze_raises() -> None:
    names = ["gen/dc.weight"]
    inherited = frozen_checksums(_state(1.0), names)
    current = frozen_checksums(_state(1.5), names)
    with pytest.raises(FrozenLayerChangedError):
        verify_frozen(inherited, current, unfreeze=[])


def test_the_same_step_with_an_override_declared_passes() -> None:
    names = ["gen/dc.weight"]
    inherited = frozen_checksums(_state(1.0), names)
    current = frozen_checksums(_state(1.5), names)
    assert verify_frozen(inherited, current, unfreeze=[r"gen/dc\..*"]) is None


def test_the_override_is_stamped_in_the_manifest() -> None:
    assert "unfreeze" in LifecycleSection.__annotations__


def test_a_frozen_key_dropped_by_policy_overlap_raises() -> None:
    inherited = frozen_checksums(_state(), ["gen/dc.weight", "gen/dc.mask"])
    current = frozen_checksums(_state(), ["gen/dc.weight"])
    with pytest.raises(FrozenLayerChangedError):
        verify_frozen(inherited, current, unfreeze=[])


def test_an_override_pattern_that_matches_nothing_raises() -> None:
    inherited = frozen_checksums(_state(), ["gen/dc.weight"])
    with pytest.raises(ConfigurationError):
        verify_frozen(inherited, inherited, unfreeze=[r"nothing\..*"])


def test_an_unfrozen_physics_layer_is_still_in_the_checked_set() -> None:
    from spectramr.models.physics_modules import physics_parameter_names

    class DC(nn.Module):
        IS_PHYSICS_MODULE = True

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(2))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dc = DC()
            self.body = nn.Linear(2, 2)

    net = Net()
    net.dc.w.requires_grad_(True)  # unfrozen on purpose
    assert "dc.w" in physics_parameter_names(net)


def test_a_training_child_with_unchanged_weights_is_a_facade() -> None:
    same = {"gen/body.weight": "c1"}
    parent = StageView(trainable=same, ops=(), sections=frozenset({"run", "data"}))
    child = StageView(trainable=same, ops=(), sections=frozenset({"run", "data"}))
    with pytest.raises(NoOpStageError):
        refuse_noop_stage(parent, child, trains_nothing=False)


def test_an_operation_with_identical_output_and_no_new_record_raises() -> None:
    same = {"gen/body.weight": "c1"}
    parent = StageView(trainable=same, ops=(), sections=frozenset({"run", "data"}))
    child = StageView(trainable=same, ops=(), sections=frozenset({"run", "data"}))
    with pytest.raises(NoOpStageError):
        refuse_noop_stage(parent, child, trains_nothing=True)


def test_an_operation_with_a_new_ops_entry_is_not_a_facade() -> None:
    same = {"gen/body.weight": "c1"}
    parent = StageView(trainable=same, ops=(), sections=frozenset({"run", "data"}))
    child = StageView(trainable=same, ops=("ood_gate",), sections=frozenset({"run", "data"}))
    assert refuse_noop_stage(parent, child, trains_nothing=True) is None


def test_an_override_pattern_must_match_a_whole_name() -> None:
    inherited = frozen_checksums(_state(), ["gen/dc.weight"])
    with pytest.raises(ConfigurationError):
        verify_frozen(inherited, inherited, unfreeze=[r"gen/dc"])


def test_a_bad_regex_raises_configuration_error() -> None:
    inherited = frozen_checksums(_state(), ["gen/dc.weight"])
    with pytest.raises(ConfigurationError):
        verify_frozen(inherited, inherited, unfreeze=["("])


class _DC(nn.Module):
    IS_PHYSICS_MODULE = True

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(2))


class _Gen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dc = _DC()
        self.body = nn.Linear(2, 2)


def _manifest(frozen: dict[str, str] | None) -> dict:
    lifecycle: dict = {"stage": "x", "parents": [], "history": []}
    if frozen is not None:
        lifecycle["frozen"] = frozen
    return {"run": {}, "data": {}, "lifecycle": lifecycle}


def test_stamp_frozen_stamps_a_root_run_and_leaves_the_run_manifest_alone() -> None:
    gen = _Gen()
    run_manifest = _manifest(None)
    stamped = fg.stamp_frozen(run_manifest, {"generator": gen.state_dict()}, {"generator": gen})
    assert list(stamped["lifecycle"]["frozen"]) == ["generator/dc.w"]
    assert "frozen" not in run_manifest["lifecycle"]


def test_stamp_frozen_raises_when_a_child_changed_inherited_physics() -> None:
    gen = _Gen()
    parent = fg.stamp_frozen(_manifest(None), {"generator": gen.state_dict()}, {"generator": gen})
    child_manifest = _manifest(parent["lifecycle"]["frozen"])
    fg.stamp_frozen(child_manifest, {"generator": gen.state_dict()}, {"generator": gen})  # unchanged
    with torch.no_grad():
        gen.dc.w += 1.0
    with pytest.raises(FrozenLayerChangedError):
        fg.stamp_frozen(child_manifest, {"generator": gen.state_dict()}, {"generator": gen})


def _pipeline(gen: nn.Module):
    from types import SimpleNamespace

    opt = torch.optim.SGD([p for p in gen.parameters() if p.requires_grad], lr=0.1)
    return SimpleNamespace(
        generator=gen, discriminator=None, optimizer_g=opt, optimizer_d=None,
        scheduler_g=None, scheduler_d=None, ema=None, scaler=None, device="cpu",
    )  # fmt: skip


def _save(gen: nn.Module, manifest: dict, path) -> None:
    from spectramr.infrastructure.checkpointing import codecs
    from tests.unit.infrastructure.checkpointing.conftest import capture_with

    codecs.write(path, capture_with(_pipeline(gen), manifest=manifest))


def _valid_manifest(frozen: dict[str, str] | None) -> dict:
    base = _manifest(frozen)
    base["run"] = {
        "config_fingerprint": "f", "git_sha": "s", "git_dirty": False, "seed": 0, "run_id": "r",
        "library_versions": {},
    }  # fmt: skip
    base["data"] = {
        "split_hashes": {}, "split_identity": "declared-none", "prior_hash": "declared-none",
        "normalization": {}, "complex_convention": "unannotated",
    }  # fmt: skip
    return base


def test_a_child_that_steps_inherited_physics_cannot_write_a_checkpoint(tmp_path) -> None:
    """Production route: capture -> file -> inherit_frozen -> capture on the child."""
    parent_file = tmp_path / "parent.pt"
    gen = _Gen()
    _save(gen, _valid_manifest(None), parent_file)

    child_manifest = fg.inherit_frozen(_valid_manifest(None), parent_file)
    assert list(child_manifest["lifecycle"]["frozen"]) == ["generator/dc.w"]

    with torch.no_grad():
        gen.body.weight += 1.0  # the trainable body moves: allowed
    _save(gen, child_manifest, tmp_path / "ok.pt")
    with torch.no_grad():
        gen.dc.w += 1.0  # physics moves: refused
    with pytest.raises(FrozenLayerChangedError, match=r"generator/dc\.w"):
        _save(gen, child_manifest, tmp_path / "bad.pt")
    assert not (tmp_path / "bad.pt").exists()


def test_a_parent_without_the_stamp_gives_no_baseline(tmp_path) -> None:
    from spectramr.infrastructure.checkpointing import codecs
    from tests.unit.infrastructure.checkpointing.conftest import capture_with

    state = capture_with(_pipeline(_Gen()))  # no manifest at all: a legacy file
    codecs.write(tmp_path / "legacy.pt", state)
    assert fg.inherited_frozen(tmp_path / "legacy.pt") is None


def test_override_child_trains_inherited_physics_and_stamps_the_names(tmp_path) -> None:
    """Production route: parent file -> inherit_frozen(allow_override) -> capture -> manifest."""
    from spectramr.infrastructure.checkpointing import codecs

    parent_file = tmp_path / "parent.pt"
    gen = _Gen()
    _save(gen, _valid_manifest(None), parent_file)
    child = fg.inherit_frozen(_valid_manifest(None), parent_file, allow_override=True)
    with torch.no_grad():
        gen.dc.w += 1.0
    _save(gen, child, tmp_path / "child.pt")
    stamped = codecs.read(tmp_path / "child.pt")["meta"]["manifest"]["lifecycle"]
    assert stamped["unfreeze"] == ["generator/dc.w"]
    assert "unfreeze" not in fg.inherit_frozen(_valid_manifest(None), tmp_path / "child.pt")["lifecycle"]


def test_the_override_without_a_change_stamps_an_empty_declaration(tmp_path) -> None:
    gen = _Gen()
    _save(gen, _valid_manifest(None), tmp_path / "parent.pt")
    child = fg.inherit_frozen(_valid_manifest(None), tmp_path / "parent.pt", allow_override=True)
    assert fg.stamp_frozen(child, {"generator": gen.state_dict()}, {"generator": gen})["lifecycle"]["unfreeze"] == []


def test_the_override_still_refuses_a_dropped_physics_key() -> None:
    gen = _Gen()
    parent = fg.stamp_frozen(_manifest(None), {"generator": gen.state_dict()}, {"generator": gen})
    child = {**_manifest(parent["lifecycle"]["frozen"])}
    child["lifecycle"]["unfreeze"] = []
    with pytest.raises(FrozenLayerChangedError):
        fg.stamp_frozen(child, {"generator": {}}, {"generator": nn.Linear(2, 2)})


def test_the_model_knob_defaults_off_and_needs_a_parent() -> None:
    from pydantic import ValidationError

    from spectramr.config.schemas.model import ModelConfigSchema

    assert ModelConfigSchema().allow_frozen_physics_override is False
    with pytest.raises(ValidationError, match="checkpoint_path"):
        ModelConfigSchema(allow_frozen_physics_override=True)
