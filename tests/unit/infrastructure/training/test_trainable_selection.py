"""``apply_trainable_selection`` (SPEC-LIFECYCLE-001 F1, F2): one test per selector shape and rule.

The frozen-physics override stamp stays a strict xfail: it belongs to the X5 knob.
"""

import ast
import pathlib
from typing import ClassVar

import pytest
import torch
from torch import nn

from spectramr.config.schemas.trainable_selection import TrainableSelectionSchema
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.models.param_roles import register_param_role
from spectramr.infrastructure.training.trainable_selection import (
    TrainableReport,
    apply_trainable_selection,
)

_NONE: frozenset[str] = frozenset()


@register_param_role("film")
class _Film(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Linear(2, 4)


class _Dc(nn.Module):
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.norm = nn.BatchNorm1d(4)
        self.film = _Film()
        self.dc = _Dc()


def _spec(**kw) -> TrainableSelectionSchema:
    return TrainableSelectionSchema(mode="select", **kw)


def test_report_shape() -> None:
    r = TrainableReport(trainable=1, total=4, fraction=0.25, frozen_checksum="c", selected=("a",))
    assert (r.trainable, r.total, r.fraction, r.selected) == (1, 4, 0.25, ("a",))


def test_prefix_selector_trains_only_the_subtree() -> None:
    m = _Toy()
    report = apply_trainable_selection(m, _spec(train=[{"prefix": "film"}]), frozen_physics=_NONE)
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {
        "film.gamma.weight",
        "film.gamma.bias",
    }
    assert report.trainable == 12 and report.total == sum(p.numel() for p in m.parameters())


def test_regex_selector_uses_fullmatch() -> None:
    m = _Toy()
    apply_trainable_selection(m, _spec(train=[{"regex": r"backbone\..*"}]), frozen_physics=_NONE)
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {
        "backbone.weight",
        "backbone.bias",
    }
    with pytest.raises(ValueError, match="matches no parameter"):
        apply_trainable_selection(m, _spec(train=[{"regex": "backbone"}]), frozen_physics=_NONE)


def test_role_selector_trains_the_role_modules() -> None:
    m = _Toy()
    apply_trainable_selection(m, _spec(train=[{"role": "film"}]), frozen_physics=_NONE)
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {
        "film.gamma.weight",
        "film.gamma.bias",
    }


def test_a_selector_matching_nothing_raises() -> None:
    with pytest.raises(ValueError, match="matches no parameter"):
        apply_trainable_selection(_Toy(), _spec(train=[{"prefix": "nope"}]), frozen_physics=_NONE)


def test_an_unknown_role_raises_listing_the_registered_ones() -> None:
    with pytest.raises(ValueError, match="registered"):
        apply_trainable_selection(_Toy(), _spec(train=[{"role": "nope"}]), frozen_physics=_NONE)


def test_expected_count_mismatch_raises() -> None:
    spec = _spec(train=[{"prefix": "film"}], expected_count=3)
    with pytest.raises(ValueError, match="expected_count"):
        apply_trainable_selection(_Toy(), spec, frozen_physics=_NONE)


def test_film_share_above_five_percent_raises() -> None:
    spec = _spec(train=[{"prefix": "film"}], max_trainable_fraction=0.05)
    with pytest.raises(ValueError, match="max_trainable_fraction"):
        apply_trainable_selection(_Toy(), spec, frozen_physics=_NONE)


def test_making_a_frozen_physics_parameter_trainable_raises_without_the_override() -> None:
    spec = _spec(train=[{"prefix": "dc"}])
    with pytest.raises(ValueError, match="physics"):
        apply_trainable_selection(_Toy(), spec, frozen_physics=frozenset({"dc.scale"}))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 X5")
def test_the_physics_override_is_stamped_in_the_report() -> None:
    # The override is the model-level knob, passed in; its stamp lands with that knob's PR.
    spec = _spec(train=[{"prefix": "dc"}])
    report = apply_trainable_selection(
        _Toy(), spec, frozen_physics=frozenset({"dc.scale"}), allow_frozen_physics_override=True
    )
    assert "dc.scale" in report.selected and "override" in repr(report).lower()


def test_frozen_running_stat_norms_get_momentum_zero() -> None:
    m = _Toy()
    apply_trainable_selection(m, _spec(train=[{"prefix": "film"}]), frozen_physics=_NONE)
    assert m.norm.momentum == 0.0


def test_unfrozen_norm_statistics_with_the_freeze_off_raises() -> None:
    spec = _spec(train=[{"prefix": "film"}], freeze_norm_statistics=False)
    with pytest.raises(ValueError, match="norm"):
        apply_trainable_selection(_Toy(), spec, frozen_physics=_NONE)


def test_film_only_preset_leaves_every_other_weight_unchanged_after_a_step() -> None:
    m = _Toy()
    spec = _spec(train=[{"role": "film"}])
    report = apply_trainable_selection(m, spec, frozen_physics=_NONE)
    frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
    before = checksum_parameters(m, frozen)
    assert report.frozen_checksum == before
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], weight_decay=0.1)
    m.film.gamma(torch.ones(3, 2)).sum().backward()
    opt.step()
    assert checksum_parameters(m, frozen) == before


def test_weight_decay_does_not_reach_a_frozen_group() -> None:
    m = _Toy()
    apply_trainable_selection(m, _spec(train=[{"prefix": "film"}]), frozen_physics=_NONE)
    frozen_ids = {id(p) for p in m.parameters() if not p.requires_grad}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], weight_decay=0.1)
    assert not frozen_ids & {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(not p.requires_grad for p in m.backbone.parameters())


def test_the_selection_is_reachable_from_the_optimizer_builder_in_a_cold_process() -> None:
    import subprocess
    import sys

    code = (
        "import sys, spectramr.infrastructure.training.builders.optimization_builder;"
        "print('spectramr.infrastructure.training.trainable_selection' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


_ROOT = pathlib.Path(__file__).resolve().parents[4] / "src" / "spectramr"
_ONE_OWNER = (
    "infrastructure/distributed/peft_inject.py",
    "models/lora.py",
    "infrastructure/training/strategies/pipeline_strategy.py",
)


def _is_detached_tensor(node: ast.AST) -> bool:
    """``x.detach().requires_grad_(True)`` re-arms an activation, it does not choose a parameter."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "detach"
    )


def requires_grad_writers(source: str) -> list[int]:
    """Lines that assign ``.requires_grad`` or call ``.requires_grad_(...)`` on a non-tensor-rearm."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            lines += [
                t.lineno
                for t in node.targets
                if isinstance(t, ast.Attribute) and t.attr == "requires_grad"
            ]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "requires_grad_"
            and not _is_detached_tensor(node.func.value)
        ):
            lines.append(node.lineno)
    return sorted(lines)


def test_the_writer_scan_sees_both_write_shapes() -> None:
    assert requires_grad_writers("p.requires_grad = False\nq.requires_grad_(True)\n") == [1, 2]
    assert requires_grad_writers("x = p.requires_grad\n") == []
    assert requires_grad_writers("y = x.detach().requires_grad_(True)\n") == []


@pytest.mark.parametrize("rel", _ONE_OWNER)
def test_inject_peft_lora_and_pipeline_strategy_no_longer_write_requires_grad(rel: str) -> None:
    writers = requires_grad_writers((_ROOT / rel).read_text(encoding="utf-8"))
    assert writers == [], f"{rel} writes requires_grad at lines {writers}"
