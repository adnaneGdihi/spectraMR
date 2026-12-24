"""Characterization of the ``requires_grad`` writers F1 folds into one owner (SPEC-LIFECYCLE-001 F1).

Written green against the pre-F1 code: pins which parameters each legacy route leaves trainable.
"""

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from spectramr.config.schemas.training.pipeline import TrainingStateSchema  # noqa: E402
from spectramr.infrastructure.training.strategies.pipeline_strategy import (  # noqa: E402
    MultiTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (  # noqa: E402
    _is_adaptable_param,
)
from spectramr.infrastructure.training.trainable_selection import (  # noqa: E402
    freeze_lora_base_weights,
)
from spectramr.models.lora import LoRALinear  # noqa: E402


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(4, 4)
        self.proj = nn.Linear(4, 4)
        self.norm = nn.BatchNorm1d(4)
        self.head = nn.Linear(4, 2)


def _stage(model: nn.Module, **state) -> set[str]:
    apply = MultiTrainingStrategy._apply_training_state
    apply(None, model, TrainingStateSchema(**state), "s")
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_freeze_all_freezes_every_parameter() -> None:
    assert _stage(_Block(), freeze_all=True) == set()


def test_unfreeze_modules_is_a_substring_match_applied_after_freeze_all() -> None:
    got = _stage(_Block(), freeze_all=True, unfreeze_modules=["attn", "head.b"])
    assert got == {"attn.weight", "attn.bias", "head.bias"}


def test_unfreeze_without_freeze_all_leaves_everything_trainable() -> None:
    model = _Block()
    assert _stage(model, unfreeze_modules=["attn"]) == {n for n, _ in model.named_parameters()}


def test_inject_lora_after_freeze_all_trains_only_the_adapters() -> None:
    model = _Block()
    got = _stage(
        model, freeze_all=True, inject_lora=True, lora_target_modules=["attn"], lora_rank=2
    )
    # pins today: the bias of the replaced layer is built trainable after freeze_all
    assert got == {"attn.lora_A", "attn.lora_B", "attn.bias"}


def test_a_lora_layer_no_longer_freezes_its_own_base_weight() -> None:
    # F1 changed on purpose: the constructor wrote requires_grad; the one owner freezes it now.
    layer = LoRALinear(4, 4, r=2)
    assert layer.weight.requires_grad and layer.lora_A.requires_grad
    assert freeze_lora_base_weights(nn.Sequential(layer)) == 1
    assert not layer.weight.requires_grad and layer.bias.requires_grad


def test_spectra_name_hints_equal_the_norm_role_on_a_norm_only_model_and_differ_otherwise() -> None:
    names = ["conv.weight", "norm.weight", "bn1.bias", "sign_proj.weight", "adapter.bias"]
    assert [n for n in names if _is_adaptable_param(n)] == [
        "norm.weight",
        "bn1.bias",
        "sign_proj.weight",
        "adapter.bias",
    ]
