"""``adversarial_robustness_steps`` holds bodies moved out of the strategy class files, which delegate to them."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [
        (
            "adversarial_robustness_strategy",
            "AdversarialRobustnessStrategy",
            "_attack_validation_metrics",
            "attack_validation_metrics",
        )
    ],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "adversarial_robustness_steps"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)
