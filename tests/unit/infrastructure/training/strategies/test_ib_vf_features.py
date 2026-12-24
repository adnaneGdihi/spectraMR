"""``ib_vf_features`` holds bodies moved out of the strategy class files, which delegate to them."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [("ib_vf_strategy", "IBVFTrainingStrategy", "_ib_features", "ib_features")],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "ib_vf_features"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)
