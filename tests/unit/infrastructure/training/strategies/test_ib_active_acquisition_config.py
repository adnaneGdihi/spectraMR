"""``ib_active_acquisition_config`` holds bodies moved out of the strategy class files, which delegate to them."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [
        (
            "ib_active_acquisition_strategy",
            "IBActiveAcquisitionStrategy",
            "_configure_ib",
            "configure_ib",
        )
    ],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "ib_active_acquisition_config"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)
