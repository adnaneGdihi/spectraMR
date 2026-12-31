"""``complex_kspace_diffusion_steps`` holds the step inputs the strategy class delegates to."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [
        (
            "complex_kspace_diffusion_strategy",
            "ComplexKspaceDiffusionStrategy",
            "_step_inputs",
            "complex_kspace_inputs",
        )
    ],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "complex_kspace_diffusion_steps"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)
