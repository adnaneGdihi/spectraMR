"""``cortical_conformal_recon_steps`` holds bodies moved out of the strategy class files, which delegate to them."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [
        (
            "beltrami_motion_cortical_strategies",
            "CorticalConformalReconStrategy",
            "_compute_losses_impl",
            "cortical_conformal_losses",
        )
    ],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "cortical_conformal_recon_steps"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)
