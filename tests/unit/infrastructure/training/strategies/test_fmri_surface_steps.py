"""``fmri_surface_steps`` holds bodies moved out of the strategy class files, which delegate to them."""

import importlib
import inspect

import pytest

P = "spectramr.infrastructure.training.strategies."


@pytest.mark.parametrize(
    ("class_module", "cls", "method", "func"),
    [
        (
            "fmri_surface_strategies",
            "CorticalConformalFMRIReconStrategy",
            "_compute_losses_impl",
            "cortical_losses",
        ),
        (
            "fmri_surface_strategies",
            "RiemannianDFCDiffusionStrategy",
            "_compute_losses_impl",
            "riemannian_losses",
        ),
        (
            "fmri_surface_strategies",
            "HRFManifoldDiffusionStrategy",
            "_compute_losses_impl",
            "hrf_losses",
        ),
    ],
)
def test_method_delegates_to_moved_function(class_module, cls, method, func) -> None:
    owner = getattr(importlib.import_module(P + class_module), cls)
    moved = getattr(importlib.import_module(P + "fmri_surface_steps"), func)
    assert method in vars(owner)
    assert func in inspect.getsource(vars(owner)[method])
    assert callable(moved)


def test_riemannian_losses_refuses_non_spd_batches() -> None:
    from types import SimpleNamespace

    import torch

    from spectramr.infrastructure.training.strategies.fmri_surface_steps import riemannian_losses

    with pytest.raises(ValueError, match="SPD"):
        riemannian_losses(SimpleNamespace(), torch.zeros(3, 3), torch.zeros(3, 3), 0)


def test_the_noise_levels_match_the_host_copied_bounds_bit_for_bit() -> None:
    from types import SimpleNamespace

    import torch

    from spectramr.infrastructure.training.strategies.fmri_surface_steps import _log_uniform_sigma

    lo, hi = torch.tensor(1e-2).log(), torch.tensor(1.7).log()
    torch.manual_seed(3)
    expected = (lo + torch.rand(64) * (hi - lo)).exp()
    torch.manual_seed(3)
    owner = SimpleNamespace(sigma_min=1e-2, sigma_max=1.7)
    assert torch.equal(_log_uniform_sigma(owner, 64, torch.device("cpu")), expected)
