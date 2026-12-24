"""PINN term enablement: list entries, flags and list kwargs (paired with ``pinn_terms.py``)."""

from __future__ import annotations

import pytest


@pytest.mark.unit
def test_an_arm_with_no_enabled_term_raises() -> None:
    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.strategies.pinn_terms import require_enabled_term

    with pytest.raises(ValueError, match="no loss term is enabled"):
        require_enabled_term(LossConfigSchema())
    with pytest.raises(ValueError, match="no loss term is enabled"):
        require_enabled_term(
            LossConfigSchema(
                image_losses=[{"name": "magnitude_tv", "weight": 1.0, "enabled": False}],
                policy={"output_domain": "image"},
            )
        )
    require_enabled_term(LossConfigSchema(pinn={"enable_pde": True}))
    require_enabled_term(
        LossConfigSchema(
            image_losses=[{"name": "unit_norm_coil", "weight": 1.0}],
            policy={"output_domain": "image"},
        )
    )


def _losses(*entries: dict) -> object:
    from spectramr.config.schemas.loss import LossConfigSchema

    return LossConfigSchema(image_losses=list(entries), policy={"output_domain": "image"})


@pytest.mark.unit
def test_pde_kwargs_reach_the_loss_and_change_its_value() -> None:
    import torch

    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    field = torch.randn(1, 2, 8, 8, generator=torch.Generator().manual_seed(0))
    default, used0 = build_term_losses(_losses(), "cpu")
    tuned, used1 = build_term_losses(
        _losses({"name": "helmholtz_pde", "kwargs": {"k_sq": 4.0}}), "cpu"
    )
    assert used0["pde"] == {} and used1["pde"] == {"k_sq": 4.0}
    assert tuned["pde"].k_sq == 4.0 and default["pde"].k_sq == 0.0
    assert not torch.allclose(default["pde"](field), tuned["pde"](field))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "kwargs", "match"),
    [
        ("helmholtz_pde", {"bogus": 1}, r"helmholtz_pde.*\['bogus'\].*\['k_sq'\]"),
        ("unit_norm_coil", {"eps": 1.0}, r"unit_norm_coil.*\['eps'\].*\[\]"),
        ("magnitude_tv", {"eps": 1.0}, r"magnitude_tv.*\['eps'\]"),
        ("data_consistency", {"lambda_dc": 2.0}, r"data_consistency.*\['lambda_dc'\].*fixed"),
        ("data_consistency", {"bogus": 2.0}, r"data_consistency.*\['bogus'\].*\['lambda_dc'\]"),
    ],
)
def test_an_unknown_or_strategy_controlled_kwarg_raises(name: str, kwargs: dict, match: str) -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    with pytest.raises(ConfigurationError, match=match):
        build_term_losses(_losses({"name": name, "kwargs": kwargs}), "cpu")


@pytest.mark.unit
def test_the_registered_data_consistency_term_equals_the_inline_masked_mse() -> None:
    import torch

    from spectramr.infrastructure.physics.fft_ops import fft2c
    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    g = torch.Generator().manual_seed(1)
    img = torch.randn(3, 8, 8, dtype=torch.complex64, generator=g)
    mask = (torch.rand(8, 8, generator=g) > 0.5).float()
    y = torch.randn(3, 8, 8, dtype=torch.complex64, generator=g) * mask
    old = torch.mean(torch.view_as_real(fft2c(img) * mask - y) ** 2)
    dc = build_term_losses(_losses(), "cpu")[0]["pinn_dc"]
    assert torch.allclose(dc(img[None], y[None], mask[None, None]), old, rtol=1e-5)


@pytest.mark.unit
def test_k_sq_is_refused_under_a_laplace_declaration() -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.pinn_terms import (
        build_term_losses,
        require_pde_k_sq,
    )

    _, used = build_term_losses(_losses({"name": "helmholtz_pde", "kwargs": {"k_sq": 4.0}}), "cpu")
    with pytest.raises(
        ConfigurationError, match=r"k_sq=4.0.*pde_type='laplace'.*pde_type: helmholtz.*coordinate\^-2"
    ):
        require_pde_k_sq("laplace", used["pde"])
    require_pde_k_sq("laplace", {"k_sq": 0.0})
    require_pde_k_sq("laplace", {})


@pytest.mark.unit
@pytest.mark.parametrize("kwargs", [{}, {"k_sq": 0.0}, {"k_sq": -1.0}, {"k_sq": float("nan")}, {"k_sq": float("inf")}])
def test_helmholtz_without_a_positive_finite_k_sq_raises(kwargs: dict) -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.pinn_terms import require_pde_k_sq

    with pytest.raises(ConfigurationError, match=r"'helmholtz'.*k_sq > 0.*Laplace.*coordinate\^-2"):
        require_pde_k_sq("helmholtz", kwargs)
    require_pde_k_sq("helmholtz", {"k_sq": 4.0})


def _siren_coords(h: int, w: int):
    """The strategy's coordinate grid (``pinn_strategy.py``): ``[x, y]`` rows over ``[-1, 1]^2``."""
    import torch

    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, dtype=torch.float64),
        torch.linspace(-1, 1, w, dtype=torch.float64),
        indexing="ij",
    )
    return torch.stack([x.flatten(), y.flatten()], dim=-1).requires_grad_(True)


@pytest.mark.unit
@pytest.mark.parametrize(("h", "w"), [(8, 8), (256, 128)])
def test_k_sq_is_in_coordinate_units_on_the_autograd_path(h: int, w: int) -> None:
    """``sin(k x)`` has zero Helmholtz residual exactly when ``k_sq = k^2`` in [-1, 1] coordinates."""
    import math

    import torch

    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    k_coord = 3.0
    coords = _siren_coords(h, w)
    s_real = torch.sin(k_coord * coords[:, :1]).expand(-1, 2)
    s_imag = torch.cos(k_coord * coords[:, 1:]).expand(-1, 2)  # cos(k y) solves the same equation

    def residual(k_sq: float) -> float:
        losses = _losses({"name": "helmholtz_pde", "kwargs": {"k_sq": k_sq}})
        pde = build_term_losses(losses, "cpu")[0]["pde"]
        return float(pde(s_real, s_imag, coords).detach())

    assert residual(k_coord**2) < 1e-20
    assert residual(0.0) > 1.0  # Laplace alone does not annihilate it
    # The pixel^-2 value of the same wave is off by ((N - 1) / 2)^2: the residual is far from zero.
    k_pix = k_coord / ((h - 1) / 2)
    assert residual(k_pix**2) > 1.0
    assert math.isclose(k_pix**2 * ((h - 1) / 2) ** 2, k_coord**2)


@pytest.mark.unit
def test_pde_type_is_a_closed_set_at_load() -> None:
    from pydantic import ValidationError

    from spectramr.config.schemas.physics import PINN_PDE_TYPES, PINNConfig

    assert "helmholtz" in PINN_PDE_TYPES and "laplace" in PINN_PDE_TYPES
    assert PINNConfig(pde_type="Helmholtz").pde_type == "Helmholtz"
    with pytest.raises(ValidationError, match="pde_type='helmholz'"):
        PINNConfig(pde_type="helmholz")


@pytest.mark.unit
def test_the_declared_k_sq_is_stamped_and_pde_type_moves_the_config_hash() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.logging.provenance import config_fingerprint
    from spectramr.models.losses.weights import declared_list_kwargs

    losses = _losses({"name": "helmholtz_pde", "kwargs": {"k_sq": 9.0}})
    assert declared_list_kwargs(losses) == {"losses.image_losses[helmholtz_pde]": {"k_sq": 9.0}}
    arm = "experiments/inprogress/physics_driven/experiment_pinn_csm_estimation.yaml"
    base = TrainingSettings.from_yaml(arm)
    pinn = base.physics.pinn.model_copy(update={"pde_type": "helmholtz"})
    swapped = base.model_copy(update={"physics": base.physics.model_copy(update={"pinn": pinn})})
    assert config_fingerprint(base) != config_fingerprint(swapped)


@pytest.mark.unit
def test_kwargs_on_a_composed_component_reach_the_pinn_term() -> None:
    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    cfg = LossConfigSchema(
        composed={"components": [{"name": "helmholtz_pde", "kwargs": {"k_sq": 4.0}}]},
        policy={"output_domain": "image"},
    )
    assert build_term_losses(cfg, "cpu")[1]["pde"] == {"k_sq": 4.0}


@pytest.mark.unit
def test_the_data_consistency_equivalence_holds_only_for_a_binary_mask_with_zero_outside() -> None:
    import torch

    from spectramr.infrastructure.physics.fft_ops import fft2c
    from spectramr.infrastructure.training.strategies.pinn_terms import build_term_losses

    g = torch.Generator().manual_seed(2)
    img = torch.randn(3, 8, 8, dtype=torch.complex64, generator=g)
    y = torch.randn(3, 8, 8, dtype=torch.complex64, generator=g)
    binary = (torch.rand(8, 8, generator=g) > 0.5).float()
    soft = torch.rand(8, 8, generator=g)
    dc = build_term_losses(_losses(), "cpu")[0]["pinn_dc"]

    def old(mask):
        return torch.mean(torch.view_as_real(fft2c(img) * mask - y) ** 2)

    def new(mask):
        return dc(img[None], y[None], mask[None, None])

    # y nonzero outside a binary mask: the registered term is lower by sum_outside|y|^2 / (2N).
    offset = (y.abs() ** 2 * (1 - binary)).sum() / (2 * y.numel())
    assert torch.allclose(old(binary) - new(binary), offset, rtol=1e-4)
    # a soft mask changes the value, not only an offset
    assert not torch.allclose(old(soft), new(soft), rtol=1e-2)
