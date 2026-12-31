"""The registered training objectives equal the expressions they stand for."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.losses import training_objectives as module
from spectramr.models.losses.registry import LossRegistry, create_loss

PAIRS = {
    "eps_matching": "l2",
    "velocity_matching": "l2",
    "consistency_matching": "l2",
    "embedding_prediction": "smooth_l1",
    "cosine_agreement": "l2",
    "bloch_decoding": "l1",
    "bloch_identity": "l1",
    "bridge_destination": "l2",
    "bridge_residual": "l2",
    "radial_profile_match": "l2",
    "warped_fidelity": "l1",
    "score_matching": "l2",
    "conditional_score_matching": "l2",
}
FUNCTIONAL = {"l1": F.l1_loss, "l2": F.mse_loss, "smooth_l1": F.smooth_l1_loss}


@pytest.fixture
def pair() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return torch.randn(2, 2, 6, 5, generator=gen), torch.randn(2, 2, 6, 5, generator=gen)


@pytest.mark.parametrize("name", PAIRS)
def test_a_pair_objective_applies_its_default_criterion(name, pair) -> None:
    torch.testing.assert_close(create_loss(name)(*pair), FUNCTIONAL[PAIRS[name]](*pair))


@pytest.mark.parametrize("name", PAIRS)
def test_the_criterion_is_settable_and_checked(name, pair) -> None:
    torch.testing.assert_close(create_loss(name, criterion="l1")(*pair), F.l1_loss(*pair))
    with pytest.raises(RuntimeError, match="unknown criterion 'huberr'"):
        create_loss(name, criterion="huberr")


def test_weighted_score_matching(pair) -> None:
    pred, target = pair
    weight = torch.tensor([1.0, 4.0]).view(2, 1, 1, 1)
    l2 = create_loss("score_matching")(pred, target, weight)
    l1 = create_loss("score_matching", criterion="l1")(pred, target, weight)
    torch.testing.assert_close(l2, (weight * (pred - target) ** 2).mean())
    torch.testing.assert_close(l1, (weight * (pred - target).abs()).mean())


def test_measurement_consistency_is_the_mean_squared_modulus(pair) -> None:
    a, b = (torch.complex(x[:, 0], x[:, 1]) for x in pair)
    torch.testing.assert_close(
        create_loss("measurement_consistency")(a, b), (a - b).abs().pow(2).mean()
    )


def test_siren_fidelity_scores_the_sampled_lines(pair) -> None:
    a, b = (torch.complex(x[:, :1], x[:, 1:]) for x in pair)
    mask = torch.zeros(2, 1, 6, 5)
    mask[:, :, ::2] = 1
    loss = create_loss("siren_kspace_fidelity")
    torch.testing.assert_close(loss(a, b, mask), create_loss("masked_kspace_l2")(a, b, mask))
    torch.testing.assert_close(loss(a, b), create_loss("l2")(a, b))


def test_cross_view_infonce_removes_same_subject_columns() -> None:
    gen = torch.Generator().manual_seed(1)
    z1, z2 = torch.randn(3, 8, generator=gen), torch.randn(3, 8, generator=gen)
    logits = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).t() / 0.1
    loss = create_loss("cross_view_infonce")
    torch.testing.assert_close(loss(z1, z2, 0.1), F.cross_entropy(logits, torch.arange(3)))
    same = ~torch.eye(3, dtype=torch.bool)
    assert loss(z1, z2, 0.1, 0, same).item() == pytest.approx(0.0, abs=1e-6)


def test_regularisers_vanish_at_their_reference() -> None:
    assert create_loss("time_warp_identity")(torch.arange(9.0).expand(2, 9)).item() == 0.0
    assert create_loss("velocity_smoothness")(torch.ones(1, 2, 8, 8)).item() == 0.0
    assert create_loss("jacobian_folding")(torch.tensor([1.0, -0.5])).item() == 0.25
    impulse = torch.zeros(3, 1, 5)
    impulse[:, 0, 2] = 1.0
    assert create_loss("girf_ridge")(impulse).item() == 0.0
    assert create_loss("girf_ridge")(2 * impulse).item() == pytest.approx(0.2)


def test_every_objective_is_refused_outside_its_strategy() -> None:
    names = [n for n, c in LossRegistry._custom_losses.items() if c.__module__ == module.__name__]
    assert len(names) >= len(PAIRS)
    assert all(LossRegistry.is_strategy_only(n) for n in names)
