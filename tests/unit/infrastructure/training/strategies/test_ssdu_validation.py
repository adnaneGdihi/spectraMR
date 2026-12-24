"""``ssdu_validation``: the validation forward owned by ``SSDUReconstructionStrategy``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.strategies.ssdu_validation import (
    ssdu_validation_forward,
    ssdu_validation_loss,
)


def _strategy(maps):
    image = torch.ones(1, 2, 4, 4)
    return SimpleNamespace(
        noisier2noise=False,
        alpha=1.0,
        _measurement=lambda ctx: (torch.zeros(1), torch.ones(1), maps),
        _network=lambda *a, **k: (image, {}, None),
        _apply_input_conditioning=lambda x, bc: x,
        env=SimpleNamespace(generator=lambda x, **k: x),
    )


def test_forward_returns_the_generator_image_without_maps() -> None:
    out = ssdu_validation_forward(_strategy(None), torch.zeros(1), {})
    assert torch.equal(out, torch.ones(1, 2, 4, 4))


_IDS = (["a", "b", "c", "d"], [3, 4, 5, 6])


def _loss_strategy(noisier2noise: bool, seen: dict):
    """A stand-in whose network is the identity, recording each row's input and loss."""

    def network(context, kspace, mask, maps, **_):
        seen["inputs"] = kspace
        return kspace, {}, context

    def loss(prediction, target, context):
        rows = [
            p.abs().pow(2).mul(m).sum()
            for p, m in zip(prediction, context["theta_mask"], strict=True)
        ]
        seen["rows"] = rows
        return torch.stack(rows).sum()

    return SimpleNamespace(
        noisier2noise=noisier2noise,
        alpha=0.75,
        theta_fraction=0.4,
        num_masks=1,
        split_options={},
        score_structural_zeros=False,
        _split_seed=5,
        _coil_factor=None,
        _measurement=lambda ctx: (ctx["measured_kspace"], ctx["mask"], None),
        _network=network,
        _generate_predictions=lambda image, kwargs, bc: (image,),
        _sigma=lambda y, maps, acq: torch.tensor(0.2),
        _ssdu_weights=lambda: {"ssdu": 1.0},
        _live_loss_weight=lambda name: 1.0,
        env=SimpleNamespace(losses={"ssdu": loss}),
    )


def _rows(noisier2noise: bool, order: list[int], y, acq):
    from spectramr.infrastructure.training.strategies.ssdu_objective import ssdu_objective

    seen: dict = {}
    strategy = _loss_strategy(noisier2noise, seen)
    strategy._ssdu_objective = lambda *a, **k: ssdu_objective(strategy, *a, **k)
    batch = {"file_id": [_IDS[0][i] for i in order], "slice_index": [_IDS[1][i] for i in order]}
    context = {"measured_kspace": y[order], "mask": acq[order]}
    ssdu_validation_loss(strategy, torch.zeros(1), context, batch)
    return seen["inputs"], seen["rows"]


@pytest.mark.parametrize("noisier2noise", [False, True], ids=["ssdu", "robust_ssdu"])
def test_a_slices_validation_draws_ignore_batch_size_and_order(monkeypatch, noisier2noise) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=7, split=42))
    y = torch.randn(4, 2, 8, 8, dtype=torch.complex64)
    acq = torch.zeros(4, 1, 8, 8)
    acq[..., ::2] = 1.0
    inputs, rows = _rows(noisier2noise, [0, 1, 2, 3], y, acq)
    swapped_inputs, swapped_rows = _rows(noisier2noise, [3, 1, 2, 0], y, acq)
    for i in range(4):
        alone_inputs, alone_rows = _rows(noisier2noise, [i], y, acq)
        assert torch.equal(inputs[i : i + 1], alone_inputs)
        assert torch.equal(rows[i], alone_rows[0])
    assert torch.equal(swapped_inputs[0], inputs[3]) and torch.equal(swapped_rows[0], rows[3])


def test_a_robust_validation_batch_without_sample_identity_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=7, split=42))
    strategy = _loss_strategy(True, {})
    context = {"measured_kspace": torch.zeros(1, 2, 4, 4), "mask": torch.ones(1, 1, 4, 4)}
    with pytest.raises(ValueError, match=r"file_id|slice_index"):
        ssdu_validation_loss(strategy, torch.zeros(1), context, {"file_id": ["a"]})
