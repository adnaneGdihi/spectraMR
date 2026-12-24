"""The SSDU objective under K splits: one forward per split, each scored on its own Theta."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of
from spectramr.infrastructure.training.strategies.ssdu_objective import (
    check_loss_pairing,
    split_record,
)
from spectramr.infrastructure.training.strategies.ssdu_strategy import SSDUReconstructionStrategy
from spectramr.models.losses.ssdu_loss import MultiMaskSSDULoss, SSDULoss
from tests.utils.weight_table_stub import weight_table

H, W = 12, 20


def _copy_network_strategy(num_masks: int, loss_name: str, loss: object):
    """The real objective over a network that returns its own input image (no model built)."""
    acquired = torch.zeros(2, 1, H, W)
    acquired[..., ::2] = 1.0
    g = torch.Generator().manual_seed(3)
    y = fft2c(
        torch.complex(torch.randn(2, 1, H, W, generator=g), torch.randn(2, 1, H, W, generator=g))
    )
    y = y * acquired
    st = object.__new__(SSDUReconstructionStrategy)
    st.loop_state = LoopState()
    st.theta_fraction, st.num_masks, st.noisier2noise, st.n_coils = 0.4, num_masks, False, 1
    st._rng = torch.Generator().manual_seed(0)
    st.env = type("Env", (), {"losses": {loss_name: loss}})()
    st._ssdu_weights_cache = {loss_name: 1.0}
    st._loss_weight_table = weight_table({loss_name: 1.0})
    st._prepare_batch_context = lambda *a, **k: {
        "mask": acquired,
        "measured_kspace": as_interleaved(y),
    }
    fed: list[torch.Tensor] = []
    st._network = lambda ctx, kspace, mask, maps, **_: (
        fed.append(mask) or image_of(kspace, maps, mask),
        {},
        ctx,
    )
    st._generate_predictions = lambda lr, fk, bc: (lr, {})
    st._declare_model_input = lambda tensors, **kw: None
    return st, y, fed


def test_k_splits_run_k_forwards_and_score_each_on_a_theta_its_input_never_carried() -> None:
    seen: dict[str, object] = {}
    real = MultiMaskSSDULoss()

    def spy(prediction, target, context=None, **kwargs):
        seen.update(prediction=prediction, context=context)
        return real(prediction, target, context=context)

    st, y, fed = _copy_network_strategy(3, "multi_mask_ssdu", spy)
    y_ilv = as_interleaved(y)
    loss = st._compute_losses_impl(y_ilv, y_ilv, 0)["g_total_loss"]

    thetas = seen["context"]["theta_masks"]
    assert len(fed) == 3 and seen["prediction"].shape == (3, 2, 1, H, W)
    assert "theta_mask" not in seen["context"], "a single-split loss must not find a Theta to read"
    for lam, theta in zip(fed, thetas, strict=True):
        assert float((lam * theta).sum()) == 0.0
    assert not torch.equal(fed[0], fed[1])
    # The copy network is exactly wrong on its own Theta (it predicts zero there), so the
    # honest loss is the mean held-out energy; the deleted single-forward path read ~0.55 of it.
    honest = torch.stack([torch.view_as_real(y * t).pow(2).mean() for t in thetas]).mean()
    torch.testing.assert_close(loss, honest, rtol=1e-5, atol=0.0)
    single_forward = torch.stack(
        [
            SSDULoss()(seen["prediction"][0], None, context={"target_kspace": y, "theta_mask": t})
            for t in thetas
        ]
    ).mean()
    assert float(single_forward) < 0.75 * float(honest), "planted: the leak shape must read low"


def test_one_split_still_hands_the_single_split_loss_its_theta() -> None:
    seen: dict[str, object] = {}

    def spy(prediction, target, context=None, **kwargs):
        seen.update(prediction=prediction, context=context)
        return SSDULoss()(prediction, target, context=context)

    st, y, fed = _copy_network_strategy(1, "ssdu", spy)
    y_ilv = as_interleaved(y)
    st._compute_losses_impl(y_ilv, y_ilv, 0)
    assert len(fed) == 1 and seen["prediction"].shape == (2, 1, H, W)
    assert torch.equal(seen["context"]["theta_mask"], seen["context"]["theta_masks"][0])


def test_a_single_split_loss_under_k_splits_raises_instead_of_scoring_one_theta() -> None:
    st, y, _ = _copy_network_strategy(3, "ssdu", SSDULoss())
    y_ilv = as_interleaved(y)
    with pytest.raises(ValueError, match="theta_mask"):
        st._compute_losses_impl(y_ilv, y_ilv, 0)


@pytest.mark.parametrize(
    ("num_masks", "names", "message"),
    [
        (3, ["ssdu"], "requires the multi_mask_ssdu loss"),
        (3, ["l1"], "requires the multi_mask_ssdu loss"),
        (3, ["multi_mask_ssdu", "ssdu_normalized"], "no other SSDU loss"),
        (1, ["multi_mask_ssdu"], "multi_mask_ssdu needs num_masks > 1"),
    ],
)
def test_the_loss_pairing_refuses_a_split_count_its_loss_cannot_score(
    num_masks, names, message
) -> None:
    with pytest.raises(ValueError, match=message):
        check_loss_pairing(num_masks, names)


def test_the_loss_pairing_accepts_the_two_declared_forms() -> None:
    check_loss_pairing(1, ["ssdu", "ssdu_normalized", "l1"])
    check_loss_pairing(4, ["multi_mask_ssdu", "l1"])


def _multi_mask_arm(tmp_path: Path, **ssdu: object):
    """``ssdu_l2_m4raw_r4`` as written, with the split knobs and the loss set from the YAML."""
    from spectramr.config.settings import TrainingSettings
    from tests.fixtures.self_supervised_batches import COHORT

    raw = yaml.safe_load((COHORT / "ssdu_l2_m4raw_r4.yaml").read_text())
    raw["training"]["ssdu"].update(ssdu)
    if raw["training"]["ssdu"]["num_masks"] > 1:
        raw["losses"]["kspace_losses"] = [
            {"name": "multi_mask_ssdu", "weight": 1.0, "enabled": True}
        ]
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return TrainingSettings.from_yaml(path)


def test_a_yaml_selects_k_splits_and_the_built_strategy_trains_and_validates_on_them(
    tmp_path,
) -> None:
    """Rule 16: the arm's own loader chain, the factory's strategy and a model of its type."""
    from tests.fixtures.self_supervised_batches import build_strategy, real_batches

    config = _multi_mask_arm(
        tmp_path, num_masks=3, split_density="gaussian", split_density_std=0.5, acs_lines=6
    )
    train, val = real_batches(config, coils=4, shape=(32, 48))
    strategy = build_strategy(config)
    assert split_record(strategy) == {
        "theta_fraction": 0.4,
        "num_masks": 3,
        "split_density": "gaussian",
        "split_density_std": 0.5,
        "split_seed": 0,
        "acs_lines": 6,
        "phase_encode_axis": -1,  # the arm's data.acquisition
    }
    assert strategy._snapshot_context()["ssdu_split"] == split_record(strategy)

    scored: list[torch.Tensor] = []
    strategy.env.losses["multi_mask_ssdu"].register_forward_pre_hook(
        lambda _m, _a, kwargs: scored.extend(kwargs["context"]["theta_masks"]), with_kwargs=True
    )
    calls: list[int] = []
    hook = strategy.generator_model.register_forward_hook(lambda *_: calls.append(1))
    losses = strategy._compute_losses_impl(train.input, train.target, 0, batch=train)
    hook.remove()
    losses["g_total_loss"].backward()
    assert len(calls) == 3, "one network forward per split"
    # W = 48 along the phase-encode axis: the six central lines 21..26 are never held out.
    assert len(scored) == 3 and all(float(t[..., 21:27].sum()) == 0.0 for t in scored)
    assert all(float(t.sum()) > 0 for t in scored)
    assert (
        torch.isfinite(losses["g_total_loss"])
        and float(losses["loss_multi_mask_ssdu"].detach()) > 0
    )
    assert any(p.grad is not None for p in strategy.generator_model.parameters())
    with torch.no_grad():
        first = strategy.validation_step(val.input, val.target, batch_data=val)["val_loss"]
        second = strategy.validation_step(val.input, val.target, batch_data=val)["val_loss"]
    assert first == second and first > 0


def test_a_yaml_declaring_k_splits_with_the_single_split_loss_is_refused_at_construction(
    tmp_path,
) -> None:
    from tests.fixtures.self_supervised_batches import build_strategy

    config = _multi_mask_arm(tmp_path, num_masks=1)
    object.__setattr__(config.training.ssdu, "num_masks", 3)  # the arm's ssdu loss stays declared
    with pytest.raises(ValueError, match="requires the multi_mask_ssdu loss"):
        build_strategy(config)


def test_the_default_split_knobs_are_stamped_into_the_snapshot_manifest(monkeypatch) -> None:
    """Non-negotiable 8: what the split applied is in the artifact, not only in the YAML."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )
    from tests.fixtures.self_supervised_batches import load_arm

    config = load_arm("ssdu_m4raw_r4")
    monkeypatch.setattr(
        ReconstructionTrainingStrategy,
        "__init__",
        lambda self, env=None, device=None, **kw: setattr(self, "config", config),
    )
    assert SSDUReconstructionStrategy()._snapshot_context()["ssdu_split"] == {
        "theta_fraction": 0.4,
        "num_masks": 1,
        "split_density": "uniform",
        "split_density_std": None,
        "split_seed": 0,
        "acs_lines": 0,
        "phase_encode_axis": -1,
    }


def test_an_acs_block_without_a_declared_phase_encode_axis_is_refused() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.training.ssdu import SSDUTrainingConfigSchema
    from spectramr.infrastructure.training.strategies.ssdu_objective import split_options

    ssdu = SSDUTrainingConfigSchema(acs_lines=8)
    with pytest.raises(ValueError, match=r"acs_lines=8.*data\.acquisition"):
        split_options(ssdu, SimpleNamespace(data=SimpleNamespace(acquisition=None)))
    declared = SimpleNamespace(
        data=SimpleNamespace(acquisition=SimpleNamespace(phase_encode_axis=-2))
    )
    assert split_options(ssdu, declared)["phase_encode_axis"] == -2


def test_validation_split_of_a_sample_is_the_same_alone_and_inside_a_batch_of_two() -> None:
    from spectramr.core import seeding
    from spectramr.core.seeding import SeedPlan

    seeding._ACTIVE = SeedPlan(master=7, split=42)
    st, y, fed = _copy_network_strategy(2, "multi_mask_ssdu", MultiMaskSSDULoss())
    st._split_seed = 3
    acquired = torch.zeros(2, 1, H, W)
    acquired[..., ::2] = 1.0
    ilv = as_interleaved(y)

    def lams(rows: slice, ids: list[str], slices: list[int]) -> list[torch.Tensor]:
        fed.clear()
        ctx = {"mask": acquired[rows], "measured_kspace": ilv[rows]}
        st._validation_loss(None, ilv[rows], None, ctx, {"file_id": ids, "slice_index": slices})
        return list(fed)

    both = lams(slice(0, 2), ["a", "b"], [4, 9])
    swapped = lams(slice(0, 2), ["b", "a"], [9, 4])
    alone = lams(slice(1, 2), ["b"], [9])
    for k in range(2):
        assert torch.equal(both[k][1], alone[k][0]) and torch.equal(both[k][1], swapped[k][0])
    assert not torch.equal(both[0][0], both[0][1])
    with pytest.raises(ValueError, match="file_id"):
        st._validation_loss(None, ilv, None, {"mask": acquired, "measured_kspace": ilv}, {})
