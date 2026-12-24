"""BALD: real MC-dropout disagreement over k-space lines, applied to what the backbone sees."""

from __future__ import annotations

import types
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_loss_target
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.bald_acquisition_strategy import (
    BALDAcquisitionStrategy,
    posterior_samples,
    require_image_input,
)
from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

_ARM = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/active_acquisition/exp_bald_8x_brain.yaml"
)


class _Tiny(nn.Module):
    def __init__(self, in_channels: int = 2, out_channels: int = 1) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(in_channels, 8, 3, padding=1), nn.BatchNorm2d(8))
        self.mid = nn.Conv2d(8, 8, 3, padding=1)
        self.head = nn.Conv2d(8, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.mid(torch.relu(self.enc(x)))))


@pytest.fixture
def wrapper(monkeypatch):
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    monkeypatch.setitem(
        MODEL_REGISTRY, "_tiny", {**MODEL_REGISTRY["configurable_unet"], "class": _Tiny}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from spectramr.models.factories.model_factory import ModelFactory

    def build(p: float):
        torch.manual_seed(0)
        return ModelFactory().create_generator(
            model_type="bald_active_recon",
            in_channels=2,
            out_channels=1,
            backbone={"type": "_tiny"},
            mc_dropout_p=p,
            num_posterior_samples=4,
        )

    return build


def _strategy(model, enabled=True, query=2):
    s = object.__new__(BALDAcquisitionStrategy)
    s.device = torch.device("cpu")
    s.env = types.SimpleNamespace(generator=model)
    s._active = types.SimpleNamespace(
        enabled=enabled,
        retrain_every=1,
        target_rate=0.5,
        seed_mask_lf_fraction=0.125,
        query_batch=query,
    )
    s._acquired_mask, s._n_acquired, s._step_count, s._n_samples = None, 0, 0, 4
    return s


def test_dropout_reaches_every_stage_but_the_head_and_only_while_sampling(wrapper) -> None:
    model = wrapper(0.5).eval()
    assert model.mc_dropout_stages == ["enc", "mid"]
    x = torch.randn(1, 2, 8, 16)
    torch.testing.assert_close(model(x), model(x))
    model.mc_active = True
    assert not torch.allclose(model(x), model(x))


def test_scoring_keeps_bn_statistics_and_restores_the_mode(wrapper) -> None:
    model = wrapper(0.5).train()
    before = model.backbone.enc[1].running_mean.clone()
    s = _strategy(model)
    scores = s._bald_score(torch.randn(2, 2, 8, 16))
    assert scores.shape == (16,) and bool((scores > 0).all())
    torch.testing.assert_close(model.backbone.enc[1].running_mean, before)
    assert model.training and not model.mc_active


def test_no_mc_dropout_is_refused(wrapper) -> None:
    s = _strategy(wrapper(0.0))
    with pytest.raises(RuntimeError, match="mc_dropout_p"):
        s._bald_score(torch.randn(1, 2, 8, 16))


class _Recorder(nn.Module):
    """A one-channel network that keeps every input it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.net, self.mc_dropout_p, self.mc_active = nn.Conv2d(8, 1, 1), 0.3, False
        self.seen: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        self.seen.append(x.detach().clone())
        return self.net(x)


def _bald_config(**model):
    from spectramr.config.settings import TrainingSettings

    cfg = TrainingSettings.from_yaml(_ARM)
    return cfg.model_copy(update={"model": cfg.model.model_copy(update=model)})


def _four_coil_kspace(size: int = 64) -> torch.Tensor:
    yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, size)] * 2, indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6) * (1 + 0.5 * (xx > 0.1)) + 0.1 * torch.randn(size, size)
    coils = torch.stack([disc * torch.exp(1j * (c + xx)) * (1 + c * yy / 8) for c in range(4)])
    return fft2c(coils[None].to(torch.complex64))


def test_every_path_feeds_the_network_the_acquired_kspace_lines() -> None:
    """Training, scoring, metrics, val_loss and preview share one undersampled input."""
    from tests.utils.mock_environment import create_mock_training_env

    torch.manual_seed(0)
    cfg, model, kspace = _bald_config(), _Recorder(), _four_coil_kspace()
    env = create_mock_training_env(config=cfg, device="cpu", generator=model)
    s = BALDAcquisitionStrategy(
        env=env,
        logging_service=MagicMock(),
        metrics_service=MagicMock(),
        checkpoint_service=MagicMock(),
    )
    batch = {"input": kspace, "target": kspace, "kspace_normalized": True}

    prepared = s._prepare_model_input(kspace)
    target = apply_pre_loss_target(s.adapter_chains, kspace)
    s._compute_losses_impl(input_batch=prepared, target_batch=target, epoch=0)
    training = model.seen.pop()
    lines = s._acquired_mask.clone()
    assert 0 < int(lines.sum()) < lines.numel()

    # The last step before an acquisition: val_loss must not acquire for itself.
    s._step_count = s._active.retrain_every - 1
    with torch.no_grad():
        s.validation_step(kspace, kspace, batch_data=batch)
        metrics_input, val_loss_input = model.seen[0], model.seen[-1]
        n_forwards = len(model.seen)
        model.seen.clear()
        x, _, context = visual_capture_inputs(s, kspace, kspace, batch)
        s._validation_forward(s.undersampled_input(x, context), context)
    preview = model.seen.pop()
    unchanged = torch.equal(s._acquired_mask, lines)
    s._maybe_acquire_lines(prepared)
    scoring = model.seen.pop()

    expected = ifft2c(kspace * lines)
    for name, seen in {
        "training": training,
        "scoring": scoring,
        "metrics": metrics_input,
        "val_loss": val_loss_input,
        "preview": preview,
    }.items():
        image = torch.complex(seen[:, 0::2], seen[:, 1::2])
        torch.testing.assert_close(image, expected, atol=1e-5, rtol=1e-4, msg=name)
        energy = fft2c(image).abs().amax(dim=(0, 1, 2))
        assert torch.equal(energy > 1e-4, lines), name
    assert unchanged and n_forwards == 2


def test_acquisition_fills_the_budget_with_the_highest_scored_kspace_lines() -> None:
    """A network that answers only on some k-space lines gets those lines acquired."""
    w, wanted = 32, [3, 9, 22, 28]

    class _Lines(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mc_dropout_p, self.mc_active = 0.3, False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Real images have Hermitian spectra, so each column wave marks a line pair.
            col = torch.arange(w) - w // 2
            waves = [torch.cos(2 * torch.pi * (k - w // 2) * col / w) for k in wanted]
            return (torch.randn(1) * sum(waves)).expand(1, 1, 8, w)

    s = _strategy(_Lines(), query=2)
    s._active.target_rate = 0.28125  # 9 of 32: the 5-line seed and two queries of two
    x = torch.randn(1, 2, 8, w)
    for _ in range(5):
        s._maybe_acquire_lines(x)
    chosen = set(s._acquired_mask.nonzero().flatten().tolist())
    seed = set(range(14, 19))
    mirrored = set(wanted) | {(w - k) % w for k in wanted}
    assert s._n_acquired == len(chosen) == int(0.28125 * w)
    assert seed < chosen and chosen - seed <= mirrored
    observed = s._masked(x)
    energy = fft2c(torch.complex(observed[:, :1], observed[:, 1:])).abs().amax(dim=(0, 1, 2))
    assert set((energy > 1e-4).nonzero().flatten().tolist()) == chosen


def test_baseline_and_test_slices_show_the_acquired_lines() -> None:
    s, x = _strategy(None), torch.randn(1, 2, 8, 16)
    torch.testing.assert_close(s.undersampled_input(x, {}), s._masked(x))
    assert not torch.allclose(s.undersampled_input(x, {}), x)


@pytest.mark.parametrize("model", [{"model_domain": "kspace"}, {"input_type": "image"}])
def test_an_input_that_is_not_known_to_be_an_image_is_refused(model) -> None:
    require_image_input(_bald_config())
    with pytest.raises(ValueError, match="BALD"):
        require_image_input(_bald_config(**model))


def test_a_disabled_loop_leaves_the_input_untouched(wrapper) -> None:
    s = _strategy(wrapper(0.5), enabled=False)
    x = torch.ones(1, 2, 8, 16)
    assert s._masked(x) is x


def test_posterior_sample_count_is_read_and_checked() -> None:
    cfg = types.SimpleNamespace(
        model=types.SimpleNamespace(model_kwargs={"num_posterior_samples": 16})
    )
    assert posterior_samples(cfg) == 16
    cfg.model.model_kwargs = {"num_posterior_samples": 1}
    with pytest.raises(ValueError, match="at least 2"):
        posterior_samples(cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync-debug mode needs a GPU")
def test_acquisition_does_not_sync_the_gpu() -> None:
    class _W(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net, self.mc_dropout_p, self.mc_active = nn.Conv2d(2, 1, 1), 0.3, False

        def forward(self, x):
            return nn.functional.dropout(self.net(x), 0.3, self.training or self.mc_active)

    s = _strategy(_W().cuda())
    s.device = torch.device("cuda")
    x = torch.randn(2, 2, 8, 16, device="cuda")
    s._maybe_acquire_lines(x)  # warm-up; seeds the mask
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        s._maybe_acquire_lines(x)
        s._masked(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_acquisition_topk_is_spectramr_io_and_breaks_ties_by_lower_index() -> None:
    from tests.utils.select_spy import observe_select

    s = _strategy(None, query=2)
    s._acquired_mask = torch.zeros(8, dtype=torch.bool)
    s._acquired_mask[0] = True
    s._n_acquired = 1
    scores = torch.tensor([9.0, 1.0, 5.0, 1.0, 5.0, 5.0, 0.0, 2.0])  # 5.0 tied three ways
    s._bald_score = lambda k: scores
    s._masked = lambda k: k
    with observe_select() as calls:
        s._maybe_acquire_lines(torch.zeros(1, 2, 4, 8))
    assert calls == ["select:topk"]
    assert s._acquired_mask.nonzero().flatten().tolist() == [0, 2, 4]
    masked = scores.masked_fill(torch.arange(8) == 0, float("-inf"))
    assert torch.equal(scores[[2, 4]], torch.topk(masked, 2).values)
