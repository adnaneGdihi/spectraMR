"""``train_step`` goldens for the two non-diffusion owners, ahead of the 4e split of ``strategies/base.py``.

``_BaseOwned`` runs ``BaseTrainingStrategy.train_step`` with every overridable hook spied;
``GANTrainingStrategy`` owns its own ``train_step`` over two optimizers and still reads
base collaborators. Hosts are ``object.__new__`` stubs, CPU, seeded. Regenerate with
``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.
"""

from __future__ import annotations

import types
from collections import Counter
from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
from tests.fixtures.golden_compare import check_golden, golden_mismatch, tensor_digest

SPIED = ("_compute_losses_impl", "_prepare_model_input", "_handle_anomalies", "_unpack_batch")


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def log_info(self, msg: str, **_: Any) -> None:
        self.lines.append(msg)

    log_warning = log_info


def _spied(cls: type, calls: Counter) -> None:
    for name in SPIED:
        original = getattr(cls, name)

        def make(fn: Any, key: str) -> Any:
            def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
                calls[key] += 1
                return fn(self, *args, **kwargs)

            return counted

        setattr(cls, name, make(original, name))


def _base_owned_record() -> dict[str, Any]:
    calls: Counter = Counter()

    class _BaseOwned(BaseTrainingStrategy):
        prepares_model_input = True

        def _compute_losses_impl(self, input_batch, target_batch, epoch, **kwargs):
            pred = self.generator_model(input_batch)
            l1 = (pred - target_batch).abs().mean()
            return {"g_total_loss": l1 * 2.0, "l1": l1}

        def _prepare_model_input(self, x):
            return x * 2.0

    _spied(_BaseOwned, calls)
    torch.manual_seed(0)
    host = object.__new__(_BaseOwned)
    gen = nn.Conv2d(2, 2, 1)
    host.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_type="unet", in_channels=2, out_channels=2),
        training=types.SimpleNamespace(strategy_class=None),
        losses=None,
    )
    host.adapter_chains = {}
    host.env = types.SimpleNamespace(
        discriminator=None, generator=gen, opt_g=torch.optim.SGD(gen.parameters(), lr=0.1)
    )
    host.device = torch.device("cpu")
    host.loop_state = LoopState()
    host.amp_helper = types.SimpleNamespace(
        get_autocast_context=lambda: torch.autocast("cpu", enabled=False)
    )
    host.logging_service = _Log()
    host._loss_weight_table = None
    host._declared_loss_key_cache = frozenset()
    x, y = torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8)
    (step,) = host.train_step((x, y), epoch=0)
    total = step["closure"]()
    return {
        "step_keys": sorted(step),
        "name": step["name"],
        "total": float(total.detach()),
        "metrics": {k: float(v) for k, v in host.get_last_metrics().items()},
        "calls": dict(calls),
        "grad": tensor_digest(next(gen.parameters()).detach()),
    }


def test_base_owned_train_step_matches_the_golden() -> None:
    record = _base_owned_record()
    assert record["calls"]["_compute_losses_impl"] == 1, "the impl override must fire"
    assert record["calls"]["_prepare_model_input"] == 1, "the input hook must fire"
    check_golden("strategies/base_train_step_base_owned.json", record)


def test_the_base_owned_golden_goes_red_on_a_skipped_hook(monkeypatch) -> None:
    monkeypatch.setattr(BaseTrainingStrategy, "_handle_anomalies", lambda self, a, b, c: {})
    assert golden_mismatch("strategies/base_train_step_base_owned.json", _base_owned_record())


class _FakeLossComputer:
    def compute_generator_loss(self, pred, target, discriminator, epoch=0, iteration=0, **kw):
        from spectramr.models.losses.computers.base import LossOutput

        return LossOutput(
            total=discriminator(pred).mean() + (pred - target).abs().mean(),
            components={},
            metrics={},
        )

    def compute_discriminator_loss(self, real, fake, discriminator, epoch=0, iteration=0, **kw):
        from spectramr.models.losses.computers.base import LossOutput

        return LossOutput(
            total=discriminator(real).mean() - discriminator(fake).mean(), components={}, metrics={}
        )


def _gan_record() -> dict[str, Any]:
    torch.manual_seed(0)
    host = object.__new__(GANTrainingStrategy)
    gen, disc = nn.Conv2d(1, 1, 1), nn.Conv2d(1, 1, 1)
    config = types.SimpleNamespace(
        training=types.SimpleNamespace(enforce_output_range=False),
        model=types.SimpleNamespace(model_type="gan"),
        losses=types.SimpleNamespace(
            gan=types.SimpleNamespace(disc_update_interval=1, disc_updates=1)
        ),
    )
    host.config = config
    host.env = types.SimpleNamespace(
        generator=gen,
        discriminator=disc,
        losses={},
        config=config,
        opt_g=torch.optim.SGD(gen.parameters(), lr=0.1),
        opt_d=torch.optim.SGD(disc.parameters(), lr=0.1),
        step=0,
    )
    host.adapter_chains = {}
    host.device = torch.device("cpu")
    host.loop_state = LoopState()
    host.loss_computer = _FakeLossComputer()
    host._step_counter = 0
    host._last_step_metrics = {}
    host._compute_training_metrics = lambda **k: {}
    x = torch.randn(2, 1, 4, 4)
    steps = host.train_step((x, x), epoch=0, input_batch=x, target_batch=x, iteration=0)
    totals = [float(s["closure"]().detach()) for s in steps]
    return {"names": [s.get("name") for s in steps], "totals": totals, "n": len(steps)}


def test_gan_train_step_matches_the_golden() -> None:
    check_golden("strategies/base_train_step_gan.json", _gan_record())


def test_the_gan_golden_goes_red_on_a_changed_critic_count(monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.gan as gan_module

    monkeypatch.setattr(gan_module, "_resolve_disc_updates", lambda config, *, iteration: 2)
    assert golden_mismatch("strategies/base_train_step_gan.json", _gan_record())
