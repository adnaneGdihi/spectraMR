"""PMA-VarNet must not re-resolve the device the environment already resolved.

The constructor used to run ``self.device = device or torch.device("cuda" if
torch.cuda.is_available() else "cpu")``. The factory never passes ``device``
(``strategy_factory.py`` constructs with ``env=`` and ``logging_service=``
only), so the right-hand side ran unconditionally and silently relocated the
run from ``env.device`` -- to ``cuda:0`` on a multi-GPU node, or to CPU on a
GPU-less one, which is the silent fallback non-negotiable 9b forbids.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.infrastructure.training.strategies import pma_varnet_strategy
from spectramr.infrastructure.training.strategies.pma_varnet_strategy import (
    ConcretePMAVarNetStrategy,
)


def _env(device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        device=device, config=MagicMock(), models={}, step=0, optimizers={}
    )


def test_strategy_does_not_overwrite_the_device_the_base_resolved(
    monkeypatch,
) -> None:
    """Isolated to the seam under test.

    The full base constructor builds optimizers and services, so it is stubbed
    down to the one thing that matters here -- it publishes ``env.device`` as
    ``self.device``. Anything the subclass then does to ``self.device`` is the
    behaviour this test exists to pin.
    """
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    def fake_init(self, env, device=None, **kwargs):
        self.device = env.device

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", fake_init)

    env = _env(torch.device("cuda", 1))
    strategy = ConcretePMAVarNetStrategy(env)
    assert strategy.device == torch.device("cuda", 1), (
        "the strategy re-resolved the device and lost the environment's choice"
    )


def test_the_constructor_no_longer_re_resolves_the_device() -> None:
    """Source-level: the removed expression must not come back."""
    src = inspect.getsource(ConcretePMAVarNetStrategy.__init__)
    for node in ast.walk(ast.parse(inspect.cleandoc(src))):
        if isinstance(node, ast.IfExp):
            assert "cuda.is_available" not in ast.unparse(node)


def test_module_has_no_availability_probe_at_all() -> None:
    source = inspect.getsource(pma_varnet_strategy)
    assert "torch.cuda.is_available()" not in source


def test_validation_emits_the_val_psnr_the_pma_arms_select_on() -> None:
    """#1774: the three pma arms set ``best_metric_name: val_psnr`` while
    ``validation_step`` returned only loss keys, so no best checkpoint was ever
    chosen. It now grades the prediction through the registry metrics computer."""
    import contextlib

    st = object.__new__(ConcretePMAVarNetStrategy)
    st.config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(compute=["psnr"], primary="psnr", transform=None)
        ),
        metrics=None,
    )
    st.env = SimpleNamespace(generator=None)
    st.device = torch.device("cpu")
    target = torch.rand(2, 1, 16, 16) + 0.5
    pred = target + 0.01 * torch.randn_like(target)

    def _losses(input_batch, target_batch, epoch, batch):
        assert batch is not None  # the twin reads the acquired extent from it, as in training
        st._last_prediction = pred.to(torch.complex64)
        st._last_target = target.to(torch.complex64)
        return {"g_total_loss": torch.tensor(0.1)}

    st._compute_losses_impl = _losses  # ty: ignore[invalid-assignment]
    st._unpack_batch = lambda b: (b["input"], b["target"])
    st.snapshot_source = lambda phase: contextlib.nullcontext()
    st._capture_model_output = lambda **_: contextlib.nullcontext()

    out = st.validation_step({"input": target, "target": target}, batch_idx=0)
    assert "val_psnr" in out
    assert float(out["val_psnr"]) > 20.0


def test_validation_hands_the_loss_the_chained_target() -> None:
    """The twin's anatomy is the chained target in training, so validation chains it too."""
    import contextlib

    st = object.__new__(ConcretePMAVarNetStrategy)
    st.config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(compute=["psnr"], primary="psnr", transform=None)
        ),
        metrics=None,
    )
    st.env = SimpleNamespace(generator=None)
    st.device = torch.device("cpu")
    st.adapter_chains = {"pre_loss_target": [lambda x: x + 1.0]}
    raw = torch.rand(2, 1, 16, 16)
    seen = []

    def _losses(input_batch, target_batch, epoch, batch):
        assert batch is not None  # the twin reads the acquired extent from it, as in training
        seen.append(target_batch)
        st._last_prediction = target_batch.to(torch.complex64)
        st._last_target = target_batch.to(torch.complex64)
        return {"g_total_loss": torch.tensor(0.1)}

    st._compute_losses_impl = _losses  # ty: ignore[invalid-assignment]
    st._unpack_batch = lambda b: (b["input"], b["target"])
    st.snapshot_source = lambda phase: contextlib.nullcontext()
    st._capture_model_output = lambda **_: contextlib.nullcontext()

    st.validation_step({"input": raw, "target": raw}, batch_idx=0)
    torch.testing.assert_close(seen[0], raw + 1.0)


def test_validation_twin_draws_repeat_across_passes_and_leave_the_training_stream_alone() -> None:
    """The twin's mask/SNR/motion come from the global RNG; validation pins them to the batch index."""
    import contextlib

    st = object.__new__(ConcretePMAVarNetStrategy)
    st.config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(compute=["psnr"], primary="psnr", transform=None)
        ),
        metrics=None,
    )
    st.env = SimpleNamespace(generator=None)
    st.device = torch.device("cpu")
    target = torch.rand(2, 1, 8, 8) + 0.5

    def _losses(input_batch, target_batch, epoch, batch):
        assert batch is not None  # the twin reads the acquired extent from it, as in training
        noisy = (target_batch + torch.randn_like(target_batch)).to(torch.complex64)  # the twin's draw
        st._last_prediction, st._last_target = noisy, target_batch.to(torch.complex64)
        return {"g_total_loss": torch.tensor(0.1)}

    st._compute_losses_impl = _losses  # ty: ignore[invalid-assignment]
    st._unpack_batch = lambda b: (b["input"], b["target"])
    st.snapshot_source = lambda phase: contextlib.nullcontext()
    st._capture_model_output = lambda **_: contextlib.nullcontext()
    batch = {"input": target, "target": target}

    torch.manual_seed(123)
    first = float(st.validation_step(batch, batch_idx=3)["val_psnr"])
    after_first = torch.rand(1)
    torch.manual_seed(999)
    second = float(st.validation_step(batch, batch_idx=3)["val_psnr"])
    assert first == second
    torch.manual_seed(123)
    st.validation_step(batch, batch_idx=3)
    assert torch.equal(torch.rand(1), after_first)  # the caller's stream resumes where it was


@pytest.mark.parametrize("arm", ["00_no_marker", "01_baseline", "02_b0_corruption", "03_full_m4raw"])
def test_the_pma_arms_count_one_network_channel_per_coil_image(arm: str) -> None:
    """The arms declared 8 real channels for 4 coil images, so the step-1 width guard raised."""
    from spectramr.config.settings import TrainingSettings

    root = Path(__file__).resolve().parents[5]
    config = TrainingSettings.from_yaml(str(root / f"experiments/inprogress/pma/experiment_pma_{arm}.yaml"))
    coils = config.data.coils.num_virtual_coils
    assert (config.model.in_channels, config.model.out_channels) == (coils, coils)
    assert ConcretePMAVarNetStrategy.target_width_guard_deferral(config) is not None
