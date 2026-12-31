"""One seeded CPU ``train_step`` of a registered strategy, built from a frozen arm.

The strategy, its losses and the optimizer step are the production ones; the generator and
discriminator are stand-ins, except the real ones in ``stubs.REAL`` and ``stubs.CRITICS``.
"""

from __future__ import annotations

import contextlib
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from spectramr.core import seeding
from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.init_registry import populate_model_registry
from tests.fixtures.golden_io import GOLDEN_ROOT
from tests.utils.arm_stub_run import build_arm_strategy, strategy_services

from . import (  # the group modules register their stand-ins on import
    _recording_stubs_arms,  # noqa: F401
    _recording_stubs_batches,  # noqa: F401
    _recording_stubs_models_a,  # noqa: F401
    _recording_stubs_models_b,  # noqa: F401
    _recording_stubs_world,  # noqa: F401
)
from . import _strategy_recording_stubs as stubs
from ._diffusion_golden import B, GoldenStub, batch_for
from ._strategy_recording_capture import one_thread, owners, preserved_rng, updates

RECORD_DIR = GOLDEN_ROOT / "strategies" / "recordings"
MANIFEST = RECORD_DIR / "manifest.yaml"
#: The harness SGD learning rate.
LR = 0.1
#: Past every warm-up (spatial losses weigh 0.0 below 1000 iterations), and a metrics step.
STEP = 5000
#: Batch profiles: the fields a strategy reads beyond ``input`` and ``target``.
PROFILES: dict[str, tuple[str, ...]] = {
    "plain": (),
    "masked": ("mask", "measured_kspace"),
    "full": ("mask", "measured_kspace", "kspace_scale", "kspace_source"),
    "fields": ("field_strength", "field_strength_target", "contrast_idx", "subject_id"),
    "rich": (
        "mask",
        "measured_kspace",
        "kspace_scale",
        "kspace_source",
        "coil_maps",
        "field_strength",
        "field_strength_target",
        "contrast_idx",
        "subject_id",
        "scanner_id",
        "observed_contrasts",
        "acquisition_params",
        "scout",
        "support_mask",
        "marker",
        "field_coord",
        "field_strength_t",
        "field_strength_source_t",
        "view_a",
        "view_b",
    ),
}
#: Field makers whose batch key differs from their name.
_KEYS = {
    "contrast_params": "acquisition_params",
    "target1": "target",
    "measured_dc": "measured_kspace",
    "volume_input": "input",
    "volume_target": "target",
    "one_scan_subject_id": "subject_id",
    "noise_target": "target",
    "acquisition_params_table": "acquisition_params",
}
_VOLATILE = re.compile(r"(_time\b|_time_|wall|seconds|_ms$|memory|_mem_|throughput|lpips|dists)")


def strategy_classes() -> dict[str, str]:
    """Registered class name to dotted path, one entry per class behind the factory keys."""
    paths = sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values()))
    found = {p.rpartition(".")[2]: p for p in paths}
    assert len(found) == len(paths), "two registered strategies share a class name"
    return found


def load_manifest() -> dict[str, Any]:
    return yaml.safe_load(MANIFEST.read_text())


class _Critic(nn.Module):
    """A one-parameter stand-in discriminator: a weighted channel mean."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        x = x.abs() if x.is_complex() else x
        return (x * self.w + 0.1 * self.w).mean(dim=1, keepdim=True)


@contextlib.contextmanager
def built(
    arm: Path, log_dir: Path, stub: str = "", lr: float = LR
) -> Iterator[tuple[Any, dict[str, nn.Module]]]:
    """The arm's strategy from the production factory, around the stand-in networks."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
        build_process_from_config,
    )

    _seed(0)
    # Model-domain guards read the registry, so fill it here, not by test order.
    populate_model_registry()
    raw = yaml.safe_load(arm.read_text())
    # Clipping leaves a one-scalar stand-in only the gradient's sign, so it is off.
    optimization = raw.setdefault("optimization", {})
    optimization.setdefault("gradient", {})["clip"] = {"enabled": False}
    if lr != LR:
        optimization.setdefault("optimizer", {})["learning_rate"] = lr
    path = log_dir / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = TrainingSettings.from_yaml(str(path))
    # tests/conftest.py::installed_seed_plan restores the plan after the test.
    seeding.install_plan(seeding.SeedPlan.from_settings(config, 0))
    with strategy_services(log_dir) as logging_service:
        if stub in stubs.REAL:
            generator = stubs.REAL[stub](raw["model"])
        else:
            cls = stubs.GENERATORS[stub] if stub else GoldenStub
            generator = cls(build_process_from_config(raw))
            generator.out_channels = config.model.out_channels
        models: dict[str, nn.Module] = {"generator": generator}
        if (raw.get("losses") or {}).get("gan"):
            critic = stubs.CRITICS.get(stub)
            models["discriminator"] = critic(raw["model"]) if critic else _Critic()
        strategy, _ = build_arm_strategy(
            str(path),
            logging_service,
            generator=generator,
            discriminator=models.get("discriminator"),
            lr=lr,
        )
        yield strategy, models


def _extra_fields(extras: tuple[str, ...], config: Any) -> dict[str, Any]:
    """The seeded per-sample fields ``batch_for`` does not make."""
    gen = torch.Generator().manual_seed(3)
    made: dict[str, Any] = {
        "coil_maps": torch.ones(B, 1, stubs.SIZE, stubs.SIZE, dtype=torch.complex64),
        "field_strength": torch.full((B,), 0.3),
        "field_strength_target": torch.full((B,), 3.0),
        "contrast_idx": torch.arange(B),
        "subject_id": [f"s{i}" for i in range(B)],
        "scanner_id": torch.arange(B),
        "observed_contrasts": torch.rand(
            B, config.model.in_channels, stubs.SIZE, stubs.SIZE, generator=gen
        ),
        "acquisition_params": torch.tensor([[2.0, 0.03, 0.9, 1.0, 1.5]]).repeat(B, 1),
        "scout": torch.rand(B, config.model.in_channels, stubs.SIZE, stubs.SIZE, generator=gen),
        "support_mask": torch.ones(B, 1, stubs.SIZE, stubs.SIZE),
        "marker": torch.rand(B, 1, stubs.SIZE, stubs.SIZE, generator=gen),
        "field_coord": torch.rand(B, 1, generator=gen),
        "field_strength_t": torch.full((B,), 3.0),
        "field_strength_source_t": torch.full((B,), 0.3),
        "view_a": torch.rand(B, config.model.in_channels, stubs.SIZE, stubs.SIZE, generator=gen),
        "view_b": torch.rand(B, config.model.in_channels, stubs.SIZE, stubs.SIZE, generator=gen),
    }
    return {k: v for k, v in made.items() if k in extras}


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _scalars(values: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
        for k, v in values.items()
        if not _VOLATILE.search(k) and isinstance(v, (torch.Tensor, int, float, str, bool))
    }


def step_record(
    arm: Path,
    profile: str,
    log_dir: Path,
    *,
    stub: str = "",
    extra: tuple[str, ...] = (),
    lr: float = LR,
) -> dict[str, Any]:
    """Losses, metrics and parameter updates of one training-loop step."""
    with preserved_rng(), one_thread(), built(arm, log_dir, stub, lr) as (strategy, models):
        name = type(strategy).__name__
        if name in stubs.LOADERS:
            strategy.env.data_loaders.update(stubs.LOADERS[name]())
        batch = batch_for(strategy.config, *PROFILES[profile])
        assert batch["input"].shape[0] == B and batch["input"].shape[-1] == stubs.SIZE
        # Inside the [-1, 1] contract: PSNR and SSIM are NaN on a target that honours none.
        batch.update({k: (batch[k] * 0.2).clamp(-1.0, 1.0) for k in ("input", "target")})
        unknown = set(extra) - stubs.FIELDS.keys() - set(PROFILES["rich"])
        assert not unknown, f"no maker for batch fields {sorted(unknown)}"
        shared = PROFILES[profile] + tuple(k for k in extra if k not in stubs.FIELDS)
        batch.update(_extra_fields(shared, strategy.config))
        batch.update(
            {_KEYS.get(k, k): stubs.FIELDS[k](strategy.config) for k in extra if k in stubs.FIELDS}
        )
        batch = BatchAdapter.from_dict(batch)
        _seed(1)
        strategy.loop_state.iteration = STEP
        with updates(lambda: owners(strategy, models)) as record_updates:
            configs = strategy.train_step(batch, 0, iteration=STEP, batch_data=batch, scaler=None)
            result = dict(
                strategy.step_executor.execute_step(
                    configs,
                    0,
                    global_step=STEP,
                    model_type=strategy.config.model.model_type,
                    clip_and_log_fn=getattr(strategy, "_clip_and_log_gradients", None),
                )
            )
            moved = record_updates()
        metrics = strategy.get_last_metrics()
        assert result or metrics or strategy.trains_nothing, "the step reported no loss"
        if not strategy.trains_nothing:
            assert any("update" in m for m in moved.values()), "the step moved no parameter"
        return {
            "losses": _scalars(result),
            "loss_keys": list(result),
            "metrics": _scalars(metrics),
            "updates": moved,
        }
