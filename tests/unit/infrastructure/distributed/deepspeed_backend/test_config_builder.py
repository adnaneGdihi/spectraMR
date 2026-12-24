"""The rendered ds_config keeps DeepSpeed's throughput timer off the device clock."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.base import ParallelismConfigSchema
from spectramr.infrastructure.distributed.deepspeed_backend.config_builder import (
    build_deepspeed_config,
)
from tests.utils.config_block_stub import block_stub
from tests.utils.data_config_stub import DataConfigStub


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        parallel=ParallelismConfigSchema(strategy="deepspeed", deepspeed={"enabled": True}),
        data=DataConfigStub(batch_size=2),
        optimization=block_stub(
            "optimization",
            gradient_accumulation_steps=1,
            gradient_clip_value=1.0,
            enable_gradient_clipping=True,
            use_amp=False,
            amp_dtype=None,
        ),
    )


def test_throughput_timer_does_not_synchronize_the_device() -> None:
    """DeepSpeed's default timer syncs the device twice per step; the CPU clock is kept."""
    pytest.importorskip("deepspeed")
    from deepspeed.utils.config import get_timers_config

    timers = get_timers_config(build_deepspeed_config(_settings()))
    assert timers.enabled
    assert not timers.synchronized
