"""The DeepSpeed adapter keeps its contract in its own module."""

from __future__ import annotations

from spectramr.infrastructure.distributed.checkpoint_adapters import NativeLoadResult
from spectramr.infrastructure.distributed.checkpoint_adapters_deepspeed import (
    DEEPSPEED_TAG_PREFIX,
    DeepSpeedCheckpointAdapter,
)


class _Engine:
    def __init__(self) -> None:
        self.saved: list[tuple[str, str]] = []

    def save_checkpoint(self, root, tag, client_state):
        self.saved.append((root, tag))

    def load_checkpoint(self, root, tag, **_kw):
        return root, {"step": 3}


def test_only_engines_are_native_and_tag_roots_follow_the_prefix(tmp_path):
    adapter = DeepSpeedCheckpointAdapter()
    models = {"generator": _Engine(), "discriminator": object(), "gone": None}
    assert adapter.engine_owned_keys(models) == frozenset({"generator"})
    assert adapter.native_tag_roots(models=models, checkpoint_dir=tmp_path) == (
        tmp_path / DEEPSPEED_TAG_PREFIX / "generator",
    )


def test_save_then_load_round_trips_client_state(tmp_path):
    adapter = DeepSpeedCheckpointAdapter()
    engine = _Engine()
    models = {"generator": engine}
    adapter.save_native(models=models, checkpoint_dir=tmp_path, tag="t", client_state={})
    assert engine.saved == [(str(tmp_path / DEEPSPEED_TAG_PREFIX / "generator"), "t")]
    result = adapter.load_native(models=models, checkpoint_dir=tmp_path, tag="t")
    assert result == NativeLoadResult({"step": 3}, frozenset({"generator"}))
