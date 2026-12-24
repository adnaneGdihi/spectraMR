"""``TorchIOQueueConfig``: its validation, and what ``from_training_config`` reads from ``data``."""

from typing import Any

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.builders.queue_config import TorchIOQueueConfig
from tests.utils.data_config_stub import DataConfigStub

#: The schema owns these defaults; the dataclass makes a caller state them.
_QUEUE_BASE: dict[str, Any] = {
    "queue_length": 256,
    "samples_per_volume": 16,
    "patch_size": (256, 256),
    "batch_size": 8,
    "num_workers": 0,
    "pin_memory": False,
    "persistent_workers": False,
}


def _queue_config(**overrides: Any) -> TorchIOQueueConfig:
    return TorchIOQueueConfig(**{**_QUEUE_BASE, **overrides})


class TestTorchIOQueueConfig:
    """Tests for TorchIOQueueConfig dataclass."""

    def test_schema_owned_knobs_have_no_builder_default(self):
        undeclared: dict[str, Any] = {}
        with pytest.raises(TypeError, match="queue_length"):
            TorchIOQueueConfig(**undeclared)

    def test_custom_values(self):
        """Test with custom values."""
        config = _queue_config(
            queue_length=512,
            samples_per_volume=32,
            patch_size=(512, 512),
            batch_size=16,
            num_workers=4,
        )
        assert config.queue_length == 512
        assert config.samples_per_volume == 32
        assert config.patch_size == (512, 512)
        assert config.batch_size == 16
        assert config.num_workers == 4

    def test_invalid_queue_length(self):
        """Test that invalid queue_length raises error."""
        with pytest.raises(ValueError, match="queue_length"):
            _queue_config(queue_length=0)

        with pytest.raises(ValueError, match="queue_length"):
            _queue_config(queue_length=-1)

    def test_invalid_samples_per_volume(self):
        """Test that invalid samples_per_volume raises error."""
        with pytest.raises(ValueError, match="samples_per_volume"):
            _queue_config(samples_per_volume=0)

    def test_invalid_batch_size(self):
        """Test that invalid batch_size raises error."""
        with pytest.raises(ValueError, match="batch_size"):
            _queue_config(batch_size=0)

    def test_invalid_num_workers(self):
        """Test that invalid num_workers raises error."""
        with pytest.raises(ValueError, match="num_workers"):
            _queue_config(num_workers=-1)

    def test_invalid_patch_size(self):
        """Test that invalid patch_size raises error."""
        with pytest.raises(ValueError, match="patch_size"):
            _queue_config(patch_size=())

        with pytest.raises(ValueError, match="patch_size"):
            _queue_config(patch_size=(0, 256))

    def test_shuffling_options(self):
        """Test shuffling configuration options."""
        config = _queue_config(
            shuffle_subjects_train=False,
            shuffle_patches_train=False,
        )
        assert config.shuffle_subjects_train is False
        assert config.shuffle_patches_train is False

    def test_from_training_config_minimal(self):
        """Test from_training_config with minimal config."""

        def minimal_config():
            return DataConfigStub(
                queue_length=256,
                samples_per_volume=16,
                patch_size=(256, 256),
                batch_size=8,
                num_workers=0,
                pin_memory=False,
                max_prefetch=2,
                persistent_workers=False,
            )

        config = TorchIOQueueConfig.from_training_config(minimal_config())
        assert config.queue_length == 256
        assert config.samples_per_volume == 16

    def test_from_training_config_full(self):
        """Test from_training_config with full config."""

        def full_config():
            return DataConfigStub(
                queue_length=512,
                samples_per_volume=32,
                patch_size=(512, 512),
                batch_size=16,
                num_workers=4,
                pin_memory=False,
                max_prefetch=2,
                persistent_workers=False,
            )

        config = TorchIOQueueConfig.from_training_config(full_config())
        assert config.queue_length == 512
        assert config.samples_per_volume == 32
        assert config.patch_size == (512, 512)
        assert config.batch_size == 16
        assert config.num_workers == 4


class TestFromTrainingConfigQueueLengthRejection:
    """A non-positive ``queue_length`` raises: a rewritten one samples a queue nobody configured."""

    @staticmethod
    def _zero_queue_config():
        # queue_length=0 must reach the builder as an authored value, so it is
        # set on the stub rather than left to the schema default of 200.
        cfg = DataConfigStub(
            samples_per_volume=16,
            patch_size=(32, 32, 32),
            batch_size=8,
            num_workers=0,
            pin_memory=False,
            max_prefetch=2,
            persistent_workers=False,
        )
        cfg.sampling = cfg.sampling.model_copy(update={"queue_length": 0})
        return cfg

    def test_from_training_config_queue_length_zero_raises(self):
        with pytest.raises(ValueError, match="queue_length"):
            TorchIOQueueConfig.from_training_config(self._zero_queue_config())


class TestPrefetchFromConfig:
    """``from_training_config`` must read ``prefetch_factor`` (the authoritative
    knob), and honor a legacy config that only set ``max_prefetch`` (folded into
    ``prefetch_factor`` at schema-load)."""

    def test_reads_prefetch_factor(self):
        qc = TorchIOQueueConfig.from_training_config(
            DataConfigSchema(loader={"prefetch_factor": 7})
        )
        assert qc.prefetch_factor == 7

    def test_legacy_max_prefetch_raises(self):
        from pydantic import ValidationError

        legacy: dict[str, Any] = {"max_prefetch": 5}
        with pytest.raises(ValidationError, match=r"data\.loader\.prefetch_factor"):
            DataConfigSchema(**legacy)

    @pytest.mark.parametrize("bad", ["fast", 0, True])
    def test_config_rejects_unknown_prefetch_factor(self, bad):
        with pytest.raises(ValueError, match="prefetch_factor"):
            _queue_config(prefetch_factor=bad)

    def test_from_training_config_threads_prefetch_factor(self):
        default = TorchIOQueueConfig.from_training_config(DataConfigSchema())
        explicit = TorchIOQueueConfig.from_training_config(
            DataConfigSchema(loader={"prefetch_factor": 6})
        )
        assert default.prefetch_factor == "auto"
        assert explicit.prefetch_factor == 6


def test_train_sampler_shuffle_reaches_both_queue_flags():
    """config/schemas/data/modes.py:48 declares ``shuffle``; the queue must receive it."""
    off = DataConfigSchema(modes={"train": {"sampler": {"type": "uniform", "shuffle": False}}})
    cfg = TorchIOQueueConfig.from_training_config(off)
    assert (cfg.shuffle_subjects_train, cfg.shuffle_patches_train) == (False, False)
    cfg = TorchIOQueueConfig.from_training_config(DataConfigSchema())
    assert (cfg.shuffle_subjects_train, cfg.shuffle_patches_train) == (True, True)


def test_no_validation_queue_field_exists():
    """Validation runs on full volumes; the queue config describes the train queue only."""
    fields = TorchIOQueueConfig.__dataclass_fields__
    for name in ("use_queue_for_validation", "shuffle_subjects_val", "shuffle_patches_val"):
        assert name not in fields
