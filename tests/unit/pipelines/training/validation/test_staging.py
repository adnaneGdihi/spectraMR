"""Which strategies receive the validation batch mapping as ``batch_data``."""

from typing import Any

import pytest

from spectramr.pipelines.training.validation.staging import (
    select_validation_extra_fields,
    validation_step_takes_batch_data,
)


class _Base:
    def validation_step(self, input_batch, target_batch, batch_data=None, **kwargs):
        return batch_data


class _HidesItBehindKwargs(_Base):
    def validation_step(self, input_batch, target_batch, **kwargs):
        return super().validation_step(input_batch, target_batch, **kwargs)


class _ClosesTheSignature(_Base):
    def validation_step(self, input_batch, target_batch):
        return None


class _NoBase:
    def validation_step(self, input_batch, target_batch, **kwargs: Any):
        return None


@pytest.mark.parametrize(
    ("cls", "expected"),
    [(_Base, True), (_HidesItBehindKwargs, True), (_ClosesTheSignature, False), (_NoBase, False)],
)
def test_the_batch_reaches_a_step_that_names_it(cls, expected):
    assert validation_step_takes_batch_data(cls) is expected


def test_a_kwargs_override_gets_the_batch_through_the_extra_fields():
    """The seam forwards ``batch_data`` once the reachable name is in ``vs_params``."""
    batch = {"input": 1, "target": 2}
    assert select_validation_extra_fields(batch, ["input_batch", "target_batch", "batch_data"]) == {
        "batch_data": batch
    }


@pytest.mark.parametrize(
    "path",
    [
        "spectramr.infrastructure.training.strategies.cartoon_texture_safe_strategy."
        "CartoonTextureSafeStrategy",
        "spectramr.infrastructure.training.strategies.recoverability_vib_strategy."
        "RecoverabilityVIBStrategy",
    ],
)
def test_batch_reading_strategies_receive_their_batch(path):
    """Both read a mapping batch in ``_compute_losses_impl``; validation's ``val_loss``
    re-runs it, so without ``batch_data`` every validation batch raised."""
    import importlib

    module, name = path.rsplit(".", 1)
    assert validation_step_takes_batch_data(getattr(importlib.import_module(module), name))


def test_staging_adapts_the_fed_batch_without_copying_it() -> None:
    import torch

    from spectramr.pipelines.training.validation.staging import _stage_validation_batch

    x, y = torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)
    staged = _stage_validation_batch({"input": x, "target": y}, object(), None)
    assert staged.input is x and staged.target is y


@pytest.mark.parametrize("keeps", [True, False])
def test_a_depth_keeping_strategy_is_handed_the_volume_as_loaded(keeps) -> None:
    from types import SimpleNamespace

    import torch

    from spectramr.config.schemas.model import ModelConfigSchema
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    class _Strategy:
        validation_keeps_depth = keeps

    config = SimpleNamespace(model=ModelConfigSchema(spatial_dims=2), data=None)
    volume = torch.zeros(1, 1, 4, 4, 3, dtype=torch.complex64)
    batch = {"input": volume, "target": volume}
    _flatten_validation_fields(batch, config, _Strategy())
    # ComplexGuard applies either way; only the depth step is skipped.
    assert batch["input"].shape == ((1, 2, 4, 4, 3) if keeps else (3, 2, 4, 4))


def test_a_kept_volume_is_padded_in_plane_to_the_training_crop() -> None:
    """Unpadded, a side the network's stride does not divide decodes to another size and raises."""
    from types import SimpleNamespace

    import torch

    from spectramr.pipelines.training.validation.staging import _preprocess_validation_tensor

    config = SimpleNamespace(data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[16, 16, 8])))
    volume = torch.rand(1, 1, 10, 13, 5)
    padded = _preprocess_validation_tensor(volume, config, keep_depth=True)
    assert padded.shape == (1, 1, 16, 16, 5)
    assert torch.equal(padded[:, :, 3:13, 1:14], volume)


@pytest.mark.parametrize("as_mapping", [False, True])
def test_an_input_map_follows_its_slice_and_its_padding(as_mapping: bool) -> None:
    """Each slice of a volume keeps its own B1 values at its own voxels."""
    from types import SimpleNamespace

    import torch

    from spectramr.data.batch_types import TrainingBatch
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    b1 = torch.arange(1.0, 2 * 4 * 6 * 3 + 1).view(2, 1, 4, 6, 3)
    images = torch.cat([b1, 2 * b1], dim=1)
    config = SimpleNamespace(
        model=SimpleNamespace(model_type="classical_recon", spatial_dims=2, model_kwargs={}),
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[8, 8, 1])),
    )
    if as_mapping:
        batch = {"input": images, "target": b1, "input_map_b1": b1}
    else:
        batch = TrainingBatch(input=images, target=b1, metadata={"input_map_b1": b1})
    _flatten_validation_fields(batch, config, None)
    got = batch["input_map_b1"] if as_mapping else batch.metadata["input_map_b1"]
    flat = batch["input"] if as_mapping else batch.input
    assert got.shape == (6, 1, 8, 8) and torch.equal(got[:, 0], flat[:, 0])


def test_an_item_that_names_its_axes_is_left_as_loaded() -> None:
    """A complex 4-D stack would otherwise be interleaved and its slices flattened."""
    from types import SimpleNamespace

    import torch

    from spectramr.data.batch_types import TrainingBatch
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    data = torch.randn(1, 4, 6, 5, dtype=torch.complex64)
    batch = TrainingBatch(input=data, target=data.real, metadata={})
    config = SimpleNamespace(data=SimpleNamespace(dataset_type="solver_items"))
    _flatten_validation_fields(batch, config, None)
    assert batch.input is data and batch.target.shape == (1, 4, 6, 5)  # ty: ignore[missing-union-attribute]
