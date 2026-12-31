"""Tests for the one validation windowing/chunking owner (validation_windowing.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.validation_windowing import (
    generator_validation_forward,
    validation_forward,
    window_3d,
)
from tests.utils.weight_table_stub import weight_table


def _config(patch_size, chunk_size=2, batch_size=1):
    return SimpleNamespace(
        data=SimpleNamespace(
            sampling=SimpleNamespace(patch_size=patch_size),
            loader=SimpleNamespace(batch_size=batch_size),
        ),
        validation=SimpleNamespace(loader=SimpleNamespace(chunk_size=chunk_size)),
    )


def _double(x, **_kwargs):
    return x * 2.0


def test_whole_448_slice_batch_comes_back_at_target_size():
    x = torch.rand(3, 1, 448, 448)
    out = validation_forward(_double, x, _config([64, 64, 1], chunk_size=2))
    assert out.shape == x.shape
    torch.testing.assert_close(out, 2.0 * x, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("chunk", "calls"), [(2, [8, 8]), (9, [16]), (16, [16])])
def test_a_chunk_holds_whole_scans_when_their_images_are_joined(chunk, calls):
    config, seen = _config([64, 64, 1], chunk_size=chunk), []
    config.model = SimpleNamespace(
        model_type="unrolled_reconstruction", model_kwargs={"joint_images": 8}
    )
    validation_forward(lambda x: seen.append(len(x)) or x, torch.rand(16, 2, 8, 8), config)
    assert seen == calls


def test_whole_volume_is_windowed_back_to_its_shape():
    x = torch.rand(1, 1, 6, 20, 20)
    out = validation_forward(_double, x, _config([8, 8, 4]))
    assert out.shape == x.shape


def test_chunked_forward_matches_one_call_on_an_odd_batch():
    x = torch.rand(5, 1, 8, 8)
    out = generator_validation_forward(_double, x, {}, patch_size=None, chunk_size=2)
    torch.testing.assert_close(out, 2.0 * x)


def test_per_sample_kwargs_are_sliced_with_their_chunk():
    x = torch.rand(3, 1, 4, 4)
    field = torch.tensor([1.0, 2.0, 3.0])
    seen = []

    def gen(xc, **kw):
        seen.append(kw["field_strength"].shape[0])
        return xc

    validation_forward(gen, x, _config(None, chunk_size=2), {"field_strength": field})
    assert seen == [2, 1]


def test_volume_side_field_that_cannot_be_windowed_is_refused():
    x = torch.rand(1, 1, 16, 16, 8)
    with pytest.raises(ValueError, match="cannot be windowed"):
        window_3d(x, [8, 8, 4], {"mask": torch.ones_like(x)})


def test_cyclegan_validation_routes_whole_batch_through_the_owner():
    from spectramr.infrastructure.training.strategies.cyclegan_strategy import (
        CycleGANTrainingStrategy,
    )

    strategy = object.__new__(CycleGANTrainingStrategy)
    strategy.gen_ab = torch.nn.Identity()
    strategy.config = _config(None, chunk_size=2)
    x = torch.rand(5, 1, 16, 16)
    out = strategy._validation_forward(x, {})
    torch.testing.assert_close(out, x)


def test_cut_validation_routes_whole_batch_through_the_owner():
    from spectramr.infrastructure.training.strategies.cut_strategy import CUTTrainingStrategy

    strategy = object.__new__(CUTTrainingStrategy)
    strategy.generator = torch.nn.Identity()
    strategy.config = _config(None, chunk_size=2)
    x = torch.rand(5, 1, 16, 16)
    out = strategy._validation_forward(x)
    torch.testing.assert_close(out, x)


def test_tiles_round_trip_to_the_slice_and_follow_the_channel_count():
    from spectramr.infrastructure.training.strategies.validation_windowing import (
        tile_batch,
        tile_grid,
        untile_batch,
    )

    x = torch.rand(2, 3, 448, 448)
    tiled = tile_batch(x, (64, 64))
    assert tiled.shape == (2 * 49, 3, 64, 64)
    assert torch.equal(untile_batch(tiled, 2, (7, 7)), x)
    assert untile_batch(tiled[:, :1], 2, (7, 7)).shape == (2, 1, 448, 448)
    with pytest.raises(ValueError, match="multiple of the tile"):
        tile_grid((448, 450), (64, 64))


def test_multi_acquisition_validation_tiles_the_lr_input_with_the_hr_target():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.multi_acquisition_strategy import (
        ConcreteMultiAcquisitionStrategy,
    )

    strategy = object.__new__(ConcreteMultiAcquisitionStrategy)
    strategy.macq = SimpleNamespace(method="subvoxel_sr", sr_scale=2)
    target = torch.rand(2, 1, 448, 448)
    lr = torch.rand(2, 1, 224, 224)
    tgt, ext, inp, grid = strategy._tile_validation_inputs(target, None, lr, (64, 64))
    assert tgt.shape == (2 * 49, 1, 64, 64)
    assert inp.shape == (2 * 49, 1, 32, 32)
    assert ext is None and grid == (7, 7)
    with pytest.raises(ValueError, match="cannot align"):
        strategy._tile_validation_inputs(target, None, torch.rand(2, 1, 300, 300), (64, 64))


def test_multi_acquisition_pads_a_448_slice_to_192_tiles_at_sr_scale_3_and_crops_it_back():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.multi_acquisition_strategy import (
        ConcreteMultiAcquisitionStrategy,
    )
    from spectramr.infrastructure.training.strategies.validation_windowing import (
        crop_to,
        untile_batch,
    )

    strategy = object.__new__(ConcreteMultiAcquisitionStrategy)
    strategy.macq = SimpleNamespace(method="subvoxel_sr", sr_scale=3)
    target = torch.rand(2, 1, 448, 448)
    tgt, ext, inp, grid = strategy._tile_validation_inputs(target, None, None, (192, 192))
    assert grid == (3, 3)  # 448 is padded to 576
    assert tgt.shape == (2 * 9, 1, 192, 192)
    assert ext is None and inp is None
    # Padding is zeros, and cropping the untiled output restores the slice exactly.
    restored = crop_to(untile_batch(tgt, 2, grid), (448, 448))
    assert restored.shape == (2, 1, 448, 448)
    assert torch.equal(restored, target)
    assert float(untile_batch(tgt, 2, grid)[..., 448:, :].abs().sum()) == 0.0
    with pytest.raises(ValueError, match="multiple of sr_scale"):
        strategy._tile_validation_inputs(target, None, None, (64, 64))


def test_mae_validation_tiles_a_whole_slice_into_the_model_img_size():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.pretraining import (
        MAEPretrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.validation_windowing import untile_batch

    generator = torch.nn.Identity()
    generator.img_size = (64, 64, 1)
    strategy = object.__new__(MAEPretrainingStrategy)
    strategy.loop_state = LoopState()
    strategy._loss_weight_table = weight_table({})
    strategy.env = SimpleNamespace(generator=generator)
    x = torch.rand(2, 1, 448, 448)
    tiled, grid, slice_hw = strategy._tile_validation_input(x)
    assert grid == (7, 7) and slice_hw == (448, 448)
    assert tiled.shape == (2 * 49, 1, 64, 64)
    assert torch.equal(untile_batch(tiled, 2, grid), x)
    whole, no_grid, no_hw = strategy._tile_validation_input(torch.rand(2, 1, 64, 64))
    assert no_grid is None and no_hw is None and whole.shape == (2, 1, 64, 64)


def test_mae_448_slice_at_img_size_256_is_padded_tiled_and_cropped():
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.pretraining import (
        MAEPretrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.validation_windowing import (
        crop_to,
        untile_batch,
    )

    generator = torch.nn.Identity()
    generator.img_size = (256, 256, 1)
    strategy = object.__new__(MAEPretrainingStrategy)
    strategy.loop_state = LoopState()
    strategy._loss_weight_table = weight_table({})
    strategy.env = SimpleNamespace(generator=generator)
    x = torch.rand(2, 1, 448, 448)
    tiled, grid, slice_hw = strategy._tile_validation_input(x)
    assert grid == (2, 2)  # padded to 512
    assert tiled.shape == (2 * 4, 1, 256, 256)
    restored = crop_to(untile_batch(tiled, 2, grid), slice_hw)
    assert torch.equal(restored, x)


def test_metrics_default_validation_forward_chunks_whole_slices_without_windowing():
    """The default route keeps whole slices: only the batch is chunked, never the slice."""
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

    seen = []

    def gen(xc, **_kw):
        seen.append(tuple(xc.shape))
        return xc * 2.0

    strategy = object.__new__(MetricsMixin)
    strategy.env = SimpleNamespace(generator=gen)
    strategy.config = _config([64, 64, 1], chunk_size=2)
    x = torch.rand(3, 1, 448, 448)
    out = strategy._validation_generator_forward(x)
    assert out.shape == x.shape
    assert seen == [(2, 1, 448, 448), (1, 1, 448, 448)]
