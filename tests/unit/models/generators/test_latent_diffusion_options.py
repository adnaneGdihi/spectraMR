import inspect

import pytest

from spectramr.models.generators.latent_diffusion_multi_axis_cfg import LatentDiffusionMultiAxisCFG
from spectramr.models.generators.latent_diffusion_options import LDG_OPTIONS
from spectramr.models.generators.latent_regression_generator import LatentRegressionGenerator


def test_each_wrapper_names_every_option_the_generator_reads():
    for cls in (LatentRegressionGenerator, LatentDiffusionMultiAxisCFG):
        params = inspect.signature(cls.__init__).parameters
        assert set(LDG_OPTIONS) <= set(params), cls.__name__
        assert not any(p.kind is p.VAR_KEYWORD for p in params.values()), cls.__name__


def _unet_kwargs(monkeypatch, **options):
    """The kwargs the generator hands ``LatentUNet`` (meta device; the U-Net is not built)."""
    import torch

    from spectramr.models.generators import latent_diffusion_generator as mod

    seen = {}

    class _StopError(Exception):
        pass

    def _capture(**kwargs):
        seen.update(kwargs)
        raise _StopError

    monkeypatch.setattr(mod, "Diffusion", lambda *a, **k: object())
    monkeypatch.setattr(mod, "LatentUNet", _capture)
    with torch.device("meta"), pytest.raises(_StopError):
        mod.LatentDiffusionGenerator(base_channels=32, **options)
    return seen


def test_attention_levels_and_num_res_blocks_reach_the_latent_unet(monkeypatch):
    seen = _unet_kwargs(
        monkeypatch,
        channel_multipliers=[1, 2, 4, 4],
        attention_levels=[2, 3],
        num_res_blocks=3,
    )
    assert (seen["attention_levels"], seen["num_res_blocks"]) == ((2, 3), 3)
    default = _unet_kwargs(monkeypatch)
    assert (default["attention_levels"], default["num_res_blocks"]) == ((), 2)


def test_attention_levels_and_num_res_blocks_raise_on_a_bad_value():
    from spectramr.models.generators.latent_diffusion_options import (
        parse_attention_levels,
        parse_num_res_blocks,
    )

    with pytest.raises(ValueError, match="attention_levels"):
        parse_attention_levels([3], 3)
    with pytest.raises(ValueError, match="attention_levels"):
        parse_attention_levels("2", 3)
    with pytest.raises(ValueError, match="num_res_blocks"):
        parse_num_res_blocks(0)
