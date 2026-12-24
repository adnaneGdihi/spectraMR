"""``image_stage``: each normalization strategy resolves to one stage, from one table."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.image_stage import IMAGE_STAGES, image_stage_for
from spectramr.data.normalization.image_math import normalize_tensor
from spectramr.data.normalization.strategy import NormalizationStrategy


def _names(**kw) -> list[str]:
    config = TransformChainConfig(patch_size=(8, 8, 1), acceleration=1, dataset_type="nifti", **kw)
    return [
        type(t).__name__ for t in build_transform_chain(config, "val").transforms
    ]


def test_minmax_builds_the_plane_rescale_with_the_declared_range_and_percentiles() -> None:
    config = TransformChainConfig(
        patch_size=(8, 8, 1),
        acceleration=1,
        dataset_type="nifti",
        normalization_type="minmax",
        normalization_kwargs={"out_range": (-1.0, 1.0)},
        rescale_percentiles=(0.5, 99.5),
    )
    chain = build_transform_chain(config, "val")
    (stage,) = [t for t in chain.transforms if type(t).__name__ == "RescaleIntensity"]
    assert (stage.out_min, stage.out_max) == (-1.0, 1.0)
    assert tuple(stage.percentiles) == (0.5, 99.5)
    assert set(stage.include) == {"input", "target", "image", "mri", "gt"}


def test_percentile_picks_the_project_stage() -> None:
    assert "ImageNormalizationTransform" in _names(normalization_type="percentile")
    assert "RescaleIntensity" not in _names(normalization_type="percentile")


def _standard(role: str = "val"):
    config = TransformChainConfig(
        patch_size=(8, 8, 1), acceleration=1, dataset_type="nifti", normalization_type="standard"
    )
    chain = build_transform_chain(config, role)
    names = ("ZNormalization", "ImageNormalizationTransform")
    (stage,) = [t for t in chain.transforms if type(t).__name__ in names]
    return stage, config.normalization.image


@pytest.mark.parametrize("role", ["train", "val"])
def test_standard_builds_the_plane_znormalization_under_the_owners_zero_std_rule(role) -> None:
    stage, spec = _standard(role=role)
    assert type(stage).__name__ == "ZNormalization"
    assert (stage.zero_std, stage.eps) == ("add_eps", spec.config.eps)
    assert set(stage.include) == {"input", "target", "image", "mri", "gt"}


@pytest.mark.parametrize("fill", [None, 0.0, 0.1, 3.0])
def test_standard_is_bitwise_the_owners_z_score_and_zeros_on_a_constant_volume(fill) -> None:
    import spectramr.data.plane as plane

    g = torch.Generator().manual_seed(0)
    data = {k: torch.rand(2, 40, 36, 3, generator=g) * 5 for k in ("input", "target", "kspace")}
    if fill is not None:
        data["input"] = torch.full_like(data["input"], fill)
    stage, spec = _standard()
    out = stage(plane.Subject({k: plane.ScalarImage(tensor=v.clone()) for k, v in data.items()}))
    for key in ("input", "target"):
        assert torch.equal(out[key].data, normalize_tensor(data[key], spec.config))
    assert torch.equal(out["kspace"].data, data["kspace"])
    assert fill is None or not out["input"].data.any()


def test_a_complex_image_under_standard_is_refused_by_name() -> None:
    import spectramr.data.plane as plane

    x = torch.ones(1, 8, 8, 1, dtype=torch.complex64)
    with pytest.raises(TypeError, match=r"real data, got torch\.complex64"):
        _standard()[0](plane.Subject(input=plane.ScalarImage(tensor=x)))


def test_a_standard_kwarg_nothing_reads_raises() -> None:
    with pytest.raises(ValueError, match="read by no 'standard' stage"):
        _names(normalization_type="standard", normalization_kwargs={"clamp": True})


def test_a_minmax_kwarg_nothing_reads_raises() -> None:
    with pytest.raises(ValueError, match="read by no 'minmax' stage"):
        _names(normalization_type="minmax", normalization_kwargs={"percentile": 0.9})


@pytest.mark.parametrize("strategy", ["percentile", "standard"])
def test_rescale_percentiles_on_another_strategy_raises(strategy) -> None:
    with pytest.raises(ValueError, match="only by normalization_type 'minmax'"):
        _names(normalization_type=strategy, rescale_percentiles=(1.0, 99.0))


def test_a_strategy_without_a_row_raises() -> None:
    assert NormalizationStrategy.NONE not in IMAGE_STAGES
    with pytest.raises(ValueError, match="No image-normalization stage"):
        image_stage_for(NormalizationStrategy.NONE)


def test_minmax_without_an_out_range_builds_the_unit_interval() -> None:
    config = TransformChainConfig(
        patch_size=(8, 8, 1), acceleration=1, dataset_type="nifti", normalization_type="minmax"
    )
    chain = build_transform_chain(config, "val")
    (stage,) = [t for t in chain.transforms if type(t).__name__ == "RescaleIntensity"]
    assert (stage.out_min, stage.out_max) == (0.0, 1.0)
