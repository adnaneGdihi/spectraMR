"""Image metrics inside the coil-map support, beside those of the whole image."""

import math
import types

import pytest
import torch

from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.evaluation_metrics import compute_ssim_map
from spectramr.core.metrics.evaluation_metrics.ssim_core import gaussian_kernel
from spectramr.core.metrics.sample_scores import KnownSampleMean
from spectramr.core.metrics.types import ValidationMetricsConfig
from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.physics.coil_sensitivity import coil_support
from spectramr.infrastructure.training.strategies.mixins.validation_support import (
    coil_support_scores,
)
from tests.unit.infrastructure.training.strategies.mixins.test_model_validation import (
    ValidationConfigStub,
    _coil_batch,
    _CoilStub,
)

N = 48


def _computer(names=("nmse", "psnr", "ssim"), data_range=1.0):
    config = ValidationMetricsConfig.from_dict({"metrics": list(names)})
    return ValidationMetricsComputer(config, data_range=data_range)


def _case():
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(2, 1, N, N, generator=gen)
    maps = torch.zeros(2, 4, N, N, dtype=torch.complex64)
    maps[0, :, 8:40, 8:40] = 0.5
    maps[1, 2, :, :24] = torch.tensor(1j)  # one coil alone is enough
    support = coil_support(maps)
    target = target * support
    batch = BatchAdapter.from_dict(
        {"input": target, "target": target, "sensitivity_complex": maps[..., None]}
    )
    image = (target + 0.05 * torch.randn(2, 1, N, N, generator=gen)).abs()
    return target, image, support, batch


def _samples(value: float) -> list[float]:
    assert isinstance(value, KnownSampleMean)
    return list(value.samples)


def test_the_support_is_that_of_the_maps_alone():
    _, _, support, _ = _case()
    assert support.flatten(1).sum(1).tolist() == [32 * 32, 48 * 24]


def test_what_a_model_leaves_outside_the_support_changes_no_value():
    target, image, support, batch = _case()
    left = torch.where(support, image, image + 0.3)
    pairs = {"a_": (image, target), "b_": (left, target)}
    scores = coil_support_scores(pairs, batch, _computer())
    assert set(scores) == {f"{p}_{m}" for p in "ab" for m in ("nmse", "psnr", "ssim")}
    for name in ("nmse", "psnr", "ssim"):
        assert scores[f"a_{name}"] == pytest.approx(scores[f"b_{name}"], abs=1e-6)
    whole = [_computer(["ssim"]).compute(x, target)["ssim"] for x in (image, left)]
    assert whole[0] - whole[1] > 0.02


def test_the_values_are_those_of_the_registry_metrics_on_the_support():
    target, image, support, batch = _case()
    scores = coil_support_scores({"": (image, target)}, batch, _computer())
    square = (image - target).square() * support
    nmse = square.flatten(1).sum(1) / (target.square() * support).flatten(1).sum(1)
    assert _samples(scores["nmse"]) == pytest.approx(nmse.tolist(), rel=1e-5)
    grid = compute_ssim_map(image, target, gaussian_kernel(11, 1.5, image.device), 1.0)
    inner = grid[0, 0, 13:35, 13:35].mean()
    assert _samples(scores["ssim"])[0] == pytest.approx(inner.item(), abs=1e-5)


def test_a_slice_without_maps_has_no_value_and_no_weight():
    target, image, _, _ = _case()
    maps = torch.ones(2, 4, N, N, 1, dtype=torch.complex64)
    maps[1] = 0
    batch = BatchAdapter.from_dict({"input": target, "target": target, "sensitivity_complex": maps})
    value = coil_support_scores({"": (image, target)}, batch, _computer())["psnr"]
    first, second = _samples(value)
    assert value == pytest.approx(first) and math.isnan(second)


@pytest.mark.parametrize(
    ("computer", "maps", "message"),
    [
        (_computer(["hfen"]), True, "metrics.compute"),
        (_computer(data_range=None), True, "data_range"),
        (_computer(), False, "no coil maps"),
    ],
)
def test_what_it_cannot_score_is_refused(computer, maps, message):
    target, image, _, batch = _case()
    if not maps:
        batch = BatchAdapter.from_dict({"input": target, "target": target})
    with pytest.raises(ValueError, match=message):
        coil_support_scores({"": (image, target)}, batch, computer)


@pytest.mark.parametrize("on", [False, True])
def test_the_validation_step_adds_the_columns_only_when_declared(on):
    batch, _ = _coil_batch()
    stub = _CoilStub(["psnr"])
    stub.validation_metrics_computer = _computer(["psnr"])
    scoring = {"compute": ["psnr"], "coil_support_metrics": on}
    stub.state.config.validation = ValidationConfigStub(scoring=scoring)
    image = types.MethodType(
        lambda self, p, t, *a, **k: (p.norm(dim=1, keepdim=True), t.norm(dim=1, keepdim=True)),
        stub,
    )
    stub._apply_metric_transforms = image
    from spectramr.infrastructure.training.utils.metric_views import MetricViews

    stub._metric_transform_views = lambda *a, **k: MetricViews(*image(*a, **k))
    found = stub.validation_step(batch.input, batch.target, batch_data=batch)
    names = {"val_support_psnr", "val_zf_support_psnr"}
    assert names <= set(found) if on else not names & set(found)
    if on:  # every pixel has a map here, so the two are one value
        assert found["val_support_psnr"] == pytest.approx(found["val_psnr"], abs=1e-3)
