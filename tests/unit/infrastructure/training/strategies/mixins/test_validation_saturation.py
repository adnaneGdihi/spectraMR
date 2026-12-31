"""The truth of a saturation series on its way from the validation batch to its metrics."""

import types

import pytest
import torch

from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.sample_scores import PER_SAMPLE_CONTEXT_FIELDS
from spectramr.core.metrics.saturation_regions import SERIES_FIELDS
from spectramr.core.metrics.types import ValidationMetricsConfig
from spectramr.data.volume_types import complex_to_channel_stacked
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.mixins.validation_context import SUPPLIED_FIELDS
from spectramr.infrastructure.training.strategies.mixins.validation_context_metrics import (
    compute_context_metrics,
)
from spectramr.infrastructure.training.strategies.mixins.validation_saturation import (
    saturation_fields,
)
from spectramr.infrastructure.training.whole_items import images_as_rows

NAMES = ("saturation_asymmetry_error", "saturation_mt_ratio_error")
B, N, C = 2, 8, 2
OFFSETS = torch.tensor([[300.0, -3.5, 3.5]]).expand(B, -1)


def _batch(kspace: bool):
    """Two items with a different effect: a wrong pairing of images and truth shows."""
    images = torch.ones(B, 3, N, N)
    images[0, 1:] = torch.tensor([0.9, 0.8])[:, None, None]
    images[1, 1:] = torch.tensor([0.7, 0.4])[:, None, None]
    lesion = torch.zeros(B, 1, N, N)
    lesion[:, :, :2] = 1
    batch = {
        "offsets_ppm": OFFSETS, "saturation_b1_ut": torch.ones(B, 3),
        "bound_fraction": torch.full((B, 1, N, N), 0.1),
        "lesion_mask": lesion[..., None].expand(-1, -1, -1, -1, 3) if kspace else lesion,
    }  # fmt: skip
    if not kspace:
        return images, batch
    maps = torch.full((B, C, N, N), C**-0.5, dtype=torch.complex64)
    coils = complex_to_channel_stacked(fft2c(images[:, :, None] * maps[:, None]).flatten(0, 1))
    stacked = coils.unflatten(0, (B, 3)).permute(0, 2, 3, 4, 1)
    batch["sensitivity_maps"] = maps[..., None].expand(-1, -1, -1, -1, 3)
    return stacked, batch


def _scores(prediction, target, batch, kind):
    computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": list(NAMES)})
    )
    model = types.SimpleNamespace(input_type=kind, output_type="image")
    out = compute_context_metrics(
        computer,
        NAMES,
        prediction,
        target,
        target,
        batch,
        model,
        lambda x: x,
        signal_domain="image",
    )
    return [float(out[f"val_{n}"]) for n in NAMES]


def test_an_item_of_magnitudes_and_one_of_coil_kspace_score_alike():
    assert set(SERIES_FIELDS) <= SUPPLIED_FIELDS & PER_SAMPLE_CONTEXT_FIELDS
    images, batch = _batch(False)
    kspace, folded = _batch(True)
    folded = next(images_as_rows([{"input": kspace, **folded}]))
    target = folded["input"]
    flat = images.clone()
    flat[1, 1:] = 0.55  # the second item's asymmetry of 30 is gone, its mean ratio of 45 is kept
    assert _scores(images, images, batch, "image") == pytest.approx([0, 0], abs=1e-4)
    assert _scores(flat, images, batch, "image") == pytest.approx([15, 0], abs=1e-4)
    rows = torch.stack([flat, torch.zeros_like(flat)], 2).flatten(0, 1)
    assert _scores(rows, target, folded, "kspace") == pytest.approx([15, 0], abs=1e-4)


def test_other_metrics_ask_for_nothing_and_a_batch_without_truth_is_refused():
    images, batch = _batch(False)
    assert saturation_fields(("rep_variance",), {}, images, None) == {}
    with pytest.raises(ValueError, match="keep the scans whole"):
        saturation_fields(NAMES, batch, images[:1], None)
    del batch["bound_fraction"]
    with pytest.raises(ValueError, match=r"no \['bound_fraction'\]"):
        saturation_fields(NAMES, batch, images, None)


def test_planted_images_without_coil_maps_are_refused():
    kspace, batch = _batch(True)
    rows = next(images_as_rows([{"input": kspace, **batch}]))
    with pytest.raises(ValueError, match="no coil maps"):
        saturation_fields(NAMES, rows, rows["input"], None)


def test_planted_a_scan_cut_into_its_images_is_not_read_as_a_series():
    kspace, batch = _batch(True)
    one = kspace[:, :3, ..., 0]  # as many channels as the scan has images
    cut = {k: v[..., 0] if v.ndim == 5 else v for k, v in batch.items()}
    with pytest.raises(ValueError, match="keep the scans whole"):
        saturation_fields(NAMES, cut, one, cut["sensitivity_maps"])
