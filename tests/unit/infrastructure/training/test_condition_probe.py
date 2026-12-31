"""Per-cell sums: first scoring of a batch only, stray indices counted apart."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from spectramr.core.condition_schedule import Cell
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.condition_probe import ConditionProbe


def _probe() -> ConditionProbe:
    reported = [Cell(n, "a", "p", "s") for n in "ab"]
    return ConditionProbe(cast(Any, SimpleNamespace(reported=reported)))


def _observe(probe, index, batch_index=0, **batch) -> None:
    target = torch.ones(2, 1, 2, 2)
    probe.observe(
        prediction=target * 1.5,
        input_batch=target * 2.0,
        target=target,
        batch_data={"condition_index": torch.tensor(index), **batch},
        batch_index=batch_index,
    )


def test_sums_are_nmse_per_cell_and_a_repeated_batch_is_ignored() -> None:
    probe = _probe()
    _observe(probe, [1, 5])
    _observe(probe, [0, 0])  # a held-out replay of batch 0
    assert probe.sums is not None
    assert probe.sums.tolist() == [[0, 0, 0], [0.25, 1.0, 1.0], [0.25, 1.0, 1.0]]
    _observe(probe, [0, 0], batch_index=1)
    assert probe.sums is not None
    assert probe.sums[0].tolist() == [0.5, 2.0, 2.0]
    probe.begin()
    assert probe.sums is None


def test_a_saturation_scan_as_coil_kspace_is_combined_before_it_is_scored() -> None:
    image, maps = torch.ones(1, 1, 8, 8) + 0j, torch.full((1, 4, 8, 8), 0.5 + 0j)
    kspace = fft2c(maps * image)
    batch = {"condition_index": torch.tensor([0]), "offsets_ppm": torch.zeros(1, 3)}
    batch |= {"measured_kspace": kspace, "sensitivity_complex": maps}
    probe = _probe()
    probe.observe(
        prediction=1.5 * image,
        input_batch=2 * kspace,
        target=kspace,
        batch_data=batch,
        batch_index=0,
    )
    assert probe.sums is not None
    assert probe.sums[0].tolist() == pytest.approx([0.25, 1.0, 1.0], abs=1e-5)


def test_a_batch_without_condition_index_raises() -> None:
    with pytest.raises(ValueError, match="condition_index"):
        _probe().observe(
            prediction=torch.ones(1, 1, 2, 2),
            input_batch=torch.ones(1, 1, 2, 2),
            target=torch.ones(1, 1, 2, 2),
            batch_data={},
            batch_index=0,
        )


@pytest.mark.parametrize("times", ["slice_times_s", "frame_time_s"])
def test_the_volumes_of_a_bold_run_and_the_frames_of_a_cine_are_scored_as_images(times) -> None:
    target = torch.ones(1, 3, 2, 2)
    rows: dict[str, Any] = {"prediction": 1.5 * target, "input_batch": 2 * target, "target": target}
    batch = {"condition_index": torch.tensor([0]), times: torch.zeros(1, 3)}
    probe = _probe()
    probe.observe(**rows, batch_data=batch, batch_index=0)
    assert probe.sums is not None and probe.sums[0].tolist() == [0.25, 1.0, 1.0]
    del batch[times]  # three channels without a time are coils, and coils need maps
    with pytest.raises(ValueError, match="sensitivity maps"):
        _probe().observe(**rows, batch_data=batch, batch_index=0)


@pytest.mark.parametrize("mark", ["offsets_ppm", "image_axis"])
def test_a_series_of_one_scan_is_scored_as_images_and_a_map_beside_its_estimate(mark) -> None:
    target = torch.ones(1, 3, 2, 2)
    batch = {"condition_index": torch.tensor([0]), mark: torch.zeros(1, 3)}
    probe = _probe()
    probe.observe(prediction=1.5 * target, input_batch=2 * target, target=target,
                  batch_data=batch, batch_index=0)  # fmt: skip
    assert probe.sums is not None and probe.sums[0].tolist() == [0.25, 1.0, 1.0]
    probe, one = _probe(), target[:, :1]
    probe.observe(prediction=1.5 * one, input_batch=target, target=one,
                  batch_data=batch | {"input_estimate": 3 * one}, batch_index=0)  # fmt: skip
    assert probe.sums is not None and probe.sums[0].tolist() == [0.25, 4.0, 1.0]
    # The lesion means stay in the unit of the map, whatever the scale of the scan.
    probe, mask = _probe(), torch.ones(1, 1, 2, 2)
    row = {"lesion_mask": mask, "scale": torch.tensor([7.0]), "subject_id": ["p"],
           "input_estimate": 3 * one, "contrast": ["mt"]}  # fmt: skip
    probe.observe(prediction=1.5 * one, input_batch=target, target=one, batch_data=batch | row,
                  batch_index=0)  # fmt: skip
    [lesion] = probe.lesions.rows()
    assert (lesion["mean"], lesion["mean_input"], lesion["mean_target"]) == (1.5, 3.0, 1.0)


def test_coil_kspace_is_scored_as_the_combined_magnitude() -> None:
    maps = torch.full((1, 2, 4, 4), 0.5**0.5, dtype=torch.complex64)
    image = torch.rand(1, 1, 4, 4) + 1.0
    kspace = fft2c(maps * image)
    probe = _probe()
    fields: dict[str, Any] = {
        "prediction": torch.cat([1.5 * image, torch.zeros_like(image)], dim=1),
        "input_batch": 2.0 * kspace,
        "target": kspace,
        "batch_index": 0,
    }
    index = torch.tensor([1])
    probe.observe(batch_data={"condition_index": index, "sensitivity_complex": maps}, **fields)
    assert probe.sums is not None
    assert probe.sums[1].tolist() == pytest.approx([0.25, 1.0, 1.0], abs=1e-5)
    with pytest.raises(ValueError, match="needs coil sensitivity maps"):
        _probe().observe(batch_data={"condition_index": index}, **fields)


def test_take_without_published_scores_raises() -> None:
    with pytest.raises(RuntimeError, match="no condition scores"):
        _probe().take()
