import pytest
import torch

from spectramr.infrastructure.services.downstream.segmentation_scorer import (
    SCORE_KEY,
    DownstreamSegmentationScorer,
    load_segmenter,
)


class _Threshold(torch.nn.Module):
    def forward(self, x):
        return torch.cat([0.5 - x, x - 0.5], dim=1)


def test_the_score_is_the_dice_of_the_two_segmentations():
    scorer = DownstreamSegmentationScorer(_Threshold(), 2, torch.device("cpu"))
    target = torch.zeros(1, 1, 4, 4)
    target[..., :2, :] = 1.0
    prediction = torch.zeros(1, 1, 4, 4)
    prediction[..., :1, :] = 1.0
    assert scorer(target, target)[SCORE_KEY] == 1.0
    assert scorer(prediction, target)[SCORE_KEY] == pytest.approx(2 / 3)


def test_a_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere"):
        load_segmenter(tmp_path / "nowhere.safetensors", None, torch.device("cpu"))
