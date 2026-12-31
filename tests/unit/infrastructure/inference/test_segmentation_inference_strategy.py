import torch

from spectramr.infrastructure.inference.segmentation_inference_strategy import (
    SegmentationInferenceStrategy,
)


class _Threshold(torch.nn.Module):
    """Class 1 above the normalised mean, class 0 below."""

    def forward(self, x):
        return torch.cat([-x, x], dim=1)


def test_the_output_is_the_label_map_on_the_input_grid():
    image = torch.zeros(2, 1, 8, 6)
    image[:, :, 2:5] = 900.0
    strategy = SegmentationInferenceStrategy(
        _Threshold(),
        torch.device("cpu"),
        {"training": {"segmentation": {"input_normalization": "zscore"}}},
    )
    out = (
        strategy.infer_single(image) if hasattr(strategy, "infer_single") else strategy.infer(image)
    )
    torch.testing.assert_close(out, (image > 0).float())
