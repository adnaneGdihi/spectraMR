"""The truth of a BOLD run on its way from the validation batch to the activation metrics."""

import types

import pytest
import torch

from spectramr.core.metrics.bold_activation import BOLD_FIELDS
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.types import ValidationMetricsConfig
from spectramr.infrastructure.training.strategies.mixins.validation_bold import bold_fields
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    SUPPLIED_FIELDS,
    fold_depth,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context_metrics import (
    compute_context_metrics,
)

NAMES = ("bold_amplitude_error", "bold_activation_dice")
B, T, N, S = 2, 40, 8, 3


def _batch(slices: int | None):
    """A run whose slices are active at different times: a wrong pairing loses the activation."""
    tail = () if slices is None else (slices,)
    t = torch.arange(T, dtype=torch.float32)
    each = torch.stack([((t + 3 * s) % 16 >= 8).float() for s in range(slices or 1)], 1)
    design = each if slices is None else each[..., None]
    amplitude = torch.zeros(B, 1, N, N, *tail)
    amplitude[:, :, 2:5, 2:5] = 1.0
    te = torch.tensor([0.02, 0.04])
    time = each[:, 0].view(1, T, 1, 1) if slices is None else each.view(1, T, 1, 1, slices)
    shaped = te.view(-1, *([1] * (amplitude.ndim - 1)))
    noise = 1e-4 * torch.randn(B, T, N, N, *tail, generator=torch.Generator().manual_seed(0))
    series = 1 + time * amplitude * shaped + noise
    batch = {
        "design": design.expand(B, *design.shape), "amplitude_per_s": amplitude,
        "activation": (amplitude > 0).float(), "te_s": te,
    }  # fmt: skip
    return series, batch


@pytest.mark.parametrize("slices", [None, S])
def test_the_true_run_scores_full_marks_through_the_validation_path(slices):
    assert set(BOLD_FIELDS) <= SUPPLIED_FIELDS
    series, batch = _batch(slices)
    folded = fold_depth(series)[0]
    computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": list(NAMES)})
    )
    model = types.SimpleNamespace(input_type="image", output_type="image")
    out = compute_context_metrics(
        computer, NAMES, folded, folded, folded, batch, model, lambda x: x, signal_domain="image"
    )
    assert float(out["val_bold_amplitude_error"]) < 0.05
    assert float(out["val_bold_activation_dice"]) > 0.95


def test_other_metrics_ask_for_nothing_and_a_run_without_truth_is_refused():
    series, batch = _batch(None)
    assert bold_fields(("rep_variance",), {}, series) == {}
    del batch["design"]
    with pytest.raises(ValueError, match=r"no \['design'\]"):
        bold_fields(NAMES, batch, series)
