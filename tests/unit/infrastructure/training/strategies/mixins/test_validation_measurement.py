"""``measurement_operands`` reads the kept fields through the data-layer owner ``require_measurement``."""

import re

import pytest
import torch

from spectramr.data import measurement_fields
from spectramr.infrastructure.training.strategies.mixins import validation_measurement
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import (
    measurement_operands,
)


def _batch() -> dict:
    return {
        "measured_kspace": torch.randn(2, 3, 6, 8, dtype=torch.complex64),
        "mask": torch.ones(2, 1, 6, 8),
        "sensitivity_complex": torch.randn(2, 3, 6, 8, dtype=torch.complex64),
        "measurement_grid": torch.tensor([[6, 8], [6, 8]]),
    }


def test_no_grid_is_none_and_the_owner_is_not_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(validation_measurement, "require_measurement", lambda *a: calls.append(a))
    batch = _batch()
    del batch["measurement_grid"]
    assert measurement_operands(batch, torch.zeros(2, 1, 6, 8)) is None
    assert calls == []


def test_the_operands_come_from_require_measurement(monkeypatch):
    seen = []
    real = measurement_fields.require_measurement

    def spy(batch, context):
        seen.append(context)
        return real(batch, context)

    monkeypatch.setattr(validation_measurement, "require_measurement", spy)
    batch = _batch()
    kept = measurement_operands(batch, torch.zeros(2, 1, 6, 8))
    assert seen == ["validation"]
    assert torch.equal(kept.y_kspace, batch["measured_kspace"])
    assert torch.equal(kept.coil_maps, batch["sensitivity_complex"])
    assert kept.window == (0, 0, 6, 8)


@pytest.mark.parametrize("absent", ["measured_kspace", "mask", "sensitivity_complex"])
def test_a_kept_batch_missing_a_field_raises_naming_the_knob(absent):
    batch = _batch()
    del batch[absent]
    with pytest.raises(ValueError, match=re.escape("data.coils.keep_measurement")) as caught:
        measurement_operands(batch, torch.zeros(2, 1, 6, 8))
    assert absent in str(caught.value) and "validation" in str(caught.value)


def test_a_mixed_grid_still_raises_before_any_field_is_checked():
    batch = {"measurement_grid": torch.tensor([[6, 8], [6, 6]])}
    with pytest.raises(ValueError, match="spans acquisition grids"):
        measurement_operands(batch, torch.zeros(2, 1, 6, 8))


def test_a_simulated_scan_hands_the_metrics_its_own_measurement():
    """ndcr of the image that was measured is 0, and is undefined without the wiring."""
    from types import SimpleNamespace

    from spectramr.core.metrics.computer import ValidationMetricsComputer
    from spectramr.core.metrics.types import ValidationMetricsConfig
    from spectramr.infrastructure.physics.fft_ops import fft2c
    from spectramr.infrastructure.training.strategies.mixins.validation_context_metrics import (
        compute_context_metrics,
    )

    batch = _batch()
    del batch["measurement_grid"]
    image = torch.randn(2, 1, 6, 8, dtype=torch.complex64)
    batch["mask"][..., ::2] = 0.0
    batch["measured_kspace"] = batch["mask"] * fft2c(batch["sensitivity_complex"] * image)
    computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_list(["ndcr"]), device=torch.device("cpu")
    )

    def score(served, wrong=0.0, simulated=True):
        x = torch.view_as_real(image * (1.0 + wrong))[:, 0].movedim(-1, 1)
        return compute_context_metrics(
            computer, ("ndcr",), x, x, x, served, SimpleNamespace(input_type="image"),
            lambda v: v, signal_domain="image", simulated_scan=simulated,
        )["val_ndcr"]  # fmt: skip

    assert score(batch) < 1e-5
    assert score(batch, wrong=0.5) == pytest.approx(0.5, abs=1e-4)
    assert score(batch, simulated=False) != score(batch, simulated=False)
    del batch["measured_kspace"]
    with pytest.raises(ValueError, match="no measured_kspace"):
        score(batch)


def test_only_a_simulated_scan_holds_one_measurement_per_image():
    from types import SimpleNamespace

    def arm(twin, kind="scanner_twin"):
        return SimpleNamespace(data=SimpleNamespace(dataset_type=kind, scanner_twin=twin))

    assert validation_measurement.simulates_scans(arm(SimpleNamespace(item="scan")))
    assert not validation_measurement.simulates_scans(arm(SimpleNamespace(item="saturation")))
    assert not validation_measurement.simulates_scans(arm(SimpleNamespace(item="scan"), "m4raw"))
