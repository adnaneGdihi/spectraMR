"""The drift option of a temperature: what it accepts and that it is the library's correction."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.models.generators.classical_recon_thermometry import (
    DRIFT_REFERENCE,
    drift_corrected,
    drift_option,
    lacks_reference,
    split_reference,
)

_PRF = {"name": "prf_temperature", "outputs": [("temperature", "float32", "degC")]}


def test_each_item_has_its_own_reference() -> None:
    pytest.importorskip("spectramr_io.thermometry", reason="NOT TESTED: no thermometry")
    column = torch.linspace(-1, 1, 12).expand(12, 12)
    hot = torch.zeros(2, 12, 12)
    hot[0, 3:6, 3:6], hot[1, 7:9, 2:9] = 10.0, 20.0
    drift = torch.stack([1 + column, 3 - 2 * column])
    result = SimpleNamespace(outputs={"temperature": (hot + drift).unsqueeze(1)})
    out = drift_corrected(result, (hot == 0).float(), 1).outputs["temperature"]
    torch.testing.assert_close(out[:, 0], hot, atol=1e-4, rtol=0)


def test_without_an_order_nothing_changes() -> None:
    result, arrays = SimpleNamespace(outputs={}), {DRIFT_REFERENCE: torch.ones(1)}
    assert drift_corrected(result, None, None) is result
    assert split_reference(arrays, None) == (arrays, None)
    assert split_reference(arrays, 1) == (None, arrays[DRIFT_REFERENCE])
    assert lacks_reference([], None) is None and lacks_reference([DRIFT_REFERENCE], 1) is None


@pytest.mark.parametrize("planted", [-1, 4, True, 1.5, "linear"])
def test_planted_an_order_the_library_lacks(planted) -> None:
    with pytest.raises(ValueError, match="drift_order is one of"):
        drift_option(_PRF, planted)


def test_planted_a_method_without_a_temperature_or_an_arm_without_the_map() -> None:
    with pytest.raises(ValueError, match="returns no temperature"):
        drift_option({"name": "mtr", "outputs": [("mtr", "float32", "percent")]}, 1)
    with pytest.raises(ValueError, match=DRIFT_REFERENCE):
        drift_corrected(SimpleNamespace(outputs={}), None, 1)
    assert "does not state" in str(lacks_reference(["te"], 1))
