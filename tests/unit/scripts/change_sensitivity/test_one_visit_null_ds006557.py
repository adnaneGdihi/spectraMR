"""The CSF measure is linear in fluid and blind to gain; the report drops failed fits by name."""

from __future__ import annotations

import numpy as np
import pytest

from tests.utils.repo_scripts import load_script_module

pytest.importorskip("SimpleITK")
script = load_script_module(
    "scripts/change_sensitivity/one_visit_null_ds006557.py", "one_visit_null_ds006557"
)


def _head(half: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scan = np.full((30, 30, 30), 100.0)
    c = slice(15 - half, 15 + half)
    scan[c, c, c] = 300.0
    region = np.zeros_like(scan)
    region[8:22, 8:22, 8:22] = 1
    return scan, region, 1 - region


def test_volume_and_gain() -> None:
    scan, region, shell = _head(4)
    assert script.csf_volume(scan, region, shell, 0.001) == pytest.approx(0.512)
    assert script.csf_volume(3 * scan, region, shell, 0.001) == pytest.approx(0.512)


def test_no_contrast_raises() -> None:
    _, region, shell = _head(4)
    with pytest.raises(ValueError, match="contrast"):
        script.csf_volume(np.full(region.shape, 5.0), region, shell, 0.001)


def test_a_failed_fit_is_dropped_and_named() -> None:
    rng = np.random.default_rng(0)
    rows = [
        {
            "subject": f"s{i:02d}",
            "session": v,
            "plane": p,
            "reference_ml": 10.0 + i,
            "ml": 10.0 + i + rng.normal(),
            "correlation": 0.1 if (i, v, p) == (3, "HFE", "sag") else 0.9,
        }
        for i in range(12)
        for v in script.SESSIONS
        for p in script.PLANES
    ]
    result = script.report(rows)
    assert result["dropped"] == {"s03": ["HFE-sag"]}
    assert len(result["kept"]) == 11 and result["ml"]["subjects"] == 11
