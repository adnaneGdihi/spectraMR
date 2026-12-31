"""Fingerprinting, perfusion and spectroscopy methods from config to score, on the script's items.

``irgnm_t1`` has a planted Look-Locker series here; its measured phantom needs the dataset.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from tests.unit.data import _solver_items as items
from tests.unit.data._series_items import SERIES, series_item


@pytest.mark.parametrize("method", SERIES)
def test_a_series_method_recovers_what_its_items_were_made_with(tmp_path, method) -> None:
    params, source, bounds = SERIES[method]
    given = items.settings(
        tmp_path, method, series_item(*source), params, data={"solver_items": {"score": [*bounds]}}
    )
    metrics, generator = items.validation_pass(given)
    assert metrics["val_batches_attempted"] == 2 and metrics["val_batches_failed"] == 0
    scores = {name: metrics[f"val_{name}_nmse"] for name in bounds}
    assert all(scores[name] < bound for name, bound in bounds.items()), scores
    assert metrics["val_failed_voxel_share"] < 0.05
    assert generator.solver_record["solver_items"]["arrays_not_read"] == []


def test_blip_comes_as_close_to_the_series_as_its_atoms_allow(tmp_path) -> None:
    """From half the samples, against the best atom of each voxel of the noiseless series."""
    item = series_item(*SERIES["blip"][1])
    series, inside = item["references"]["image"][0], item["valid"]
    atoms, voxels = item["arrays"]["dictionary"][0], series[:, inside]
    share = atoms.conj() @ voxels
    best = np.abs(share).argmax(0)
    nearest = atoms[best].T * share[best, np.arange(len(best))]
    floor = (np.abs(nearest - voxels) ** 2).sum() / (np.abs(voxels) ** 2).sum()
    given = items.settings(tmp_path, "blip", item, data={"solver_items": {"score": ["image"]}})
    metrics, _ = items.validation_pass(given)
    assert floor * 0.99 < metrics["val_image_nmse"] < 1.1 * floor


def _planted(method: str, array: str, change) -> dict:
    item = series_item(*SERIES[method][1])
    value, *rest = item["arrays"][array]
    item["arrays"][array] = (change(value), *rest)
    return item


@pytest.mark.parametrize(
    "method, array, change",
    [
        ("tofts_lm", "aif", lambda a: np.roll(a, 5)),
        ("tofts_linear", "time", lambda t: t / 60),  # minutes under the name of seconds
        ("mrf_match", "table", lambda t: t[::-1]),
        ("mrf_match_svd", "dictionary", lambda d: d[:, ::-1]),
    ],
)
def test_planted_a_wrong_array_shows_in_the_score(tmp_path, method, array, change) -> None:
    params, _, bounds = SERIES[method]
    primary = next(iter(bounds))
    given = items.settings(
        tmp_path,
        method,
        _planted(method, array, change),
        params,
        data={"solver_items": {"score": [primary]}},
    )
    metrics, _ = items.validation_pass(given)
    assert metrics["val_nmse"] > 10 * bounds[primary] or metrics["val_failed_voxel_share"] > 0.5, (
        metrics["val_nmse"]
    )


def test_planted_a_dwell_time_other_than_the_items_stops_the_run(tmp_path) -> None:
    item = series_item(*SERIES["amares"][1])
    with pytest.raises(Exception, match=r"made with dt = 0\.0005"):
        items.validation_pass(items.settings(tmp_path, "amares", item, {"dt": 1e-3}))


def test_irgnm_t1_reads_a_mask_for_every_frame(tmp_path) -> None:
    n, rng = 32, np.random.default_rng(0)
    row, col = np.meshgrid(*[np.linspace(-1, 1, n)] * 2, indexing="ij")
    tube = row**2 + col**2 < 0.5
    t1, ti = 700 + 300 * col, np.linspace(40, 4000, 16)
    # A continuous readout: M0 = 1, a steady state of 0.6, and T1* = 0.6 T1.
    decay = np.exp(-ti[:, None, None] / (0.6 * t1))
    images = tube * (0.6 - 1.6 * decay) * np.exp(0.4j * row)
    maps = np.stack([np.exp(-((row - a) ** 2) / 2 + 1j * a * col) for a in (-1, 1)])
    maps /= np.sqrt((np.abs(maps) ** 2).sum(0))
    mask = np.repeat(rng.random((16, n, 1)) < 0.5, n, axis=2)
    mask[:, n // 2 - 4 : n // 2 + 4] = True
    kspace = fft2c(torch.from_numpy(maps * images[:, None]).to(torch.complex64)).numpy()
    item = {
        "data": kspace * mask[:, None],
        "domain": "kspace",
        "holds": "complex",
        "axes": ["transient", "coil", "row", "column"],
        "arrays": {"mask": (mask, ""), "maps": (maps, ""), "ti": (ti, "ms")},
        "references": {"t1": (t1, "ms")},
        "valid": tube,
    }
    metrics, _ = items.validation_pass(items.settings(tmp_path, "irgnm_t1", item))
    assert metrics["val_batches_failed"] == 0 and metrics["val_failed_voxel_share"] == 0
    assert metrics["val_t1_nmse"] < 1e-3


@pytest.mark.parametrize("method", ["amares", "hsvd", "cadzow"])
def test_the_audit_lets_a_spectroscopy_arm_feed_decays_to_a_solver(method) -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    arm = f"experiments/inprogress/reconstruction/{method}_simulated.yaml"
    checker = ConfigHealthChecker.__new__(ConfigHealthChecker)
    settings = TrainingSettings.from_yaml(arm)
    assert checker.check_workflow_declared(settings).passed
    result = checker.check_workflow_signal_domain(settings)
    assert result.passed and "matches 'mri_spectroscopy'" in result.message
