"""Characterisation golden: every metric registered by ``evaluation_metrics``.

Each metric is resolved through the registry by name (a split moves the classes, not the
names) and scored on seeded synthetic pairs: two magnitude pairs, and for complex-only
metrics a combined and a two-coil complex pair. A raise is recorded as an outcome, not
dropped. Floats are compared with ``assert_close`` because the cluster CPU lane runs
other SIMD paths.
"""

from __future__ import annotations

import logging

import pytest
import torch

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, golden_json, load_json

GOLDEN = GOLDEN_ROOT / "metrics" / "evaluation_metrics.json"

# Registered from evaluation_metrics on dev 8f8b9f17cd.
METRICS = (
    "cjv", "clinical_ssim", "cnr", "complex_hfen", "cosine_similarity", "dice", "efc",
    "fber", "fsim", "ghosting_ratio", "gmsd", "gradient_entropy", "gradient_error", "iou",
    "ipen", "kspace_error", "kspace_error_combined", "kspace_error_per_coil", "mae",
    "ms_ssim", "mse", "nmse", "normalized_gradient_squared", "nr_iqa", "nrmse", "pearson",
    "phase_mse", "power_spectrum_consistency", "psnr", "rmse", "robust_mri_psnr", "snr",
    "spike_detection", "ssim", "uqi", "vif", "zipper_detection",
)  # fmt: skip
# Also registered there, but they load pretrained networks (a download): not run here.
NEEDS_PRETRAINED_WEIGHTS = ("fid", "inception_score", "kid", "lpips", "med_fid")
NEEDS_TORCHMETRICS = frozenset({"ms_ssim", "uqi"})


def _pairs() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(2026)

    def magnitude(shape):
        target = torch.rand(*shape, generator=g)
        return (target + 0.1 * torch.randn(*shape, generator=g)).clamp(0, 1), target

    def complex_pair(shape):
        target = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
        noise = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
        return target + 0.1 * noise, target

    return {
        "mag_b2c1_32": magnitude((2, 1, 32, 32)),
        "mag_b1c2_24x40": magnitude((1, 2, 24, 40)),
        "mag_b1c1_176": magnitude((1, 1, 176, 176)),  # above ms_ssim's five-scale floor
        "cplx_b2c1_32": complex_pair((2, 1, 32, 32)),
        "cplx_b1c2_24x40": complex_pair((1, 2, 24, 40)),
    }


def _outcome(name: str, preds: torch.Tensor, target: torch.Tensor) -> dict:
    from spectramr.core.metrics.registry import get_metric

    try:
        value = get_metric(name)(preds, target)
    except Exception as exc:  # the raise is the characterised behaviour
        return {"raises": type(exc).__name__}
    return {"value": torch.as_tensor(value).detach().double().flatten().tolist()}


def _registry():
    import spectramr.core.metrics.evaluation_metrics  # noqa: F401  (registers the metrics)
    from spectramr.core.metrics.registry import MetricsRegistry

    return MetricsRegistry


def _metric_outcomes(name: str) -> dict[str, dict]:
    is_complex = _registry().requires_complex(name)
    pairs = _pairs()
    picked = [k for k in pairs if k.startswith("cplx" if is_complex else "mag")]
    if name != "ms_ssim":
        picked = [k for k in picked if not k.endswith("_176")]
    return {k: _outcome(name, *pairs[k]) for k in picked}


def _all() -> dict[str, dict[str, dict]]:
    return {name: _metric_outcomes(name) for name in METRICS}


def _skip_if_backend_absent(name: str) -> None:
    from spectramr.core.metrics import evaluation_metrics as em

    if name in NEEDS_TORCHMETRICS and not em.torchmetrics_available():
        pytest.skip(f"{name}: torchmetrics is not importable here; golden not checked")


def _matches(got: dict, want: dict) -> bool:
    if got.keys() != want.keys():
        return False
    for case, outcome in want.items():
        if "raises" in outcome or "raises" in got[case]:
            if got[case] != outcome:
                return False
            continue
        try:
            torch.testing.assert_close(
                torch.tensor(got[case]["value"]),
                torch.tensor(outcome["value"]),
                rtol=1e-5,
                atol=1e-6,
            )
        except AssertionError:
            return False
    return True


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def expected() -> dict:
    return golden_json(GOLDEN, _all)


def test_golden_covers_exactly_the_listed_metrics(expected) -> None:
    assert sorted(expected) == sorted(METRICS), REGEN_HINT


@pytest.mark.parametrize("name", NEEDS_PRETRAINED_WEIGHTS)
def test_pretrained_metrics_stay_registered(name: str) -> None:
    assert _registry().is_registered(name)


@pytest.mark.parametrize("name", METRICS)
def test_metric_matches_golden(name: str, expected) -> None:
    _skip_if_backend_absent(name)
    got = _metric_outcomes(name)
    assert _matches(got, expected[name]), (
        f"{name}: got {got}, golden {expected[name]}. {REGEN_HINT}"
    )


def test_golden_comparison_can_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 15: a shifted PSNR must turn the comparison red."""
    want = load_json(GOLDEN)["psnr"]
    assert _matches(_metric_outcomes("psnr"), want)
    cls = type(_registry().get("psnr"))
    original = cls.compute_metric
    monkeypatch.setattr(cls, "compute_metric", lambda self, p, t, **kw: original(self, p, t) + 1e-3)
    assert not _matches(_metric_outcomes("psnr"), want)
