"""Registration facts of ``evaluation_metrics``: what a split must not change.

The values golden pins numbers; this pins the registry rows (names, capability
tables, direction, defining class) and the public names. A class moved to a module nobody
imports is simply absent from the registry, so absence has to turn a test red.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import pytest

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, golden_json

FACTS = GOLDEN_ROOT / "metrics" / "evaluation_metrics_facts.json"
PACKAGE = "spectramr.core.metrics.evaluation_metrics"

# 43 classes, 5 functions and 3 aliases defined at module scope on dev e698b45a41.
PUBLIC_NAMES = (
    "BaseMetric", "CJV", "CNR", "ClinicalSSIM", "ComplexHFEN", "CosineSimilarity", "Dice",
    "EFC", "FBER", "FID", "FSIM", "GMSD", "GhostingRatio", "GradientEntropy", "GradientError",
    "IPEN", "IS", "InceptionScoreMetric", "IoU", "KID", "KSpaceError", "KSpaceErrorCombined",
    "KSpaceErrorPerCoil", "LPIPS", "MAE", "MSE", "MSSSIM", "MedFID", "NMSE", "NRIQA", "NRMSE",
    "NormalizedGradientSquared", "PSC", "PSNR", "PearsonCorrelation", "PhaseMSE",
    "PowerSpectrumConsistency", "RMSE", "RobustMRI_PSNR", "SNR", "SSIM", "SSIMMetric",
    "SpikeDetection", "UQI", "VIF", "ZipperDetection", "apply_log_filter", "compute_ssim_map",
    "gaussian_kernel", "resolve_image_data_range", "torchmetrics_available",
)  # fmt: skip
ALIASES = {"SSIM": "SSIMMetric", "IS": "InceptionScoreMetric", "PSC": "PowerSpectrumConsistency"}


def _registry():
    import spectramr.core.metrics.evaluation_metrics  # noqa: F401  (registers the metrics)
    from spectramr.core.metrics.registry import MetricsRegistry

    return MetricsRegistry


def _owned(reg=None) -> dict[str, type]:
    reg = reg or _registry()
    return {n: c for n, c in reg._metrics.items() if c.__module__.startswith(PACKAGE)}


def _facts(reg=None) -> dict[str, dict]:
    from spectramr.core.metrics.metric_directions import resolve_direction

    reg = reg or _registry()
    out = {}
    for name, cls in sorted(_owned(reg).items()):
        tags = reg._workflow_tags.get(name) or {}
        out[name] = {
            "class": cls.__qualname__,
            "bases": [b.__name__ for b in cls.__bases__],
            "requires_reference": reg.requires_reference(name),
            "needs_context": reg.needs_context(name),
            "needs": list(reg.needs(name)),
            "requires_complex": reg.requires_complex(name),
            "workflows": sorted(str(r.value) for r in tags.get("workflows") or ()),
            "tasks": sorted(str(t.value) for t in tags.get("tasks") or ()),
            "higher_is_better": resolve_direction(name),
            "input_signature": reg.input_signature(name),
        }
    return out


def _missing_public(module) -> list[str]:
    return [n for n in PUBLIC_NAMES if not hasattr(module, n)]


@pytest.fixture(scope="module")
def expected() -> dict:
    return golden_json(FACTS, _facts)


def test_registry_rows_match_facts(expected) -> None:
    got = _facts()
    assert sorted(got) == sorted(expected), REGEN_HINT
    assert got == expected, REGEN_HINT


def test_forty_two_metrics_are_registered_by_the_package(expected) -> None:
    assert len(expected) == 42


def test_public_names_resolve_on_the_package() -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    assert len(PUBLIC_NAMES) == 51
    assert _missing_public(em) == []
    for alias, target in ALIASES.items():
        assert getattr(em, alias) is getattr(em, target)


def test_registered_classes_are_the_package_attributes(expected) -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    for name, cls in _owned().items():
        assert getattr(em, cls.__qualname__) is cls, name


def test_cold_import_of_the_metrics_package_registers_all_names(expected) -> None:
    code = (
        "import json, spectramr.core.metrics as m\n"
        "from spectramr.core.metrics.registry import MetricsRegistry as R\n"
        f"print(json.dumps({{'missing': sorted(set({sorted(expected)!r}) - set(R._metrics)),"
        " 'deps': m.MISSING_OPTIONAL_DEPS}))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
        env={**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"},
    )  # fmt: skip
    assert run.returncode == 0, run.stderr[-2000:]
    result = json.loads(run.stdout.strip().splitlines()[-1])
    assert result["missing"] == []
    assert [k for k in result["deps"] if k.startswith(PACKAGE)] == []


# Rule 15: each detector above must be able to fail.


def test_planted_dropped_registration_is_detected(expected) -> None:
    reg = _registry()
    snap = reg.snapshot()
    try:
        del reg._metrics["gmsd"]
        got = _facts(reg)
        assert "gmsd" not in got and got != expected
    finally:
        reg.restore(snap)


def test_planted_flag_change_is_detected(expected) -> None:
    reg = _registry()
    snap = reg.snapshot()
    try:
        reg._requires_reference["cjv"] = not reg._requires_reference["cjv"]
        assert _facts(reg) != expected
    finally:
        reg.restore(snap)


def test_planted_missing_public_name_is_detected() -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    stub = types.SimpleNamespace(**{n: getattr(em, n) for n in PUBLIC_NAMES if n != "PSNR"})
    assert _missing_public(stub) == ["PSNR"]


# Where each moved public name is defined; extended by every move PR of the split.
DEFINED_IN = {
    "BaseMetric": "base",
    "resolve_image_data_range": "image_data_range",
    "torchmetrics_available": "torchmetrics_gate",
    "gaussian_kernel": "ssim_core",
    "compute_ssim_map": "ssim_core",
    "SSIMMetric": "ssim",
    "ClinicalSSIM": "ssim",
    "MSSSIM": "ssim_torchmetrics",
    "UQI": "ssim_torchmetrics",
    "GMSD": "structural",
    "FSIM": "structural",
    "VIF": "structural",
    "PSNR": "psnr",
    "RobustMRI_PSNR": "robust_psnr",
    "MSE": "pointwise",
    "MAE": "pointwise",
    "RMSE": "pointwise",
    "NMSE": "pointwise",
    "NRMSE": "pointwise",
    "GradientError": "pointwise",
    "SNR": "pointwise",
    "PearsonCorrelation": "pointwise",
    "CosineSimilarity": "pointwise",
    "apply_log_filter": "complex_fidelity",
    "ComplexHFEN": "complex_fidelity",
    "IPEN": "complex_fidelity",
    "PhaseMSE": "complex_fidelity",
    "InceptionScoreMetric": "inception_score",
    "FID": "fid",
    "MedFID": "med_fid",
    "KID": "kid",
    "LPIPS": "lpips",
    "KSpaceError": "kspace_spectral",
    "KSpaceErrorCombined": "kspace_spectral",
    "KSpaceErrorPerCoil": "kspace_spectral",
    "SpikeDetection": "kspace_spectral",
    "PowerSpectrumConsistency": "kspace_spectral",
    "GradientEntropy": "no_reference",
    "NormalizedGradientSquared": "no_reference",
    "EFC": "no_reference",
    "FBER": "no_reference",
    "CNR": "no_reference",
    "CJV": "no_reference",
    "NRIQA": "no_reference",
    "Dice": "overlap_scores",
    "IoU": "overlap_scores",
    "GhostingRatio": "artefact",
    "ZipperDetection": "artefact",
}
# Mutable module globals live in their owner only: a copy on the facade would be a stale snapshot.
OWNED_GLOBALS = {
    "base": ("METRIC_CHUNK_IMAGES",),
    "torchmetrics_gate": ("TORCHMETRICS_AVAILABLE", "_TORCHMETRICS_IMPORT_ERROR"),
    "torchvision_backbone": ("torchvision",),
}


@pytest.mark.parametrize("name, module", sorted(DEFINED_IN.items()))
def test_moved_name_is_defined_in_its_family_module(name: str, module: str) -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    assert getattr(em, name).__module__ == f"{PACKAGE}.{module}"


def test_mutable_globals_are_not_on_the_facade() -> None:
    import importlib

    import spectramr.core.metrics.evaluation_metrics as em

    for module, names in OWNED_GLOBALS.items():
        owner = importlib.import_module(f"{PACKAGE}.{module}")
        for name in names:
            assert hasattr(owner, name)
            assert not hasattr(em, name), f"{name} would be a stale snapshot on the facade"


def test_a_patch_on_the_gate_is_read_through_the_facade(monkeypatch) -> None:
    import spectramr.core.metrics.evaluation_metrics as em
    from spectramr.core.metrics.evaluation_metrics import torchmetrics_gate as gate

    monkeypatch.setattr(gate, "TORCHMETRICS_AVAILABLE", False)
    assert em.torchmetrics_available() is False
    monkeypatch.setattr(gate, "TORCHMETRICS_AVAILABLE", True)
    assert em.torchmetrics_available() is True


def test_a_stale_patch_target_on_the_facade_fails_loudly(monkeypatch) -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    with pytest.raises(AttributeError):
        monkeypatch.setattr(em, "TORCHMETRICS_AVAILABLE", False)
    with pytest.raises(AttributeError):
        monkeypatch.setattr(em, "METRIC_CHUNK_IMAGES", 2)


def test_all_lists_exactly_the_public_names() -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    assert sorted(em.__all__) == sorted(PUBLIC_NAMES)
    assert _undeclared(em.__all__) == []


def _undeclared(declared) -> list[str]:
    return [n for n in PUBLIC_NAMES if n not in declared]


def test_planted_name_dropped_from_all_is_detected() -> None:
    import spectramr.core.metrics.evaluation_metrics as em

    assert _undeclared([n for n in em.__all__ if n != "PSNR"]) == ["PSNR"]


def test_only_kspace_spectral_imports_fft2c() -> None:
    import ast
    from pathlib import Path

    import spectramr.core.metrics.evaluation_metrics as em

    users = sorted(
        f.name
        for f in Path(em.__file__).parent.glob("*.py")
        if any(
            isinstance(n, ast.ImportFrom) and n.module and n.module.endswith("fft_ops")
            for n in ast.parse(f.read_text()).body
        )
    )
    assert users == ["kspace_spectral.py"]
