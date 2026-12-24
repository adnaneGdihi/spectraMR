"""The shared source helper sees every module of the diffusion package, and only real bindings."""

from __future__ import annotations

from ._diffusion_source import (
    package_source,
    package_trees,
    patch_everywhere,
)


def test_package_source_contains_one_signature_per_module() -> None:
    src = package_source()
    for signature in (
        "class DiffusionTrainingStrategy(",
        "def validation_loss_key(",
        "def merge_metric_passes(",
        "def refuse_output_range_clamp(",
        "def _cold_twin_blocker(",
        "def validation_emits_rung_keys_only(",
        "DIFFUSION_CAPABILITIES = ",
    ):
        assert signature in src


def test_package_trees_parse_every_module() -> None:
    assert len(package_trees()) >= 8


def test_patch_everywhere_on_a_name_nobody_binds_returns_nothing(monkeypatch) -> None:
    assert patch_everywhere(monkeypatch, "a_name_no_module_binds", object()) == []


def test_patch_everywhere_reaches_each_module_that_binds_the_name(monkeypatch) -> None:
    calls = []
    assert sorted(patch_everywhere(monkeypatch, "to_raw_basis", calls.append)) == [
        "metric_merge",
        "metrics_basis",
        "metrics_passes",
        "residual_scoring",
        "training_metrics",
        "validation_rung",
    ]
