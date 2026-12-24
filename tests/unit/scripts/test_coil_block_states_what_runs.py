"""Tests for ``scripts/migrations/coil_block_states_what_runs.py`` on scratch YAMLs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "coil_block_states_what_runs.py"
)


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_coil_block_mig", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _arm(tmp_path: Path, *, mode: str | None, combine: str, domain: str, channels: str) -> Path:
    coils = f"  coils:\n    processing_mode: {mode}  # declared\n" if mode else ""
    text = (
        "# an arm\n"
        f"data:\n  dataset_type: kspace\n{coils}"
        "physics:\n"
        "  # the block\n"
        "  coil_processing:\n"
        "    compression: {method: none}\n"
        f"    combine: {{method: {combine}}}\n"
        f"    output: {{domain: {domain}, channels: {channels}}}\n"
        "    estimation: {method: power_iter, acs_size: 5}\n"
        "model:\n  name: x\n"
    )
    path = tmp_path / "arm.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _ctx(route: str, twin: bool = False):
    return lambda path: (route, twin)


def _migrate(mig, path, route, twin=False, apply=False):
    return mig.migrate_file(path, apply=apply, context=_ctx(route, twin))


def test_block_rewritten_to_the_declared_mode(mig, tmp_path) -> None:
    path = _arm(tmp_path, mode="rss", combine="rss", domain="image", channels="magnitude")
    original = path.read_text()
    outcome, detail = _migrate(mig, path, "nifti_paired")
    assert (outcome, path.read_text()) == ("OK", original)  # a dry run writes nothing
    assert detail == "block: rss / none/rss/image/magnitude -> rss (nifti_paired)"


def test_apply_changes_only_the_two_axis_lines(mig, tmp_path, monkeypatch) -> None:
    path = _arm(tmp_path, mode="none", combine="none", domain="kspace", channels="real_interleaved")
    original = path.read_text().splitlines()
    monkeypatch.setattr(
        mig, "_resolved_axes", lambda p: ("none", "none", "none", "kspace", "complex")
    )
    assert _migrate(mig, path, "m4raw", apply=True)[0] == "OK"
    edited = path.read_text().splitlines()
    changed = [(a, b) for a, b in zip(original, edited, strict=True) if a != b]
    assert changed == [
        (
            "    output: {domain: kspace, channels: real_interleaved}",
            "    output: {domain: kspace, channels: complex}",
        )
    ]


def test_a_failed_verification_restores_the_file(mig, tmp_path, monkeypatch) -> None:
    path = _arm(tmp_path, mode="none", combine="none", domain="kspace", channels="real_interleaved")
    original = path.read_text()
    monkeypatch.setattr(
        mig, "_resolved_axes", lambda p: ("none", "none", "none", "kspace", "real_interleaved")
    )
    assert _migrate(mig, path, "m4raw", apply=True)[0] == "ROLLBACK"
    assert path.read_text() == original


def test_declared_none_on_the_loader_route_takes_the_blocks_flatten(mig, tmp_path) -> None:
    path = _arm(tmp_path, mode="none", combine="none", domain="kspace", channels="real_interleaved")
    assert _migrate(mig, path, "kspace")[1] == (
        "mode: none / none/none/kspace/real_interleaved -> flatten (kspace)"
    )
    new = mig._edit_mode(path.read_text(), "flatten")
    assert "    processing_mode: flatten  # declared\n" in new


def test_undeclared_mode_on_the_loader_route_needs_no_edit(mig, tmp_path) -> None:
    path = _arm(tmp_path, mode=None, combine="none", domain="kspace", channels="real_interleaved")
    assert _migrate(mig, path, "kspace") == ("SKIP", "")


def test_twin_arms_keep_a_description(mig, tmp_path) -> None:
    rss_image = _arm(tmp_path, mode=None, combine="rss", domain="image", channels="magnitude")
    outcome, detail = _migrate(mig, rss_image, "mrixfields", twin=True)
    assert (outcome, detail.split(":")[0]) == ("OK", "describe")
    edited = yaml.safe_load(mig._edit_block(rss_image.read_text(), "magnitude"))
    assert edited["physics"]["coil_processing"]["output"] == {
        "domain": "source",
        "channels": "magnitude",
    }
    composable = _arm(
        tmp_path, mode="none", combine="none", domain="image", channels="real_interleaved"
    )
    assert _migrate(mig, composable, "oracle_bssfp", twin=True)[0] == "KEEP"


@pytest.mark.parametrize(
    "axes",
    [("none", "kspace", "complex"), ("sense", "kspace", "complex")],
)
def test_a_block_that_already_states_the_mode_is_skipped(mig, tmp_path, axes) -> None:
    path = _arm(tmp_path, mode="none", combine=axes[0], domain=axes[1], channels=axes[2])
    assert _migrate(mig, path, "m4raw") == ("SKIP", "")


def test_svd_blocks_are_out_of_scope(mig) -> None:
    raw = {
        "data": {"coils": {"processing_mode": "svd"}},
        "physics": {"coil_processing": {"compression": {"method": "svd"}}},
    }
    assert mig.plan(raw, "kspace", False) is None
