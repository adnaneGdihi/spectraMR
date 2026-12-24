"""The scoring.compute -> metrics.compute fold edits only those two keys and keeps comments."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/migrations/scoring_compute_into_metrics_compute.py"
)
_spec = importlib.util.spec_from_file_location("_fold", _SCRIPT)
fold = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fold)

ARM = """\
# the arm's rationale
metrics:
  # what we report
  compute: [psnr, ssim]
  domain: image
validation:
  scoring:
    primary: psnr
    compute:
    - psnr
    - lpips
    # keep the trust functional
    - ndcr
  cadence:
    every_n_steps: 100
training:
  strategy_class: ssdu
"""


def test_the_union_lands_in_metrics_and_scoring_compute_is_gone() -> None:
    edited = fold.plan_edit(ARM, ["psnr", "ssim", "lpips", "ndcr"])
    data = yaml.safe_load(edited)
    assert data["metrics"]["compute"] == ["psnr", "ssim", "lpips", "ndcr"]
    assert "compute" not in data["validation"]["scoring"]
    assert data["validation"]["scoring"]["primary"] == "psnr"


def test_everything_else_is_byte_identical_and_comments_survive() -> None:
    edited = fold.plan_edit(ARM, ["psnr", "ssim", "lpips", "ndcr"])
    assert "# the arm's rationale" in edited and "# what we report" in edited
    before, after = yaml.safe_load(ARM), yaml.safe_load(edited)
    for block in ("training",):
        assert before[block] == after[block]
    assert before["validation"]["cadence"] == after["validation"]["cadence"]
    assert before["metrics"]["domain"] == after["metrics"]["domain"]


def test_a_layout_it_cannot_locate_is_refused_not_guessed() -> None:
    assert fold.plan_edit("metrics:\n  compute: [psnr]\n", ["psnr"]) is None
    no_scoring = ARM.replace("  scoring:\n", "  scored:\n")
    assert fold.plan_edit(no_scoring, ["psnr"]) is None


def test_a_scoring_block_with_only_compute_is_removed_whole() -> None:
    """Left behind, an empty ``scoring:`` parses as null and the arm stops loading."""
    arm = "metrics:\n  compute: [psnr]  # was flags\nvalidation:\n  scoring:\n    compute:\n    - ssim\nx: 1\n"
    edited = fold.plan_edit(arm, ["psnr", "ssim"])
    data = yaml.safe_load(edited)
    assert "scoring" not in (data["validation"] or {}) and data["x"] == 1
    assert "# was flags" in edited
