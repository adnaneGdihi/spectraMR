"""Run directories for ``spectramr verify-run`` tests: a clean run, and plants that break it.

``clean_run`` writes an agreeing ``resolved_config.json`` (with a complete ``_facts``
block, so no settings rebuild is needed), ``step0_trace.json`` and ``provenance.json``.
Each test mutates one dict before writing to plant one disagreement.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

STRATEGY = "spectramr.infrastructure.training.strategies.gan.GANStrategy"
GENERATOR = "spectramr.models.unet.UNet"

FACTS: dict[str, Any] = {
    "strategy": {"resolved": STRATEGY},
    "model": {"factory_class": GENERATOR, "registry_class": GENERATOR},
    "domain": {"output_domain": "image", "spatial_rank": 2, "paradigm": "gan"},
    "losses": {
        "entries": [
            ["losses.reconstruction", "l1", "l1", True, True],
            ["losses.perceptual", "ssim", "ssim", True, True],
        ],
        "inline": [],
    },
    "metrics": {"selected": ["psnr", "ssim"]},
}

TRACE: dict[str, Any] = {
    "schema_version": 2,
    "status": "ok",
    "train": {
        "iteration": 0,
        "start_iteration": 0,
        "strategy": STRATEGY,
        "models": {"generator": {"class": GENERATOR, "wrapper": None}},
        "generator_output": {
            "status": "observed",
            "observed_domain": "real",
            "spatial_rank": 2,
            "spatial_rank_basis": "ndim - 2",
        },
        "declared": {
            "paradigm": "gan",
            "model_type": "unet",
            "spatial_rank": 2,
            "model_capabilities": {"output_domain": "image"},
        },
        "loss_terms": {
            "l1": {"status": "pass", "reason": None, "calls": 1, "weights": [1.0]},
            "ssim": {"status": "pass", "reason": None, "calls": 1, "weights": [0.1]},
            "g_l1": {"status": "unverified", "reason": "not summed by _stack_components"},
            "lr": {"status": "unverified", "reason": "not summed by _stack_components"},
        },
    },
    "validation": {
        "status": "observed",
        "iteration": 0,
        "metric_keys": ["val_psnr", "val_ssim", "val_psnr_heldout_x2", "val_loss"],
    },
}

PROVENANCE: dict[str, Any] = {
    "paradigm": "gan",
    "held_out_eval": {"severity": {"key": "validation.gates.held_out_severity", "levels": [2.0]}},
}


def clean_parts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Deep copies of ``(facts, trace, provenance)`` for one test to mutate."""
    return copy.deepcopy(FACTS), copy.deepcopy(TRACE), copy.deepcopy(PROVENANCE)


def write_run(
    run_dir: Path,
    facts: Any,
    trace: dict[str, Any] | None,
    provenance: dict[str, Any] | None,
    *,
    trace_name: str = "step0_trace.json",
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"_facts": facts} if facts is not None else {}
    (run_dir / "resolved_config.json").write_text(json.dumps(payload))
    if trace is not None:
        (run_dir / trace_name).write_text(json.dumps(trace))
    if provenance is not None:
        (run_dir / "provenance.json").write_text(json.dumps(provenance))
    return run_dir


def clean_run(run_dir: Path) -> Path:
    return write_run(run_dir, *clean_parts())
