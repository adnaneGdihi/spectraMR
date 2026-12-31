"""``spectramr stress-test``: one model over simulated conditions, on the same patients.

Each condition is the held-out test pass of the training pipeline (``--validate-only`` on the
checkpoint) over a data block derived from the arm's own (:mod:`~.stress_contract`), so the model
is fed and scored by the code that trained it. The zero-filled and SENSE references are the same pass with the
``classical_recon`` model. Every scan is SIMULATED.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from spectramr.accelerator import (
    initialize_accelerator,
    resolved_enable_cudnn,
    resolved_fp32_precision,
)
from spectramr.config.schemas.stress_test import StressSpecSchema
from spectramr.config.settings import TrainingSettings
from spectramr.core.execution_ledger import ExecutionLedger
from spectramr.core.run_artifacts import FINAL_EVAL_JSON
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets._scanner_twin_shared import shared_scans
from spectramr.infrastructure.reporting.stress_test import write_stress_report
from spectramr.infrastructure.training.strategies.sense_combined_input import (
    takes_sense_combined_input,
    with_unit_norm_maps,
)
from spectramr.infrastructure.validation.resolved_config_artifact import (
    DATA_ROOT_KEY,
    DECLARED_KEY,
)
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    regrade_artifact,
    settings_from_resolved_config,
)
from spectramr.pipelines.stress_conditions import NOMINAL, conditions_of
from spectramr.pipelines.stress_contract import derived_block, seen, trained_on
from spectramr.pipelines.training.pipeline.run import run_training_pipeline

logger = logging.getLogger(__name__)

__all__ = ["load_spec", "run_stress_test"]

SENSE_RULE = "mu = median over the condition's scans of 2 noise_std^2 N / |y|^2, absolute"

_SOLVER_STRATEGY = (
    "spectramr.infrastructure.training.strategies.reconstruction.ReconstructionTrainingStrategy"
)


def load_spec(path: Path) -> StressSpecSchema:
    return StressSpecSchema.model_validate(yaml.safe_load(Path(path).read_text()))


def _edited(declared: dict[str, Any], data: dict[str, Any], spec: Any, out: Path) -> dict[str, Any]:
    """The arm's declared config, scoring ``data`` once and writing under ``out``."""
    d = copy.deepcopy(declared)
    d["data"] = data
    d["training"] = {**d["training"], "test_pass_only": True, "output_dir": str(out)}
    d["training"].pop("validate_only", None)
    d["run"] = {**(d.get("run") or {}), "seed": spec.seed, "seeds": {"split": spec.seed}}
    d["model"] = {k: v for k, v in d["model"].items() if k != "checkpoint_path"}
    logging_block = d.setdefault("logging", {})
    logging_block["sinks"] = {**(logging_block.get("sinks") or {}), "dir": str(out / "logs")}
    d["reporting"] = {"enabled": False}
    validation = d.setdefault("validation", {})
    validation.update(enabled=True, per_batch_rows=True, export_kspace=False)
    validation["loader"] = {**(validation.get("loader") or {}), "batch_size": 1}
    for unused in ("num_batches", "num_samples"):
        validation["loader"].pop(unused, None)
    d["condition_controller"] = {"type": "uniform", "cell_cap": 1.0}
    return d


def _classical_edit(d: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
    """The same condition reconstructed by a solver from the k-space and the simulator's maps."""
    d = copy.deepcopy(d)
    coils = d["data"]["scanner_twin"]["n_coils"]
    d["data"]["domain"] = {**d["data"]["domain"], "output": "kspace", "target_channels": 2 * coils}
    d["training"].update(
        strategy_class=_SOLVER_STRATEGY, input_domain="kspace", output_domain="image",
        task="reconstruction",
    )  # fmt: skip
    for block in ("diffusion", "multi_parameter", "quality_matching"):
        d["training"].pop(block, None)
    d["model"] = {
        "model_type": "classical_recon", "in_channels": 2 * coils, "out_channels": 2,
        "model_domain": "kspace",
        "model_kwargs": {"method": method, "solver_params": params},
    }  # fmt: skip
    d["losses"] = {"image_losses": [{"name": "l1", "weight": 1.0}],
                   "reconstruction": {"warmup_iterations": 0},
                   "policy": {"output_domain": "image"}}  # fmt: skip
    for block in ("ema", "adapters", "undersampling"):
        d.pop(block, None)
    # A default DC layer would hand the solver an image for k-space.
    d["physics"] = {"data_consistency": {"enabled": False}}
    d["validation"]["scoring"] = {"domain": "image", "output_transform": "sense_magnitude"}
    return d


def _noise_weights(scans: list[Any]) -> list[float]:
    """Per scan, the Tikhonov weight of a prior as strong as the image: ``2 s^2 N / |y|^2``.

    ``s`` is the noise per component the twin scanned with, ``N`` the pixels and ``y`` the measured
    k-space; with unit maps and an orthonormal FFT, ``|y|^2 / N`` is the mean signal power. It reads
    no target.
    """
    ratios = [
        2 * scan.noise_std.float().square().mean() * scan.measured[0].numel()
        / scan.measured.abs().square().sum()
        for scan in scans
    ]  # fmt: skip
    return torch.stack(ratios).cpu().tolist()


def _unit_norm(coils: Any) -> Any:
    """The maps a sense-combining network's pass solves and scores with."""
    batch = with_unit_norm_maps({"sensitivity_complex": coils[None]})
    return batch["sensitivity_complex"][0]


def _classical(
    spec: StressSpecSchema, weights: list[float]
) -> dict[str, tuple[str, dict[str, Any], dict[str, Any]]]:
    """``{row: (method, solver_params, record)}`` of a condition's solver passes."""
    found: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
        "zero_filled": ("zero_filled", {}, {})
    }
    if spec.sense_iterations:
        weight = statistics.median(weights)
        record = {
            "rule": SENSE_RULE, "mu": weight, "mu_range": [min(weights), max(weights)],
            "iterations": spec.sense_iterations, "scans": len(weights),
        }  # fmt: skip
        params = {"max_iter": spec.sense_iterations, "mu": weight, "lambda_scale": "absolute"}
        found["sense"] = ("cg_sense", params, record)
        if spec.sense_unregularised:
            plain = {"max_iter": spec.sense_iterations, "mu": 0.0}
            found["sense_unregularised"] = ("cg_sense", plain, {})
    return found


def _settings(artifact: dict[str, Any], declared: dict[str, Any], out: Path) -> Any:
    """Validated settings of ``declared``, beside the YAML that states them."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "condition.yaml").write_text(yaml.safe_dump(declared, sort_keys=False))
    rebuilt = out / "declared_config.json"
    # The arm's data root is that of its training files, which a simulated condition does not read.
    kept = {k: v for k, v in artifact.items() if k != DATA_ROOT_KEY}
    rebuilt.write_text(json.dumps({**kept, DECLARED_KEY: declared}))
    return settings_from_resolved_config(rebuilt)


def _score(settings: Any, checkpoint: Path | None, device: str | None, out: Path) -> dict:
    """``{metric: {case: value}}`` of one test pass; raises unless it succeeded."""
    ExecutionLedger.begin_run(source=str(out / "condition.yaml"))  # one ledger per pass
    plan = SeedPlan.from_settings(settings)
    initialize_accelerator(
        device or getattr(settings.training, "device", None),
        plan,
        pipeline="stress-test",
        enable_cudnn=resolved_enable_cudnn(settings),
        **resolved_fp32_precision(settings),
    )
    result = run_training_pipeline(
        settings,
        device=device,
        resume_path=None if checkpoint is None else str(checkpoint),
        validate_only=True,
    )
    if result.get("success") is not True:
        raise RuntimeError(f"stress-test: the pass in {out} failed: {result.get('error')}")
    found = list(out.rglob(FINAL_EVAL_JSON))
    if len(found) != 1:
        raise RuntimeError(f"stress-test: expected one {FINAL_EVAL_JSON} under {out}, got {found}")
    return json.loads(found[0].read_text())


def run_stress_test(
    checkpoint: Path,
    spec_path: Path,
    output: Path,
    *,
    axes: list[str] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Score ``checkpoint`` under every condition of ``spec_path`` and write the report."""
    spec = load_spec(spec_path)
    conditions = conditions_of(spec, axes)
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    source = regrade_artifact(checkpoint)
    artifact = json.loads(source.read_text())
    arm = settings_from_resolved_config(source)
    trained = trained_on(arm)
    declared = artifact[DECLARED_KEY]
    measured, measured_sha = None, None
    if spec.measured_scan is not None:
        source_of_settings = Path(spec.measured_scan).resolve()
        measured = TrainingSettings.from_yaml(source_of_settings)
        measured_sha = hashlib.sha256(source_of_settings.read_bytes()).hexdigest()

    # Every condition is built before the first is scored: a refusal costs no GPU time.
    planned = []
    for condition in conditions:
        out = output / "runs" / condition.name
        data = derived_block(arm, spec, condition.change, measured)
        model = _settings(artifact, _edited(declared, data, spec, out / "model"), out / "model")
        planned.append((condition, data, model, out))

    scores, meta = {}, {}
    for condition, data, settings, out in planned:
        start = time.monotonic()
        records: dict[str, Any] = {}
        # The solver passes score the scans the model pass simulated.
        with shared_scans() as scans:
            row = {"model": _score(settings, checkpoint, device, out / "model")}
            model_s = time.monotonic() - start
            # One coil has no k-space route, so no solver passes.
            solvers = {}
            twin = settings.data.scanner_twin
            if twin.item == "scan" and twin.n_coils >= 2:
                solvers = _classical(
                    spec, _noise_weights(scans.acquisitions()) if spec.sense_iterations else []
                )
                if takes_sense_combined_input(arm):
                    scans.replace_coil_maps(_unit_norm)
            for name, (method, params, record) in solvers.items():
                edit = _classical_edit(_edited(declared, data, spec, out / name), method, params)
                row[name] = _score(_settings(artifact, edit, out / name), None, device, out / name)
                records |= {name: record} if record else {}
        scores[condition.name] = row
        meta[condition.name] = {
            "change": condition.change,
            **seen(trained, settings.data.scanner_twin),
            **records,
            "seconds_model": round(model_s, 1),
            "seconds_total": round(time.monotonic() - start, 1),
        }
        seconds = meta[condition.name]["seconds_total"]
        logger.info("[stress-test] %s: %.1f s", condition.name, seconds)

    provenance = {
        "simulated": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "trained_config": str(source),
        "measured_scan_sha256": measured_sha,
        "solver_maps": "unit norm" if takes_sense_combined_input(arm) else "as served",
        "model_type": arm.model.model_type,
        "trained_route": str(getattr(arm.data.dataset_type, "value", arm.data.dataset_type)),
        "trained_fields_t": sorted(trained["fields"]),
        "spec": spec.model_dump(mode="json"),
        "axes": axes or list(spec.axes),
        "conditions": meta,
        "scanners": {
            c.name: s.data.scanner_twin.scanners["stress"].model_dump(mode="json")
            for c, _, s, _ in planned
        },
        "protocols": {
            c.name: {k: v.model_dump(mode="json") for k, v in s.data.scanner_twin.protocols.items()}
            for c, _, s, _ in planned
        },
    }
    return write_stress_report(output, scores, provenance, reference=NOMINAL)
