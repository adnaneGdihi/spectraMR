"""``compress_ptq`` and ``prune_static``: post-training compression as checkpoint operations.

The one owner of post-training compression (SPEC-LIFECYCLE-001 Q1/Q2/Q7). Both read the part the
parent released, write it as ``models["generator"]`` (the EMA shadow is dropped: it is superseded)
and keep scales and masks in ``ops``. Cost class: host-side once per run; calibration is two
forward passes over ``calibration_batches`` batches.
"""

from typing import Any, Literal

import torch

from spectramr.config.schemas.compression import CompressPTQOpConfig, PruneOpConfig
from spectramr.config.schemas.enums import CompressionQuantization, LifecycleStage
from spectramr.core.metrics.compression_metrics import model_storage_bytes
from spectramr.infrastructure.checkpoint_ops.compress_reports import (
    LayerRange,
    PruneReport,
    QuantApplied,
    QuantReport,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.runner_io import manifest_sha256
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.checkpointing.manifest import DECLARED_NONE
from spectramr.infrastructure.checkpointing.payload import RunState
from spectramr.infrastructure.checkpointing.release import released_part
from spectramr.models.quantization.calibrate import collect_ranges, require_normalized_input
from spectramr.models.quantization.export_spec import (
    build_quant_spec,
    normalization_hash,
    quant_spec_hash,
)
from spectramr.models.quantization.fake_quant import ops_entry_from
from spectramr.models.quantization.pruning import apply_masks, prune_masks, skipped_physics_layers

_RANGE_FIELDS = {"amax", "scale", "percentile", "clipped_fraction"}


def _one_source(name: str, ctx: OperationContext) -> RunState:
    if len(ctx.sources) != 1:
        raise ValueError(f"{name} takes one parent checkpoint, got {len(ctx.sources)}")
    return ctx.sources[0]


def _load_released(ctx: OperationContext) -> None:
    """Load the part the parent released into the one model (``ema`` when present and unconsolidated)."""
    source = ctx.sources[0]
    parts = ["generator", *(["ema"] if source.get("ema") else [])]
    part, _ = released_part(source["meta"], parts, use_ema_override=None)
    ctx.load_weights(0, part)


def _child(source: RunState, model: torch.nn.Module, ops: dict, export: dict | None) -> RunState:
    """The parent with the compressed generator, ``ops`` and the release stamped; no shadow."""
    manifest = source["meta"]["manifest"]
    lifecycle = {**manifest.get("lifecycle", {}), "released_part": "generator"}
    new_manifest = {**manifest, "lifecycle": lifecycle, **({"export": export} if export else {})}
    state = {k: v for k, v in source.items() if k != "ema"}
    state["models"] = {
        **source["models"],
        "generator": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    state["ops"] = {**source.get("ops", {}), **ops}
    state["meta"] = {**source["meta"], "manifest": new_manifest}
    return state  # type: ignore[return-value]


@register_checkpoint_op(
    "prune_static",
    stage=LifecycleStage.COMPRESS,
    config=PruneOpConfig,
    report=PruneReport,
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class PruneStatic:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Zero the declared fraction of Conv/Linear weights; physics modules are skipped.

        SPEC-LIFECYCLE-001 Q7. Masks (bool, True = pruned) go to ``ops["prune_static"]``.
        Host-side once per run, one pass over the weights.
        """
        source = _one_source("prune_static", ctx)
        pruning = ctx.config.pruning
        seed = source["meta"]["manifest"]["run"]["seed"]
        _load_released(ctx)
        model = ctx.model
        masks = prune_masks(
            pruning.method.value,
            model,
            pruning.amount,
            seed=seed if isinstance(seed, int) else None,
        )
        apply_masks(model, masks)
        per_layer = {n: float(m.float().mean()) for n, m in masks.items()}
        total = sum(m.numel() for m in masks.values())
        pruned = sum(int(m.sum()) for m in masks.values())
        report = PruneReport(
            declared=ctx.config.model_dump(mode="json"),
            applied={"method": pruning.method.value, "amount": pruning.amount, "seed": seed},
            weight_sparsity=pruned / total if total else 0.0,
            per_layer_sparsity=per_layer,
            skipped_physics=tuple(skipped_physics_layers(model)),
        )
        ops = {"prune_static": {"masks": {n: m.cpu() for n, m in masks.items()}}}
        return OperationResult(state=_child(source, model, ops, None), report=report)


def _input_domain(settings: Any) -> Literal["kspace", "image"]:
    training = getattr(settings, "training", None)
    return "image" if getattr(training, "input_domain", "kspace") == "image" else "kspace"


def _granularity(method: CompressionQuantization, layers: dict) -> dict[str, str]:
    act = "per_tensor" if method is CompressionQuantization.INT8_STATIC else "none"
    wt = "per_tensor" if method is CompressionQuantization.INT8_WEIGHT else "per_channel"
    return {n: f"weight {wt} (axis {r.weight_axis}), activation {act}" for n, r in layers.items()}


@register_checkpoint_op(
    "compress_ptq",
    stage=LifecycleStage.COMPRESS,
    config=CompressPTQOpConfig,
    report=QuantReport,
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class CompressPtq:
    max_sources = 1

    @staticmethod
    def loaders_for(config: CompressPTQOpConfig) -> tuple[str, ...]:
        """Only the static method reads calibration data; ``int8_weight`` declares none."""
        static = config.quantization.method is CompressionQuantization.INT8_STATIC
        return ("calibration",) if static else ()

    def run(self, ctx: OperationContext) -> OperationResult:
        """Calibrate and describe INT8; ``models`` stay fp32, scales go to ``ops["compress_ptq"]``.

        SPEC-LIFECYCLE-001 Q1. Refuses a parent without the I1 normalization record. Physics
        modules stay unquantized and are listed. Two forward passes per calibration batch on
        device and one host read at the end (``collect_ranges``).
        """
        source = _one_source("compress_ptq", ctx)
        manifest = source["meta"]["manifest"]
        domain = _input_domain(ctx.settings)
        require_normalized_input(manifest["data"].get("normalization"), input_domain=domain)
        q, precision = ctx.config.quantization, ctx.config.precision
        _load_released(ctx)
        model = ctx.model
        norm_hash = normalization_hash(manifest["data"]["normalization"])
        spec = build_quant_spec(
            model, q.method.value, pinned_dtype=precision.pinned_dtype, normalization=norm_hash
        )
        static = q.method is CompressionQuantization.INT8_STATIC
        table, calib_sha, ops_entry = None, DECLARED_NONE, None
        if static:
            calib_sha = manifest_sha256("calibration", ctx.settings)
            table = collect_ranges(
                model,
                ctx.loaders["calibration"],
                spec.layers,
                q.calibration_batches,
                calibrator=q.activation_calibrator,
                percentile=q.activation_percentile,
            )
            spec = spec.model_copy(update={"calibration_manifest_sha": calib_sha})
        ops_entry = ops_entry_from(model, spec.layers, table, per_tensor=not static)
        if table is not None:
            ops_entry["histograms"] = {n: torch.tensor(r.histogram) for n, r in table.rows.items()}
            ops_entry["bin_edges"] = {n: torch.tensor(r.bin_edges) for n, r in table.rows.items()}
        export = {
            "precision": "int8",
            "quant_spec_hash": quant_spec_hash(spec),
            "quant_method": q.method.value,
            "pinned_scopes": list(spec.pinned_scopes),
            "pinned_dtype": precision.pinned_dtype,
            "normalization_hash": norm_hash,
            "calibration_manifest_sha": calib_sha,
        }
        report = QuantReport(
            declared=ctx.config.model_dump(mode="json"),
            applied=QuantApplied(
                granularity_table=_granularity(q.method, spec.layers),
                quantized_layers=tuple(spec.layers),
                unquantized_layers=dict(spec.unquantized),
                pinned_scopes=spec.pinned_scopes,
            ),
            per_layer=tuple(
                LayerRange(layer=n, **r.model_dump(include=_RANGE_FIELDS))
                for n, r in (table.rows.items() if table else ())
            ),
            model_size_mb_fp32=model_storage_bytes(model, weight_bits=32) / 2**20,
            model_size_mb=model_storage_bytes(model, weight_bits=8) / 2**20,
            calibration_manifest_sha=calib_sha,
            calibration_batches_used=table.batches_used if table else 0,
        )
        return OperationResult(
            state=_child(source, model, {"compress_ptq": ops_entry}, export), report=report
        )
