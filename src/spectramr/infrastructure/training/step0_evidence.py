"""Evidence the step-0 trace derives from metadata: output description, loss-term verdicts.

Split from ``step0_trace.py`` (the recorder and its wiring). Reads class names, dtype,
shape and autograd-graph structure only; never a tensor value.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator, Mapping
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.step0_probe import LossTermObservation, LossTermSink
from spectramr.models.losses.weights import STATIC_ZERO_CAUSES
from spectramr.models.registry import get_model_capabilities
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

logger = logging.getLogger(__name__)

_MAX_OUTPUT_LEAVES = 8
_SPATIAL_RANK_BASIS = "ndim - 2 of the first tensor output, assuming [B, C, *spatial]"
#: Reported keys that are sums of other terms, not terms; they are never listed.
_TOTAL_KEYS = frozenset({"g_total_loss", "d_total_loss", "total_loss", "loss"})
_NOISE_SUFFIXES = ("_nonfinite_substitutions",)
_FSDP2_UNMAPPED = "FSDP2: unsharded leaves not mapped"


def qualname(obj: Any) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def class_names(container: Any) -> dict[str, str]:
    if not isinstance(container, Mapping):
        return {}
    return {str(k): qualname(v) for k, v in container.items() if v is not None}


def model_classes(models: Mapping[str, Any]) -> dict[str, dict[str, str | None]]:
    out: dict[str, dict[str, str | None]] = {}
    for name, model in models.items():
        inner = unwrap_model(model)
        wrapper = None if inner is model else qualname(model)
        out[str(name)] = {"class": qualname(inner), "wrapper": wrapper}
    return out


def param_owner(models: Mapping[str, Any]) -> dict[int, str]:
    """``id(param) -> model name`` over each wrapper's and inner module's ``parameters()``."""
    owner: dict[int, str] = {}
    for name, model in models.items():
        for module in (model, unwrap_model(model)):
            parameters = getattr(module, "parameters", None)
            for p in parameters() if callable(parameters) else ():
                owner.setdefault(id(p), str(name))
    return owner


def fsdp2_unsharded_owner(models: Mapping[str, Any]) -> tuple[dict[int, str], list[str]]:
    """``id -> model name`` for FSDP2's unsharded parameters, which autograd accumulates into.

    ``fully_shard`` leaves sharded DTensors in ``parameters()``, but the forward runs on
    each ``FSDPParam``'s ``_unsharded_param``, created at the first all-gather. Torch has
    no public accessor for it, so this reads the private state and, where that is
    missing, says so instead of guessing. Call after the forward.
    """
    owner: dict[int, str] = {}
    notes: list[str] = []
    for name, model in models.items():
        modules = getattr(model, "modules", None)
        for module in modules() if callable(modules) else ():
            get_state = getattr(module, "_get_fsdp_state", None)
            if not callable(get_state):
                continue
            try:
                group = get_state()._fsdp_param_group
                for fsdp_param in () if group is None else group.fsdp_params:
                    owner.setdefault(id(fsdp_param._unsharded_param), str(name))
            except AttributeError:
                if _FSDP2_UNMAPPED not in notes:
                    notes.append(_FSDP2_UNMAPPED)
    return owner, notes


def _leaves(output: Any, path: str = "") -> Iterator[tuple[str, str, Any]]:
    if isinstance(output, torch.Tensor):
        yield "tensor", path or "output", output
    elif isinstance(output, Mapping):
        for key, value in output.items():
            yield from _leaves(value, f"{path}[{key!r}]")
    elif isinstance(output, list | tuple):
        for i, value in enumerate(output):
            yield from _leaves(value, f"{path}[{i}]")
    elif dataclasses.is_dataclass(output) and not isinstance(output, type):
        for f in dataclasses.fields(output):
            yield from _leaves(getattr(output, f.name), f"{path}.{f.name}")
    elif output is not None and not isinstance(output, str | int | float | bool):
        yield "unrecognised", path or "output", qualname(output)


def describe_output(output: Any, *, grad_enabled: bool) -> dict[str, Any]:
    """Dtype, complexity and shape of each tensor leaf, and what that metadata proves."""
    tensors: list[dict[str, Any]] = []
    unrecognised: list[str] = []
    for kind, path, leaf in _leaves(output):
        if kind == "unrecognised":
            unrecognised.append(f"{path}: {leaf}")
        elif len(tensors) < _MAX_OUTPUT_LEAVES:
            tensors.append(
                {
                    "path": path,
                    "dtype": str(leaf.dtype),
                    "is_complex": bool(leaf.is_complex()),
                    "shape": [int(s) for s in leaf.shape],
                }
            )
    record: dict[str, Any] = {"grad_enabled": grad_enabled, "unrecognised": unrecognised}
    if not tensors:
        reason = f"no tensor found in {qualname(output)}"
        return {**record, "status": "unverified", "reason": reason}
    ndim = len(tensors[0]["shape"])
    return {
        **record,
        "status": "observed",
        "tensors": tensors,
        # Metadata proves complex-vs-real only; interleaving is the declared side's claim.
        "observed_domain": "complex" if tensors[0]["is_complex"] else "real",
        "spatial_rank": ndim - 2 if ndim >= 3 else None,
        "spatial_rank_basis": _SPATIAL_RANK_BASIS,
    }


def declared_values(strategy: Any, config: Any) -> dict[str, Any]:
    """The YAML/registry side recorded beside the observation; a failed lookup is recorded."""
    lookups = {
        "paradigm": lambda: type(strategy).resolve_paradigm(config),
        "model_type": lambda: config.model.model_type,
        "spatial_rank": lambda: resolve_model_spatial_dims(config.model),
        "model_capabilities": lambda: _capabilities(config.model.model_type),
    }
    out: dict[str, Any] = {}
    for key, lookup in lookups.items():
        try:
            out[key] = lookup()
        except Exception as exc:  # observe-only: the audit owns the raise
            logger.error("[step0] declared %s could not be resolved: %s", key, exc)
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _capabilities(model_type: str) -> dict[str, Any] | None:
    caps = get_model_capabilities(model_type)
    fields = ("output_domain", "expects_real_imag_interleaved", "accepts_complex", "spatial_dims")
    return None if caps is None else {f: getattr(caps, f) for f in fields}


def _verdict(
    live: list[LossTermObservation],
    causes: list[str],
    reached: set[str],
    gen: bool,
    notes: list[str],
) -> tuple[str, str | None]:
    if not live:
        return "unverified", "stacked only under no_grad"
    if not all(o.connected for o in live):
        return "fail", "detached from the autograd graph"
    static = [c for c in causes if c in STATIC_ZERO_CAUSES]
    if static:
        return "fail", f"zero weight: {static}"
    if causes:
        return "unverified", f"zero weight at this iteration: {causes}"
    if not gen:
        return "unverified", "generator parameters not identifiable"
    if "generator" in reached:
        return "pass", None
    if reached:
        return "unverified", f"reaches {sorted(reached)}, not the generator"
    return "unverified", "; ".join(["reaches no built model's parameters", *notes])


def loss_terms(sink: LossTermSink, reported: list[str], gen: bool) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[LossTermObservation]] = {}
    for obs in sink.observations:
        grouped.setdefault(obs.name, []).append(obs)
    terms: dict[str, dict[str, Any]] = {}
    for name, group in grouped.items():
        # A logging-only stack under no_grad says nothing about the training objective.
        live = [o for o in group if o.grad_enabled]
        reached = {m for o in live for m in (o.reaches or ())}
        causes = sorted({o.zero_cause for o in live if o.zero_cause})
        status, reason = _verdict(live, causes, reached, gen, sink.notes)
        terms[name] = {
            "status": status,
            "reason": reason,
            "calls": len(group),
            "grad_calls": len(live),
            "weights": sorted({o.weight for o in live}),
            "zero_causes": causes,
            "reaches": sorted(reached),
        }
    for key in reported:
        if key not in terms and key not in _TOTAL_KEYS and not key.endswith(_NOISE_SUFFIXES):
            terms[key] = {"status": "unverified", "reason": "not summed by _stack_components"}
    return terms
