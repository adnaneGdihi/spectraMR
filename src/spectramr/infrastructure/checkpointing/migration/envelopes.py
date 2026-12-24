"""Pre-1.0 checkpoint envelopes as schema-1 RunState parts (the pre-1.0 converter only).

Three envelopes existed:
- the director's (``generator``, ``optimizer_g``, ``ema_state``, ...);
- the service's (``model_state_dict``, ...; its safetensors files flattened tensors to
  ``<key>_<name>``, pickled the rest into ``_pickle_*`` byte tensors and dropped every
  string, so a safetensors file's metric name survives only in ``manifest.json``);
- DeepSpeed's consolidated best, a bare 16-bit state dict whose position lives in the
  EMA sidecar or the best tag's client state.

Reading the files is ``migration.load``'s job; this module only maps their keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from spectramr.core.module_utils import strip_wrapper_prefixes
from spectramr.infrastructure.checkpointing.migration.load import (
    SIDECAR,
    load_legacy,
    manifest_entry,
    torch_load,
)
from spectramr.infrastructure.optimization.ema import ModelEma

#: Each RunState model key, and the envelope keys of its optimizer and scheduler.
_DIRECTOR_KEYS = {
    "generator": ("optimizer_g", "scheduler_g"),
    "discriminator": ("optimizer_d", "scheduler_d"),
}
_SERVICE_KEYS = {
    "generator": ("optimizer_state_dict", "scheduler_state_dict"),
    "discriminator": (
        "extra_optimizer_states.discriminator",
        "extra_scheduler_states.discriminator",
    ),
}
_MAPPED = {
    "director": frozenset(
        [
            "epoch",
            "global_step",
            "generator",
            "discriminator",
            "optimizer_g",
            "optimizer_d",
            "scheduler_g",
            "scheduler_d",
            "scaler_state",
            "ema_state",
            "strategy_state",
            "early_stopping_state",
            "rng_state",
            "topology",
            "best_metric_name",
            "best_metric_value",
        ]
    ),
    "service": frozenset(
        [
            "epoch",
            "step",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "ema_state_dict",
            "rng_state",
            "strategy_state",
            "metric_name",
            "metric_value",
            "extra_optimizer_states",
            "extra_scheduler_states",
        ]
    ),
}
#: Keys known to restate something mapped elsewhere (the position, the last losses), and
#: so safe to lose. Anything else without a part refuses the run rather than vanish.
_DROPPABLE = {
    "director": frozenset({"metrics", "counter_state", "is_best"}),
    "service": frozenset({"loss", "transform_signature", "counter_state"}),
}


def envelope_kind(payload: Any) -> str:
    """``director``, ``service`` or ``consolidated``; anything else raises."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"a pre-1.0 checkpoint is a mapping, not {type(payload).__name__}")
    if "generator" in payload and "global_step" in payload:
        return "director"
    if "model_state_dict" in payload:
        return "service"
    if payload and all(torch.is_tensor(v) for v in payload.values()):
        return "consolidated"
    raise ValueError(f"unrecognised pre-1.0 envelope; keys {sorted(payload)[:8]}")


def best_record(run_dir: Path) -> dict[str, Any] | None:
    """The early-stopping seed a pre-fix resume read from the best file (#2304)."""
    for name in ("checkpoint_best.pt", "checkpoint_best.pth", "checkpoint_best.safetensors"):
        path = run_dir / "checkpoints" / name
        if not path.is_file():
            continue
        payload = load_legacy(path)
        kind = envelope_kind(payload)
        if kind == "consolidated":
            extras = consolidated_extras(run_dir)
            metric = extras["best_metric"]
            return (
                None
                if metric is None
                else {
                    "monitor": metric["name"],
                    "best_value": metric["value"],
                    "best_iteration": int(extras["step"]),
                }
            )
        name_key, value_key, step_key = (
            ("best_metric_name", "best_metric_value", "global_step")
            if kind == "director"
            else ("metric_name", "metric_value", "step")
        )
        monitor = payload.get(name_key) or manifest_entry(run_dir, name).get("metric_name")
        if monitor and payload.get(value_key) is not None and payload.get(step_key) is not None:
            return {
                "monitor": monitor,
                "best_value": float(payload[value_key]),
                "best_iteration": int(payload[step_key]),
            }
    return None


def consolidated_extras(run_dir: Path) -> dict[str, Any]:
    """Position, best metric and EMA shadow for a DeepSpeed consolidated best file.

    The sidecar and the best tag's client state were written by one ``save_best``; if
    their steps disagree the sidecar is stale and folding it would mislabel the EMA.
    """
    ck = run_dir / "checkpoints"
    extras: dict[str, Any] = {"ema": None, "epoch": None, "step": None, "best_metric": None}
    for states in sorted(ck.glob("deepspeed/*/best/mp_rank_00_model_states.pt")):
        client = torch_load(states)
        extras.update(epoch=client.get("epoch"), step=client.get("global_step"))
        if client.get("best_metric_name") is not None:
            extras["best_metric"] = {
                "name": client["best_metric_name"],
                "value": float(client["best_metric_value"]),
            }
        break
    sidecar = ck / SIDECAR
    if sidecar.is_file():
        side = torch_load(sidecar)
        unknown = sorted(set(side) - {"generator", "epoch", "global_step", "metrics"})
        if unknown:
            raise ValueError(f"{SIDECAR} holds unrecognised key(s) {unknown}")
        extras["dropped"] = ["sidecar.metrics"] if "metrics" in side else []
        if extras["step"] is not None and side.get("global_step") != extras["step"]:
            raise ValueError(
                f"{sidecar} is for step {side.get('global_step')} but the best "
                f"tag is for step {extras['step']}; refusing to fold a stale EMA"
            )
        extras["ema"] = side["generator"]
        extras["epoch"] = side.get("epoch") if extras["epoch"] is None else extras["epoch"]
        extras["step"] = side.get("global_step") if extras["step"] is None else extras["step"]
    if extras["epoch"] is None or extras["step"] is None:
        raise ValueError(
            f"{ck}: the consolidated best file's position is in neither "
            f"{SIDECAR} nor a best tag's client state"
        )
    return extras


def ema_part(shadow: Mapping[str, Any] | None, fallback_count: int) -> tuple[dict | None, bool]:
    """The ``ema`` part, and whether its ``num_updates`` is ``fallback_count``.

    The sidecar and pre-#2172 shadows were saved without the counter, which the part
    requires; the flag lands in ``meta.conversion`` so the substitution is visible.
    """
    if not shadow:
        return None, False
    weights = dict(shadow)
    counter = weights.pop(ModelEma._NUM_UPDATES_KEY, None)
    count = int(counter) if counter is not None else int(fallback_count)
    return {"generator": strip_wrapper_prefixes(weights), "num_updates": count}, counter is None


def _get(payload: Mapping[str, Any], dotted: str) -> Any:
    head, _, tail = dotted.partition(".")
    value = payload.get(head)
    return (value or {}).get(tail) if tail else value


def _refuse_unknown(p: Mapping[str, Any], kind: str) -> None:
    unknown = sorted(set(p) - _MAPPED[kind] - _DROPPABLE[kind] - {"_unparsed_safetensors_keys"})
    for extra in ("extra_optimizer_states", "extra_scheduler_states"):
        unknown += [f"{extra}.{k}" for k in p.get(extra) or {} if k != "discriminator"]
    unknown += [f"safetensors:{k}" for k in p.get("_unparsed_safetensors_keys", [])]
    if unknown:
        raise ValueError(
            f"key(s) {unknown} map to no RunState part and are not known to be safe to "
            "drop; nothing was converted"
        )


def to_parts(
    payload: Mapping[str, Any],
    kind: str,
    *,
    seed_early_stopping: dict[str, Any] | None,
    consolidated: dict[str, Any] | None,
    engine_keys: frozenset[str] = frozenset(),
    ema_count: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """RunState parts (no meta) and what meta needs: epoch, step, topology, best, dropped.

    ``engine_keys`` are the models a DeepSpeed tag root holds: their optimizer and
    scheduler live in the tag, and the payload's copy (which holds DeepSpeed's
    LossScaler on a real run) is dropped (PF1).
    """
    p = payload
    if kind == "consolidated":
        parts: dict[str, Any] = {"models": {"generator": strip_wrapper_prefixes(dict(p))}}
        step = int(consolidated["step"])
        ema, assumed = ema_part(consolidated["ema"], step if ema_count is None else ema_count)
        if ema is not None:
            parts["ema"] = ema
        best = consolidated["best_metric"] or {"name": "unrecorded", "value": float("nan")}
        return parts, {
            "epoch": int(consolidated["epoch"]),
            "step": step,
            "topology": None,
            "best_metric": best,
            "dropped": list(consolidated.get("dropped", [])),
            "ema_count_assumed": assumed,
        }
    _refuse_unknown(p, kind)
    director = kind == "director"
    keys = _DIRECTOR_KEYS if director else _SERVICE_KEYS
    model_src = {
        "generator": "generator" if director else "model_state_dict",
        "discriminator": "discriminator" if director else None,
    }
    parts = {"models": {}}
    for key, src in model_src.items():
        if src and p.get(src):
            parts["models"][key] = strip_wrapper_prefixes(p[src])
    dropped: list[str] = []
    optim, sched = {}, {}
    for key, (opt_src, sched_src) in keys.items():
        for target, src in ((optim, opt_src), (sched, sched_src)):
            if (value := _get(p, src)) and key in engine_keys:
                dropped.append(src)
            elif value:
                target[key] = value
    for key, state in optim.items():
        if not isinstance(state, Mapping) or not {"state", "param_groups"} <= set(state):
            raise ValueError(f"the {key} optimizer state has no param_groups; it cannot load")
    parts["optim"] = optim
    if sched:
        parts["sched"] = sched
    for part, key in (
        ("scaler", "scaler_state"),
        ("rng", "rng_state"),
        ("strategy", "strategy_state"),
        ("early_stopping", "early_stopping_state"),
    ):
        if p.get(key):
            parts[part] = p[key]
    step = p.get("global_step" if director else "step")
    if step is None:
        step = (p.get("counter_state") or {}).get("current_step")
    if step is None:
        raise ValueError("the file records no step (global_step and counter_state are absent)")
    ema, assumed = ema_part(
        p.get("ema_state" if director else "ema_state_dict"),
        int(step) if ema_count is None else ema_count,
    )
    if ema is not None:
        parts["ema"] = ema
    if "early_stopping" not in parts and seed_early_stopping is not None:
        parts["early_stopping"] = dict(seed_early_stopping)
    name, value = (
        ("best_metric_name", "best_metric_value") if director else ("metric_name", "metric_value")
    )
    best = {"name": p[name], "value": float(p[value])} if p.get(name) is not None else None
    dropped += sorted(set(p) & _DROPPABLE[kind])
    return parts, {
        "epoch": int(p["epoch"]),
        "step": int(step),
        "topology": p.get("topology"),
        "best_metric": best,
        "dropped": dropped,
        "ema_count_assumed": assumed,
    }
