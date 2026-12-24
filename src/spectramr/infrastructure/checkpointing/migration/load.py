"""Read a pre-1.0 checkpoint file as the dict its writer saved (the pre-1.0 converter only).

This module uses ``weights_only=False`` and ``pickle.loads``. That is acceptable here
and nowhere else: this is a one-shot tool that the user runs by hand on their own result
trees, over files that this repository's own pre-1.0 writers produced. The data-IO gate
(``tests/architecture/test_ssot_data_io.py``) exempts this one file by path.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import torch

SIDECAR = "checkpoint_best_ema.pt"


def torch_load(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=False)


def _service_safetensors(path: Path) -> dict[str, Any]:
    """The inverse of the deleted ``CheckpointService._save_safetensors``."""
    from safetensors import safe_open

    out: dict[str, Any] = {}
    optimizers: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []
    with safe_open(str(path), framework="pt") as handle:
        raw = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118
    for key, value in raw.items():
        if key.startswith("_pickle_"):
            out[key.removeprefix("_pickle_")] = pickle.loads(value.numpy().tobytes())
        elif key.startswith("_meta_") and key.endswith("_param_groups"):
            prefix = key.removeprefix("_meta_").removesuffix("_param_groups")
            # The deleted loader also read this older spelling as the main optimizer.
            prefix = "optimizer_state_dict" if prefix == "optimizer" else prefix
            optimizers.setdefault(prefix, {"state": {}})["param_groups"] = json.loads(
                value.numpy().tobytes()
            )
        elif key.startswith("_meta_"):
            out[key.removeprefix("_meta_")] = value.item()
        elif key.startswith(("optimizer_state_dict__state__", "extra_optimizer_states__")):
            prefix, rest = key.split("__state__", 1)
            pid, name = rest.split("__", 1)
            slot = optimizers.setdefault(prefix, {"state": {}})["state"]
            slot.setdefault(int(pid) if pid.isdigit() else pid, {})[name] = value
        elif key.startswith(("model_state_dict_", "ema_state_dict_")):
            container = "model_state_dict" if key.startswith("model_") else "ema_state_dict"
            out.setdefault(container, {})[key.removeprefix(f"{container}_")] = value
        else:
            unknown.append(key)
    for prefix, optimizer in optimizers.items():
        if prefix == "optimizer_state_dict":
            out["optimizer_state_dict"] = optimizer
        else:
            name = prefix.removeprefix("extra_optimizer_states__")
            out.setdefault("extra_optimizer_states", {})[name] = optimizer
    if unknown:
        out["_unparsed_safetensors_keys"] = sorted(unknown)
    return out


def load_legacy(path: Path) -> dict[str, Any]:
    return _service_safetensors(path) if path.suffix == ".safetensors" else torch_load(path)


def manifest_entry(run_dir: Path, name: str) -> dict[str, Any]:
    path = run_dir / "checkpoints" / "manifest.json"
    return json.loads(path.read_text()).get(name, {}) if path.is_file() else {}
