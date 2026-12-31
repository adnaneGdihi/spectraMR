"""Settings of a ``solver_items`` arm with solvers around the probe network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from spectramr_io import solvers

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.physics.solver_positions import Position
from spectramr.models.generators.classical_recon import ClassicalRecon
from spectramr.models.generators.classical_recon_items import main_output
from spectramr.models.generators.classical_recon_outputs import returns_maps
from spectramr.models.generators.classical_recon_volumes import MEAN_FREE_MAPS
from tests.unit.data import _solver_items as items
from tests.unit.infrastructure.solver_seats import _cases, _net

BEHIND = (Position.IMAGE_STEP, Position.OUTPUT_FIT)


def _torch(value: Any) -> torch.Tensor:
    value = np.array(value)
    return torch.from_numpy(value).to(torch.complex64 if np.iscomplexobj(value) else torch.float32)


def alone(name: str, item: dict[str, Any], params: dict[str, Any]) -> dict[str, torch.Tensor]:
    """What the method returns for the item without any network."""
    seed = {"seed": 0} if solvers.solver_meta(name)["draws"] else {}
    model = ClassicalRecon(
        1, 1, method=name, solver_params=params | seed, solver_items={"score": []}
    )
    arrays = {k: _torch(v[0]) for k, v in item["arrays"].items()}
    return model(_torch(item["data"]), solver_arrays=arrays, image_shape=item.get("image_shape"))


def referenced(name: str, position: Position) -> tuple[dict[str, Any], list[str], int]:
    """``(item, score, channels)``: the references are the method's own answers, so a network at the
    identity scores 0 where the seat hands over what the method returns."""
    meta, item = solvers.solver_meta(name), _cases.item_of(name)
    outputs = alone(name, item, _cases.parameters_of(name) | item.get("parameters", {}))
    units = {output: unit for output, _, unit in meta["outputs"]}
    if position in BEHIND:
        first = _scored(meta, outputs)
        value = np.asarray(item["data"])
        references = {
            "network": (value, item["unit"], "network"),
            first: (outputs[first].numpy(), _unit(units[first], item), first),
        }
    elif returns_maps(meta):
        first = _scored(meta, outputs)
        value = outputs[first].numpy()
        references = {first: (value, _unit(units[first], item), first)}
    else:
        value = _image(meta, position, item, outputs)
        references = {"image": (value, item["unit"], "network")}
    return item | {"references": references}, list(references), 2 if np.iscomplexobj(value) else 1


def _image(meta: Any, position: Position, item: Any, outputs: Any) -> np.ndarray:
    if position is Position.COIL_MAPS:
        from spectramr.infrastructure.physics.fft_ops import ifft2c
        from spectramr.models.generators.classical_recon_outputs import combine_coils

        kspace = outputs.get("kspace", _torch(item["data"]))
        return combine_coils(ifft2c(kspace), outputs["maps"]).numpy()
    return outputs[main_output(meta)].numpy()


def _scored(meta: Any, outputs: Any) -> str:
    """The first output that is a map."""
    return next(o for o, _, _ in meta["outputs"] if outputs[o].ndim > 1 and o != "valid")


def _unit(unit: str, item: Any) -> str:
    if unit == "as_input":
        return item["unit"]
    if unit.startswith("as_") and unit[3:] in item["arrays"]:  # else a parameter's own unit
        stated = item["arrays"][unit[3:]][1]
        return stated if isinstance(stated, str) else "ms"
    return "" if unit == "arbitrary" else unit


def arm(root: Path, item: Any, score: list[str], channels: int, seats: Any, **blocks: Any) -> Any:
    """``TrainingSettings`` of the probe network on ``item``."""
    raw = yaml.safe_load(Path(items.ARM).read_text())
    raw["model"] = {
        "model_type": _net.NAME,
        "in_channels": channels,
        "out_channels": channels,
    }
    raw["physics"] = {"solvers": seats}
    raw["workflow"] = None
    raw["training"] |= {"device": "cpu", "output_dir": str(root / "out"), "max_iterations": 2}
    raw["data"]["staging"] = {"mode": "off"}
    raw["data"]["split"]["validation_fraction"] = 0.5
    free = {n: "constant" for n in score if item["references"][n][2] in MEAN_FREE_MAPS}
    raw["data"]["solver_items"] = {"score": score, "up_to": free}
    raw["data"]["source"] = {
        "root": str(root / "in"),
        "index_path": str(items.write(root / "in", item, count=2)),
    }
    raw["losses"] = {
        "image_losses": [{"name": "l1", "weight": 1.0}],
        "reconstruction": {"warmup_iterations": 0},
        "policy": {"output_domain": "image"},
    }
    raw["optimization"]["optimizer"] = {"type": "adamw", "learning_rate": 1e-3}
    for block, update in blocks.items():
        raw[block] = raw.get(block, {}) | update
    path = root / "arm.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in raw.items() if v is not None}))
    return TrainingSettings.from_yaml(str(path))


def seat_of(name: str, position: Position) -> dict[str, Any]:
    """The block naming ``name`` at ``position``."""
    seat: dict[str, Any] = {"method": name, "params": _cases.parameters_of(name)}
    return {position.value: seat | ({"report_only": True} if position in BEHIND else {})}


def slot_of(name: str, learnable: bool = False) -> dict[str, Any]:
    """The block naming ``name`` inside the network."""
    params = _cases.parameters_of(name)
    params.pop("mu", None)
    seat: dict[str, Any] = {"method": name, "params": params}
    if "mu" in solvers.solver_meta(name)["parameters"]:
        seat["mu"] = {"init": 0.05, "learnable": learnable}
    return {"data_consistency": seat}
