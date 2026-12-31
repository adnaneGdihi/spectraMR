"""Small ``solver_items`` items on disk, one kind per shape of method: every value SIMULATED."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.index.solver_items_index import write_manifest
from spectramr.data.index.solver_items_record import write_item
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.nufft import dispatch as nufft
from tests.unit.data._noncartesian_slice import SIZE, slice_arrays
from tests.unit.data._solver_map_items import MAP_CASES

ARM = "experiments/inprogress/reconstruction/dti_wls_simulated.yaml"
PLANE = (8, 6)


def dti() -> dict[str, Any]:
    """Prolate tensors along the row axis, whose diffusivity grows with the column."""
    g = np.concatenate([np.zeros((1, 3)), np.eye(3), np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]) / math.sqrt(2)])  # fmt: skip
    b = np.array([0.0, *[1000.0] * 6])
    scale = 1 + np.arange(PLANE[1]) / 10 + np.zeros(PLANE)
    values = np.array([1.7e-3, 0.3e-3, 0.3e-3])
    signal = np.exp(-b[:, None, None] * ((g**2) @ values)[:, None, None] * scale)
    return {
        "data": 100 * signal,
        "axes": ["diffusion_encoding", "row", "column"],
        "arrays": {"b_values": (b, "s/mm^2"), "directions": (g, "")},
        "references": {"md": (values.mean() * scale, "mm^2/s")},
    }


def tofts() -> dict[str, Any]:
    """The curve of the extended Tofts model for a Ktrans that differs in every voxel."""
    time = np.arange(120) * 2.0
    aif = np.where(time > 10, 5 * np.exp(-(time - 10) / 80), 0.0)
    ktrans = (1 + np.arange(math.prod(PLANE)).reshape(PLANE) / 40) * 2e-3
    kep = ktrans / 0.3
    kernel = np.exp(-kep * time[:, None, None])
    curve = np.stack([np.tensordot(aif[: i + 1], kernel[i::-1], 1) * 2.0 for i in range(len(time))])
    return {
        "data": ktrans * curve + 0.05 * aif[:, None, None],
        "holds": "signed",
        "unit": "mM",
        "axes": ["temporal", "row", "column"],
        "arrays": {"time": (time, "s"), "aif": (aif, "mM")},
        "references": {"ktrans": (ktrans, "1/s")},
    }


def _brain() -> tuple[np.ndarray, np.ndarray]:
    arrays = slice_arrays()
    return arrays["reference"].numpy(), arrays["coil_maps"].numpy()


def sense(maps: bool = True) -> dict[str, Any]:
    """Every second line and the centre of four coils' k-space."""
    image, coils = _brain()
    kspace = fft2c(torch.from_numpy(coils * image)).numpy()
    mask = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask[::2] = mask[SIZE // 2 - 6 : SIZE // 2 + 6] = 1
    return {
        "data": kspace * mask,
        "domain": "kspace",
        "holds": "complex",
        "axes": ["coil", "row", "column"],
        "arrays": {"mask": (mask, "")} | ({"maps": (coils, "")} if maps else {}),
        "references": {"image": (image, "a.u.")},
    }


def coils() -> dict[str, Any]:
    """The same k-space for a method that fills it, with the coils' root sum of squares."""
    item = sense(maps=False)
    image, maps = _brain()
    rss = np.sqrt((np.abs(maps * image) ** 2).sum(0))
    return item | {"references": {"rss": (rss, "a.u.", "combined_image")}}


def radial() -> dict[str, Any]:
    """Samples on a trajectory."""
    arrays = slice_arrays()
    return {
        "data": arrays["samples"].numpy(),
        "domain": "kspace",
        "holds": "complex",
        "axes": ["coil", "sample"],
        "arrays": {
            "maps": (arrays["coil_maps"].numpy(), ""),
            "trajectory": (arrays["trajectory_rad_per_voxel"].numpy(), "rad/voxel"),
        },
        "references": {"image": (arrays["reference"].numpy(), "a.u.")},
    }


def multi_slice() -> dict[str, Any]:
    """Two slices added up, the second half a field of view away: the maps gain a slice axis."""
    image, coils = _brain()
    images, maps = np.stack([image, image[::-1]]), np.stack([coils, coils[::-1]])
    kspace = fft2c(torch.from_numpy(maps * images[:, None])).numpy()
    shifts = np.array([0.0, 0.5])
    ramp = np.exp(-2j * np.pi * shifts[:, None] * (np.arange(SIZE) - SIZE // 2))
    return {
        "data": (kspace * ramp[:, None, None]).sum(0),
        "domain": "kspace",
        "holds": "complex",
        "axes": ["coil", "row", "column"],
        "arrays": {
            "mask": (np.ones((SIZE, SIZE)), ""),
            "maps": (maps, ""),
            "shifts": (shifts, ""),
        },
        "references": {"image": (images, "a.u.")},
    }


def radial_frames() -> dict[str, Any]:
    """Three frames, each on its own trajectory: a coupled axis off the grid."""
    item = radial()
    trajectory = item["arrays"]["trajectory"][0]
    turns = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in (0, 0.02, 0.04)]
    trajectories = np.stack([turn @ trajectory for turn in turns]).astype(np.float32)
    image, coils = _brain()
    data = [
        nufft.forward("native", torch.from_numpy(coils * image)[None], torch.from_numpy(k))[0]
        for k in trajectories
    ]
    return item | {
        "data": torch.stack(data).numpy(),
        "axes": ["frame", "coil", "sample"],
        "arrays": item["arrays"] | {"trajectory": (trajectories, "rad/voxel")},
        "references": {"image": (np.stack([image] * 3), "a.u.")},
    }


def spectrum() -> dict[str, Any]:
    """Two damped lines: the output is a list, not a map."""
    t = np.arange(256) * 1e-3
    lines = [(2.0, 40.0, 8.0), (1.0, -75.0, 5.0)]
    fid = np.sum([a * np.exp((2j * np.pi * f - np.pi * w) * t) for a, f, w in lines], axis=0)
    return {
        "data": fid[None, None],
        "domain": "kspace",
        "holds": "complex",
        "axes": ["coil", "row", "column"],
        "references": {"signal": (fid[None, None], "a.u.")},
        "parameters": {"dt": 1e-3},
    }


#: method, its parameters, its item, the bound of the primary NMSE on data made by its own model.
CASES = {
    "dti_wls": ({}, dti, 1e-6),
    "tofts_linear": ({}, tofts, 1e-2),
    "cg_sense": ({"mu": 1e-5}, sense, 1e-2),
    "grappa": ({}, coils, 5e-2),
    "cg_sense_nufft": ({"mu": 1e-4}, radial, 5e-2),
    "sms_sense": ({"mu": 1e-5}, multi_slice, 1e-2),
    "grasp": ({"lam": 1e-4}, radial_frames, 5e-2),
    "hsvd": ({"dt": 1e-3, "rank": 2}, spectrum, 1e-6),
    **MAP_CASES,
}


def write(root: Path, item: dict[str, Any], count: int = 1) -> Path:
    """``count`` copies of ``item`` for as many subjects under ``root``; returns the manifest."""
    defaults = {"domain": "image", "unit": "a.u.", "holds": "magnitude", "simulated": True}
    given: dict[str, Any] = {**defaults, **item}
    written = []
    for i in range(count):
        keywords = {k: v for k, v in given.items() if k != "data"}
        keywords.setdefault("arrays", {})
        path = write_item(root / f"s{i}", f"item{i}", given["data"], **keywords)
        written.append((path, f"subject{i}", "a"))
    return write_manifest(root, written, root / "manifest.json")


def settings(root: Path, method: str, item: dict[str, Any], params=None, **blocks) -> Any:
    """The settings of the shipped arm with ``method`` on ``item``; ``blocks`` update its blocks."""
    arm = yaml.safe_load(Path(ARM).read_text())
    arm["model"]["model_kwargs"] = {"method": method, "solver_params": params or {}}
    arm["training"] |= {"device": "cpu", "output_dir": str(root / "out")}
    arm["data"]["staging"] = {"mode": "off"}
    arm["data"]["solver_items"] = {"score": list(item["references"])[:1]}
    arm["data"]["source"] = {
        "root": str(root / "in"),
        "index_path": str(write(root / "in", item, count=2)),
    }
    for block, update in blocks.items():
        arm[block] |= update
    path = root / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return TrainingSettings.from_yaml(str(path))


def validation_pass(given: Any, device: str = "cpu") -> tuple[dict[str, Any], Any]:
    """``(metrics, generator)`` of the validation the CLI runs for ``--validate-only``."""
    from spectramr.pipelines.training.validation.run import _run_validation
    from tests.unit.infrastructure.training.strategies.test_phase_contrast_recon_strategy import (
        _environment,
    )

    env, strategy = _environment(given, device)
    pipeline = SimpleNamespace(
        config=given,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    metrics = _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)
    return metrics, env.generator
