"""One small ``solver_items`` item for every method of the library, made from what its row says it reads.

The values are SIMULATED and only have to be solvable: a seat is held to the library called directly on
the same arrays, so a case needs no truth. A method the library gains runs without a line here when its
arrays are among those below; one that reads an array nobody taught this file fails by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from spectramr_io import solvers

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from tests.unit.data import _solver_items as items
from tests.unit.data._noncartesian_slice import SIZE, slice_arrays
from tests.unit.infrastructure.solver_seats import _series

__all__ = ["REQUIRED", "item_of", "parameters_of"]

FRAMES = 4
_UNITS = {"trajectory": "rad/voxel", "field_map": "Hz", "sample_times": "s", "te": "ms", "ti": "ms"}
_UNITS |= {"b_values": "s/mm^2", "flip_angle": "deg", "time": "s", "fat_frequency": "Hz"}
_UNITS |= {"fat_amplitude": "ratio", "aif": "a.u."}
#: A value for each parameter some row has no default for.
REQUIRED: dict[str, Any] = {
    "lam": 0.005, "lam_low_rank": 0.05, "lam_sparse": 0.02, "lam_difference": 0.005,
    "lam_motion": 0.005, "beta": 0.01, "mu": 0.02, "gamma": 1e-4, "delta_te": 2.3, "pe_axis": "w",
    "segments": 8, "shots": 2, "seed": 0, "smooth_phase": True, "voxel_z": 1.0, "voxel_y": 1.0,
    "voxel_x": 1.0, "venc": 80.0, "scheme": "four_point_reference", "tr": 15.0, "tr1": 20.0,
    "tr2": 100.0, "flip_angle": 60.0, "noise_sigma": 0.01, "dt": 1e-3, "f0_mhz": 128.0, "rank": 2,
    "k_bs": 74.0, "b1_nominal": 0.05, "data": "polarity", "ti1": 700.0, "ti2": 2500.0,
    "labelling": "pcasl", "tau": 1.8, "t1_blood": 1.65, "delay": 1.8, "offset": 3.5, "te": 10.0,
    "b0": 3.0, "tr_flash": 7.0, "flip1": 4.0, "flip2": 5.0, "shots_pre": 80, "shots_post": 80,
}  # fmt: skip

#: Two parameters of which the method asks for exactly one, which no row states.
CHOSEN = {name: {"rank": 20} for name in ("sake", "loraks")} | {"mussels": {"rank": 6}}
CHOSEN |= {"mrf_match_svd": {"rank": 4}, "spectrum_basis_fit": {"f0_mhz": 64.0}}  # ty: ignore[unsupported-operator]
CHOSEN |= {"cadzow": {"rank": 2}, "t1_mp2rage": {"tr": 6000.0}}
#: The virtual coils of a mirrored k-space need a mask that is its own mirror.
MIRRORED = ("ac_loraks", "vcc", "vcc_maps")


def parameters_of(name: str) -> dict[str, Any]:
    """The least a config has to state."""
    given = dict(items.CASES[name][0]) if name in items.CASES else {}
    rows = solvers.solver_meta(name)["parameters"].items()
    given |= CHOSEN.get(name, {})
    needed = {key for key, spec in rows if spec.get("required")} - set(given) - {"seed"}
    for key in sorted(needed):
        choices = solvers.solver_meta(name)["parameters"][key].get("choices")
        value = REQUIRED[key]
        given[key] = choices[0] if choices and value not in choices else value
    return given


def item_of(name: str) -> dict[str, Any]:
    """The item, without references."""
    meta = solvers.solver_meta(name)
    if name in items.CASES:
        item = items.CASES[name][1]()
    elif name == "cadzow":
        item = items.spectrum() | {"parameters": {}}
    elif name == "tofts_lm":
        item = items.tofts()
    elif name in _series.CASES:
        item = _series.item(name)
    elif meta["trajectory"] == "non_cartesian":
        item = _off_grid(meta)
    elif meta["input_domain"] == "kspace":
        item = _kspace(meta)
    else:
        item = _images(name, meta)
    given = {"domain": "image", "unit": "a.u.", "holds": "magnitude", "arrays": {}}
    return given | {k: v for k, v in item.items() if k not in ("references", "valid")}


def _object(frames: int) -> tuple[np.ndarray, np.ndarray]:
    """``(images [F, H, W], maps)``: the object brightens by a tenth from frame to frame."""
    arrays = slice_arrays()
    image, maps = arrays["reference"].numpy(), arrays["coil_maps"].numpy()
    return np.stack([image * (1 + 0.1 * f) for f in range(frames)]), maps


def _mask(sampling: str, frames: int) -> np.ndarray:
    """``[F, H, W]`` lines along the columns that ``sampling`` allows, another set in every frame."""
    at, centre = np.arange(SIZE), slice(SIZE // 2 - 6, SIZE // 2 + 6)
    if sampling == "partial_fourier":
        lines = np.broadcast_to(at >= SIZE // 2 - 6, (frames, SIZE))
    elif sampling in ("uniform", "lattice", "lattice_with_calibration"):
        lines = np.stack([(at + (f if frames > 1 else 0)) % 2 == 0 for f in range(frames)])
        if sampling == "lattice_with_calibration":
            lines[:, centre] = True
    else:
        lines = np.random.default_rng(0).random((frames, SIZE)) < 0.5
        lines[:, centre] = True
    return np.broadcast_to(lines[:, None], (frames, SIZE, SIZE)).astype(np.float32)


def _kspace(meta: dict[str, Any]) -> dict[str, Any]:
    frames = FRAMES if meta["coupled"] else 1
    images, maps = _object(frames)
    mask = _mask(meta["sampling"], frames)
    if meta["name"] in MIRRORED:
        mask[..., 1:] = np.maximum(mask[..., 1:], mask[..., :0:-1])
        mask[..., 0] = 0
    drawn = np.random.default_rng(1)
    full = fft2c(torch.from_numpy(maps * images[:, None]).to(torch.complex64)).numpy()
    noise = drawn.normal(size=(2, *full.shape)) * 1e-3 * np.abs(full).max()
    full = full + noise[0] + 1j * noise[1]
    if "probability" in meta["arrays"]:
        full, maps = full[:, :1], maps[:1]
    data = full * mask[:, None]
    arrays: dict[str, tuple[Any, ...]] = {"maps": (maps, "")}
    if "mask" in (*meta["required"], *meta["optional"]):
        arrays["mask"] = (mask, "")
    training = ifft2c(torch.from_numpy(data).to(torch.complex64)).numpy()
    known = {
        "training": lambda: (training * maps.conj()).sum(1),
        "basis": lambda: np.linalg.qr(drawn.normal(size=(frames, 2)))[0].astype(np.complex64),
        "laplacian": lambda: _laplacian(frames),
        "shot": lambda: (np.arange(SIZE) % 2).astype(np.float32),
        "ti": lambda: np.linspace(50, 2000, frames),
        "probability": lambda: np.full((SIZE, SIZE), 0.6),
        "dictionary": lambda: (
            drawn.normal(size=(32, frames)) + 1j * drawn.normal(size=(32, frames))
        ),
        "table": lambda: np.arange(32.0)[:, None],
        "reference": lambda: _navigator(full[0]),
        "shifts": lambda: np.array([0.0, 0.5]),
        "calibration": lambda: _slices(images[0], maps)[1],
    }
    if "shifts" in meta["arrays"]:
        data = _slices(images[0], maps)[0][None]
        arrays.pop("mask", None)
    for array, spec in meta["arrays"].items():
        if spec["required"]:
            unit = ["ms"] if array == "table" else _UNITS.get(array, "")
            arrays[array] = (known[array](), unit)
    if not meta["coupled"]:
        data = data[0]
        arrays = {k: (v[0][0] if k == "mask" else v[0], *v[1:]) for k, v in arrays.items()}
    return {
        "data": data,
        "domain": "kspace",
        "holds": "complex",
        "axes": [*meta["coupled"], "coil", "row", "column"],
        "arrays": arrays,
    }


def _laplacian(frames: int) -> np.ndarray:
    return solvers.graph_laplacian(torch.randn(frames, 5, dtype=torch.complex64)).numpy()


def _navigator(full: np.ndarray) -> np.ndarray:
    """``[1, C, 3, W]``: the central line three times, the middle one read backwards out of step."""
    line = full[:, SIZE // 2]
    turn = np.exp(1j * (0.4 + 0.05 * (np.arange(SIZE) - SIZE // 2)))
    hybrid = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(line, axes=-1)), axes=-1) * turn
    turned = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(hybrid, axes=-1)), axes=-1)
    return np.stack([line, turned, line], 1)[None]


def _slices(image: np.ndarray, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two slices added up, the second half a field of view away, and each alone."""
    images, sets = np.stack([image, image[::-1]]), np.stack([maps, maps[::-1]])
    alone = fft2c(torch.from_numpy(sets * images[:, None]).to(torch.complex64)).numpy()
    ramp = np.exp(-2j * np.pi * 0.5 * (np.arange(SIZE) - SIZE // 2))
    return alone[0] + alone[1] * ramp[:, None], alone


def _off_grid(meta: dict[str, Any]) -> dict[str, Any]:
    item = items.radial()
    data, arrays = item["data"], dict(item["arrays"])
    trajectory = arrays["trajectory"][0]
    y, x = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE), indexing="ij")
    calibration = fft2c(torch.from_numpy(np.asarray(arrays["maps"][0])).to(torch.complex64))
    counts = [2, 2][: len(meta["coupled"])]
    known = {
        "field_map": lambda: 10 * np.sin(y + 2 * x),
        "sample_times": lambda: np.linspace(0, 0.02, trajectory.shape[-1]),
        "laplacian": lambda: _laplacian(2),
        "calibration": lambda: calibration.numpy()[
            :, SIZE // 2 - 8 : SIZE // 2 + 8, SIZE // 2 - 8 : SIZE // 2 + 8
        ],
    }
    for array, spec in meta["arrays"].items():
        if spec["required"] and array != "trajectory":
            arrays[array] = (known[array](), _UNITS.get(array, ""))
    if counts:
        data = np.broadcast_to(data, (*counts, *data.shape))
        arrays["trajectory"] = (
            np.broadcast_to(trajectory, (*counts, *trajectory.shape)),
            "rad/voxel",
        )
    item = item | {"data": data, "axes": [*meta["coupled"], "coil", "sample"], "arrays": arrays}
    return item if "maps" in meta["required"] else item | {"image_shape": (SIZE, SIZE)}


def _images(name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """A series along the method's own axis, or a volume."""
    h, w = 8, 8
    row, col = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    axis = meta["coupled"][0] if meta["coupled"] else None
    axes = [*([axis] if axis else []), "row", "column"]
    t = np.arange(1, 9.0)[:, None, None]
    smooth = 100 + 10 * row + 5 * col
    if meta["operator"] == "dipole":
        z, y, x = np.indices((16, 16, 16)) - 8.0
        ball = (z**2 + y**2 + x**2) < 40
        return {
            "data": 0.05 * ball * z,
            "axes": axes,
            "holds": "signed",
            "arrays": {"mask": (ball, "")},
        }
    if axis is None or name.startswith("unwrap"):
        phase = 5 * row + 2 * col + (0 if axis is None else np.linspace(-1, 1, 6)[:, None, None])
        return {"data": 3 * np.exp(1j * phase), "axes": axes, "holds": "complex"}
    if axis == "spectral":
        time = np.arange(128) * 1e-3
        signals = np.stack([np.exp((2j * np.pi * f - 15) * time) for f in (-100.0, -150.0)])
        data = (signals[0] + 0.5 * signals[1])[:, None, None] * (1 + 0.1 * row)
        arrays = {"basis": (signals, ""), "initial": (np.array([[-99.0, 5.0], [-149.0, 5.0]]), "")}
        arrays = {k: v for k, v in arrays.items() if k in meta["arrays"]}
        return {"data": data, "axes": axes, "holds": "complex", "arrays": arrays}
    if axis == "transient":
        drawn = np.random.default_rng(1).normal(size=(2, 32, 8))
        atoms = drawn[0] + 1j * drawn[1]
        data = atoms[np.arange(h * w) % 32].T.reshape(8, h, w)
        arrays = {"dictionary": (atoms, ""), "table": (np.arange(32.0)[:, None] + 1, ["ms"])}
        return {"data": data, "axes": axes, "holds": "complex", "arrays": arrays}
    series = {
        "b_values": lambda: (250 * (t - 1), np.exp(-250 * (t - 1) * 1e-3)),
        "te": lambda: (10 * t, np.exp(-t / 5)),
        "ti": lambda: (300 * t, 1 - 2 * np.exp(-300 * t / 900)),
        "flip_angle": lambda: (3 * t, _spoiled(3 * t)),
        "time": lambda: (4 * t, (t / 2) ** 2 * np.exp(2 - t)),
    }
    array = next((a for a in series if a in meta["arrays"]), None)
    if array is not None:
        values, signal = series[array]()
        arrays = {array: (values.ravel(), _UNITS[array])}
        if "aif" in meta["arrays"]:
            arrays["aif"] = (5 * signal.ravel(), "a.u.")
        if "fat_frequency" in meta["arrays"]:
            fat = np.exp(-2j * np.pi * 0.434 * values)
            signal = signal * (0.8 + 0.2 * fat)
            arrays["fat_frequency"] = (np.array([-434.0]), "Hz")
            arrays["fat_amplitude"] = (np.array([1.0]), "ratio")
        holds = {"none": "magnitude", "sign": "signed"}.get(meta["needs_phase"], "complex")
        return {"data": signal * smooth, "axes": axes, "holds": holds, "arrays": arrays}
    # Two weightings, or a stack of frames.
    pair = {"b1_dam": (0.9, 1.0), "b1_afi": (1.0, 0.6), "t1_mp2rage": (-0.1, 0.4)}.get(name)
    ratio = t if pair is None else np.array(pair)[:, None, None]
    noise = np.random.default_rng(1).normal(size=(len(ratio), h, w)) if pair is None else 0
    holds = "signed" if meta["needs_phase"] == "sign" else "magnitude"
    return {"data": smooth * ratio + noise, "axes": axes, "holds": holds}


def _spoiled(degrees: np.ndarray) -> np.ndarray:
    a, e1 = np.deg2rad(degrees), np.exp(-15.0 / 900)
    return np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a))
