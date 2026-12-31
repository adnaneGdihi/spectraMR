"""Small items for the methods that make maps from images and echoes: every value SIMULATED.

Each maker inverts its method's model with no noise, so its bound is about the solver's own error.
"""

from __future__ import annotations

from typing import Any

import numpy as np

H, W = 8, 6
ROW, COL = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
B0 = 40 * ROW + 15 * COL
TE = np.array([2.0, 3.2, 4.4, 5.6, 6.8, 8.0])


def _series(te: np.ndarray, r2star: Any = 0.0) -> np.ndarray:
    return 5 * np.exp((2j * np.pi * 1e-3 * B0 - r2star) * te[:, None, None])


def _image(axis: str | None, data: np.ndarray, **item: Any) -> dict[str, Any]:
    axes = [*([axis] if axis else []), "row", "column"]
    holds = "complex" if np.iscomplexobj(data) else "signed"
    return {"data": data, "axes": axes, "holds": holds} | item


def _coils(echoes: int):
    te = TE[:echoes]
    data = _series(te)[:, None] * np.array([1.0, 0.5j])[:, None, None]
    item = _image(None, data, domain="coil_images", arrays={"te": (te, "ms")})
    axes = ["echo", "coil", "row", "column"]
    return lambda: item | {"axes": axes, "references": {"b0": (B0, "Hz")}}


def _phase_step() -> dict[str, Any]:
    ones = np.ones((H, W))
    data = 2 * np.pi * B0 * 2e-3
    arrays = {"mask": (ones, ""), "weights": (ones, "")}
    return _image(None, data, unit="rad", arrays=arrays, references={"b0": (B0, "Hz")})


def _decay() -> dict[str, Any]:
    rate = 0.02 + 0.02 * ROW**2
    references = {"r2star": (rate, "1/ms"), "b0": (B0, "Hz")}
    return _image("echo", _series(TE, rate), arrays={"te": (TE, "ms")}, references=references)


def _water_fat(te: np.ndarray):
    share = 0.1 + 0.2 * (COL + 1)
    fat = np.exp(-2j * np.pi * 434e-3 * te)[:, None, None]
    data = _series(te) * (1 - share + share * fat)
    arrays = {
        "te": (te, "ms"),
        "fat_frequency": (np.array([-434.0]), "Hz"),
        "fat_amplitude": (np.array([1.0]), "ratio"),
    }
    references = {"fat_fraction": (share, "ratio"), "b0": (B0, "Hz")}
    return lambda: _image("echo", data, arrays=arrays, references=references)


def _bloch_siegert() -> dict[str, Any]:
    b1 = 1 + 0.2 * ROW
    data = 5 * np.exp(1j * 74.0 * (0.05 * b1) ** 2 * np.array([1, -1])[:, None, None])
    axes = ["offset", "coil", "row", "column"]
    item = _image(None, data[:, None], domain="coil_images", references={"b1": (b1, "ratio")})
    return item | {"axes": axes}


def _bssfp() -> dict[str, Any]:
    """The ellipse of the closed form: ``M (1 - a e^{-i t}) / (1 - b cos t)``."""
    t1, t2, tr, flip = 900.0 + 100 * ROW, 80.0 + 10 * COL, 8.0, np.deg2rad(30)
    e1, e2, c = np.exp(-tr / t1), np.exp(-tr / t2), np.cos(flip)
    below = 1 - e1 * c - e2**2 * (e1 - c)
    cycles = np.arange(0, 360, 45.0)
    turn = 2 * np.pi * B0 * tr * 1e-3 - np.deg2rad(cycles)[:, None, None]
    ellipse = (1 - e2 * np.exp(-1j * turn)) / (1 - e2 * (1 - e1) * (1 + c) / below * np.cos(turn))
    data = 100 * (1 - e1) * np.sin(flip) / below * ellipse * np.exp(1j * np.pi * B0 * tr * 1e-3)
    references = {"t2": (t2, "ms"), "t1": (t1, "ms"), "b0": (B0, "Hz")}
    return _image(
        "phase_cycle", data, arrays={"phase_cycle": (cycles, "deg")}, references=references
    )


def _despot2() -> dict[str, Any]:
    t1, t2, tr, deg = np.full((H, W), 900.0), 80 + 10 * COL, 5.0, np.array([10.0, 20, 35, 50, 65])
    e1, e2, a = np.exp(-tr / t1), np.exp(-tr / t2), np.deg2rad(deg)[:, None, None]
    data = 100 * np.sin(a) * (1 - e1) / (1 - e1 * e2 - (e1 - e2) * np.cos(a))
    arrays = {"flip_angle": (deg, "deg"), "t1": (t1, "ms")}
    item = _image("flip_angle", data, arrays=arrays, references={"t2": (t2, "ms")})
    return item | {"holds": "magnitude"}


def _phasor(axis: str | None):
    phase = 5 * ROW + 2 * COL
    phase = phase if axis is None else phase + np.linspace(-1, 1, 6)[:, None, None]
    references = {"phase": (phase, "rad")}
    return lambda: _image(axis, 3 * np.exp(1j * phase), references=references)


def _background() -> dict[str, Any]:
    """The field of one strong sphere outside the object and none inside it."""
    z, y, x = np.indices((24, 24, 24)) - 12.0
    square = z**2 + y**2 + (x - 14) ** 2
    outer = 90.0 * (3 * z**2 / square - 1) / square.clip(1) ** 1.5
    square = z**2 + y**2 + x**2
    local = np.where(square > 4, 0.2 * (3 * z**2 / square.clip(1) - 1) / square.clip(1) ** 1.5, 0)
    arrays = {"mask": (square < 81, "")}
    references = {"local_field": (local, "ppm")}
    item = _image("slice", outer + local, unit="ppm", arrays=arrays, references=references)
    return item | {"valid": square < 25}


def _velocity() -> dict[str, Any]:
    planted = np.stack([100 * ROW, -50 * COL, 20 * ROW * COL])
    phase = np.concatenate([np.zeros((1, H, W)), np.pi * planted / 150])
    data = np.exp(1j * phase)[:, None] * np.array([1.0, 2j])[:, None, None]
    item = _image(None, data, domain="coil_images", arrays={"venc": (np.full(3, 150.0), "cm/s")})
    axes = ["velocity_encoding", "coil", "row", "column"]
    return item | {"axes": axes, "references": {"velocity": (planted, "cm/s")}}


def _wrapped() -> dict[str, Any]:
    pulse = 120 * np.sin(np.linspace(0, np.pi, 12))[:, None, None] * (1 - ROW**2) * (1 - COL**2)
    wrapped = (pulse + 80) % 160 - 80
    return _image("cardiac_phase", wrapped, unit="cm/s", references={"velocity": (pulse, "cm/s")})


def _offset(axis: str | None):
    offset = 3 + 2 * ROW - COL
    offset = offset if axis is None else offset + np.linspace(-1, 1, 4)[:, None, None]
    flow = np.zeros_like(offset)
    flow[..., 3:5, 2:4] = 60
    references = {"corrected": (flow, "cm/s"), "background": (offset, "cm/s")}
    arrays = {"mask": (flow == 0, "")}
    return lambda: _image(axis, flow + offset, unit="cm/s", arrays=arrays, references=references)


def _line() -> dict[str, Any]:
    te = TE[:3]
    design = np.stack([np.ones(3), 2 * np.pi * te * 1e-3], axis=1)
    data = 0.3 + 2 * np.pi * B0 * te[:, None, None] * 1e-3
    arrays = {"design": (design, "", "signed")}
    references = {"b0": (B0, "Hz", "coefficients", [-3, 1])}
    return _image("echo", data, unit="rad", arrays=arrays, references=references)


def _ivim() -> dict[str, Any]:
    b = np.array([0, 10, 20, 40, 80, 150, 250, 400, 600, 800.0])
    f, d = 0.15 + 0.05 * ROW, (1 + 0.2 * COL) * 1e-3
    data = 100 * sum(
        w * np.exp(-b[:, None, None] * x) for w, x in ((f, np.full((H, W), 0.03)), (1 - f, d))
    )
    references = {"f": (f, "ratio"), "d": (d, "mm^2/s")}
    item = _image(
        "diffusion_encoding", data, arrays={"b_values": (b, "s/mm^2")}, references=references
    )
    return item | {"holds": "magnitude"}


_VOXEL = {"voxel_z": 1.0, "voxel_y": 1.0, "voxel_x": 1.0}
_BSSFP = {"tr": 8.0, "flip_angle": 30.0, "noise_sigma": 0.01}

#: method, its parameters, its item, the bound of the primary NMSE.
MAP_CASES = {
    "b0_two_echo": ({}, _coils(2), 1e-6),
    "b0_multi_echo": ({}, _coils(4), 1e-6),
    "b0_tikhonov": ({"delta_te": 2.0, "gamma": 1e-8}, _phase_step, 1e-4),
    "r2star_b0_lm": ({}, _decay, 1e-6),
    "ideal": ({}, _water_fat(TE), 1e-6),
    "dixon_two_point": ({"noise_sigma": 0.01}, _water_fat(np.array([3.45, 4.6])), 1e-3),
    "b1_bloch_siegert": (
        {"k_bs": 74.0, "b1_nominal": 0.05, "noise_sigma": 0.001},
        _bloch_siegert,
        1e-6,
    ),
    "bssfp_planet": (_BSSFP, _bssfp, 1e-5),
    "despot2": ({"tr": 5.0, "noise_sigma": 0.01}, _despot2, 1e-6),
    "unwrap_ls": ({}, _phasor(None), 1e-5),
    "unwrap_ls_3d": ({}, _phasor("slice"), 1e-5),
    "pdf": (_VOXEL, _background, 0.02),
    "vsharp": (_VOXEL, _background, 0.15),
    "pc_velocity": ({"scheme": "four_point_reference"}, _velocity, 1e-6),
    "pc_unwrap": ({"venc": 80.0}, _wrapped, 1e-6),
    "pc_background": ({}, _offset(None), 1e-6),
    "pc_background_3d": ({}, _offset("slice"), 1e-6),
    "linfit": ({}, _line, 1e-6),
    "ivim_segmented": ({}, _ivim, 1e-5),
    "ivim_lm": ({}, _ivim, 1e-5),
}
