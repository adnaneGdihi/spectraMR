"""SIMULATED quantitative manifests whose signal is computed here from known maps, one per fit."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml
from spectramr_io import solvers
from spectramr_io.tissue_flow import asl_difference

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.physics.signal_models.contrast_series import (
    pcasl_difference,
    prf_phase,
    z_spectrum,
)

ARM = "experiments/inprogress/reconstruction/nist_t1_vfa.yaml"
ROW, COL = np.meshgrid(*[np.linspace(-1, 1, 16)] * 2, indexing="ij")
M0 = 1000.0 + 200.0 * ROW
OFFSETS = [-300.0, *np.arange(-5.0, 5.01, 0.5).tolist()]
BLOOD, TAU = 1.65, 1.8


@dataclass(frozen=True)
class Series:
    """``images [E, H, W]`` with the ``maps`` they were made from, and what the arm states."""

    images: np.ndarray
    maps: dict[str, np.ndarray]
    scan: dict[str, Any]
    params: dict[str, Any]
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    regime: str = "mri_quantitative"
    model: dict[str, Any] = field(default_factory=dict)
    holds: str = "magnitude"
    rtol: float = 1e-3
    record: dict[str, Any] = field(default_factory=dict)


def mt_flash(m0: Any, r1: Any, mtsat: Any, b1: Any, angle: float, tr: float, mt: bool) -> Any:
    """Small-angle FLASH signal with a saturation of ``mtsat`` percent per TR where ``mt`` is set
    (Helms 2008); ``r1`` in 1/s, ``angle`` in degrees, ``tr`` in ms."""
    a, recovered = np.deg2rad(angle) * b1, r1 * tr / 1000.0
    return m0 * a * recovered / (a**2 / 2 + recovered + mt * mtsat / 100.0)


def _z(*pools: tuple[Any, Any, float]) -> np.ndarray:
    """A spectrum whose first image is the unsaturated reference."""
    return np.concatenate([M0[None], z_spectrum(M0, OFFSETS[1:], *pools)])


def asl_cbf() -> Series:
    cbf = 50 + 20 * COL
    lost = M0 * asl_difference(cbf, 3.0, TAU, 1.8)
    images = np.stack([M0, M0 - lost, M0, M0 - lost])
    params = {"labelling": "pcasl", "t1_blood": BLOOD}
    scan = {"asl_label": [1.0, -1.0, 1.0, -1.0], "PLD": 1800.0, "LD": 1e3 * TAU}
    return Series(
        images, {"cbf": cbf}, scan, params, {"m0": M0}, "mri_perfusion", {}, holds="signed"
    )


def asl_buxton() -> Series:
    cbf, att = 50 + 20 * COL, 1.0 + 0.4 * ROW
    delays = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    images = np.stack([pcasl_difference(cbf, att, M0, d / 1000, TAU, BLOOD) for d in delays])
    params, scan = {"labelling": "pcasl", "t1_blood": BLOOD}, {"LD": 1e3 * TAU}
    record = {"post_label_delay_ms": delays, "label_duration_ms": 1e3 * TAU}
    return Series(
        images, {"cbf": cbf}, scan, params, {"m0": M0}, "mri_perfusion", {}, "signed", 5e-3, record
    )


def mtr() -> Series:
    ratio = 30 + 10 * COL
    images = np.stack([M0, M0 * (1 - ratio / 100)])
    return Series(images, {"mtr": ratio}, {"mt_state": [0, 1]}, {})


def mtsat() -> Series:
    """The rational small-angle signals of Helms et al. (2008), with B1 off by up to 10 %."""
    delta, r1, b1 = 2.0 + 0.5 * COL, 0.8 + 0.2 * ROW, 1 + 0.1 * COL
    angles, tr = [6.0, 20.0, 6.0], [28.0, 18.0, 28.0]
    protocol = zip(angles, tr, (False, False, True), strict=True)
    images = [mt_flash(M0, r1, delta, b1, *shot) for shot in protocol]
    scan = {"FA": angles, "TR": tr, "mt_state": [0, 0, 1]}
    return Series(np.stack(images), {"mtsat": delta}, scan, {}, {"b1": b1})


def wassr() -> Series:
    shift = 0.6 * COL
    scan = {"offset_ppm": OFFSETS}
    return Series(_z((shift, 0.8, 1.5)), {"shift": shift}, scan, {}, holds="signed")


def cest_asym() -> Series:
    """An amide pool on the grid of offsets, so the solver's interpolation is exact there."""
    shift, amide = 0.5 * np.sign(COL), 0.05 + 0.02 * ROW
    images = _z((shift, 0.8, 1.5), (shift + 3.5, amide, 1.0))
    far = amide / (1 + 4 * 7.0**2)  # what the pool leaves at the mirrored offset
    maps = {"mtr_asym": amide - far}
    return Series(
        images,
        maps,
        {"offset_ppm": OFFSETS},
        {"offset": 3.5},
        {"shift": shift},
        holds="signed",
    )


def cest_lorentzian() -> Series:
    shift, amide, noe = 0.3 * COL, 0.08 + 0.02 * ROW, 0.06 + 0.02 * COL
    pools = ((shift, 0.8, 1.5), (shift + 3.5, amide, 1.5), (shift - 3.5, noe, 2.5))
    return Series(
        _z(*pools),
        {"amide": amide, "noe": noe},
        {"offset_ppm": OFFSETS},
        {},
        holds="signed",
        rtol=2e-2,
    )


def prf_temperature(drift: float = 0.0) -> Series:
    """Three frames, the last two heated in the middle; ``drift`` adds a linear field per frame."""
    hot = 20 * np.exp(-8 * (ROW**2 + COL**2)) * (ROW**2 + COL**2 < 0.4)
    heat = np.stack([0 * hot, hot / 2, hot])
    plane = np.arange(3)[:, None, None] * drift * (1 + 0.5 * COL)
    phase = 0.4 + prf_phase(heat + plane, te=10.0, b0=3.0)
    images = np.broadcast_to(M0, heat.shape) * np.exp(1j * phase)
    unheated = (hot == 0).astype(float)
    return Series(
        images,
        {"temperature": heat},
        {"TE": 10.0, "B0": 3.0},
        {},
        {"drift_reference": unheated} if drift else {},
        model={"drift_order": 1} if drift else {},
        holds="complex",
    )


def prf_with_drift() -> Series:
    return prf_temperature(drift=3.0)


def b1_bloch_siegert() -> Series:
    """Image 0 is the one whose phase the pulse raises."""
    ratio, k_bs, nominal = 1 + 0.2 * COL, 74.0, 0.1
    turn = k_bs * (nominal * ratio) ** 2
    images = np.stack([M0 * np.exp(1j * (0.3 + turn)), M0 * np.exp(1j * (0.3 - turn))])
    params = {"k_bs": k_bs, "b1_nominal": nominal, "noise_sigma": 1.0}
    scan = {"offset_ppm": [-32.0, 32.0]}
    return Series(images, {"b1": ratio}, scan, params, holds="complex")


def r2star_b0_lm() -> Series:
    te, rate, field = [2.0, 4.0, 6.0, 8.0], 0.03 + 0.01 * COL, 40 * ROW
    images = np.stack([M0 * np.exp((-rate + 2j * np.pi * field / 1e3) * t) for t in te])
    return Series(images, {"r2star": rate}, {"TE": te}, {}, holds="complex")


#: Test name -> (method, series).
CASES = {
    "asl_cbf": ("asl_cbf", asl_cbf),
    "asl_buxton": ("asl_buxton", asl_buxton),
    "mtr": ("mtr", mtr),
    "mtsat": ("mtsat", mtsat),
    "wassr": ("wassr", wassr),
    "cest_asym": ("cest_asym", cest_asym),
    "cest_lorentzian": ("cest_lorentzian", cest_lorentzian),
    "b1_bloch_siegert": ("b1_bloch_siegert", b1_bloch_siegert),
    "r2star_b0_lm": ("r2star_b0_lm", r2star_b0_lm),
    "prf_temperature": ("prf_temperature", prf_temperature),
    "prf_with_drift": ("prf_temperature", prf_with_drift),
}


def item(case: str) -> dict[str, Any]:
    """The same images as one ``solver_items`` item, without references."""
    method, make = CASES[case]
    series, reads = make(), solvers.solver_meta(method)["arrays"]
    scan = series.scan | series.record
    stated = {
        "delay": ("post_label_delay_ms", 1e-3, "s"),
        "label": ("asl_label", 1.0, "ratio"),
        "offsets": ("offset_ppm", 1.0, "ppm"),
        "flip_angle": ("FA", 1.0, "deg"),
        "tr": ("TR", 1.0, "ms"),
        "te": ("TE", 1.0, "ms"),
    }
    arrays = {
        n: (np.array(scan[k]) * f, u) for n, (k, f, u) in stated.items() if n in reads and k in scan
    }
    units = {"m0": "", "b1": "ratio", "shift": "ppm", "drift_reference": ""}
    arrays |= {n: (v, units[n]) for n, v in series.inputs.items()}
    axis = {
        "asl": "delay",
        "mtr": "saturation",
        "mts": "saturation",
        "prf": "temporal",
        "r2s": "echo",
    }
    data, axes = series.images, [axis.get(case[:3], "offset"), "row", "column"]
    domain = solvers.solver_meta(method)["input_domain"]
    if domain == "coil_images":
        data, axes = data[:, None], [axes[0], "coil", *axes[1:]]
    holds = "complex" if series.holds == "complex" else "signed"
    return {"data": data, "axes": axes, "domain": domain, "holds": holds, "arrays": arrays}


def write(root: Path, series: Series, count: int = 2) -> Path:
    """``count`` equal records as NIfTI files and their manifest."""

    def save(name: str, value: np.ndarray) -> str:
        path = root / f"{name}.nii.gz"
        volume = value.astype(np.float32)[..., None]
        volume = np.moveaxis(volume, 0, -1) if volume.ndim == 4 else volume
        nib.save(nib.Nifti1Image(volume, np.eye(4)), path)
        return str(path)

    records = []
    for number in range(count):
        s = f"s{number}"
        record: dict[str, Any] = {"subject_id": s, "file_id": s, **series.record}
        size = np.abs(series.images) if np.iscomplexobj(series.images) else series.images
        record["input_paths"] = [save(f"{s}_image{i}", v) for i, v in enumerate(size)]
        if np.iscomplexobj(series.images):
            angle = np.angle(series.images)
            record["phase_paths"] = [save(f"{s}_phase{i}", v) for i, v in enumerate(angle)]
        maps = {**series.maps, **series.inputs}
        record["map_paths"] = {n: save(f"{s}_{n}", v) for n, v in maps.items()}
        records.append(record)
    path = root / "manifest.json"
    path.write_text(json.dumps(records))
    return path


def raw(root: Path, method: str, series: Series, seated: str | None = None) -> dict[str, Any]:
    """The arm of ``method`` on ``series``; ``seated`` names the network behind an ``input_fit``."""
    arm = yaml.safe_load(Path(ARM).read_text())
    channels = len(series.images) * (2 if series.holds == "complex" else 1)
    width = len(series.maps) if "temperature" not in series.maps else len(series.images)
    arm["workflow"]["regime"] = series.regime
    if seated is None:
        kwargs = {"method": method, "solver_params": series.params, **series.model}
        arm["model"] = {
            "model_type": "classical_recon", "in_channels": channels, "out_channels": width,
            "model_kwargs": kwargs,
        }  # fmt: skip
    else:
        stated = {k: v for k, v in series.model.items() if k == "drift_order"}
        arm["model"] = {"model_type": seated, "in_channels": width, "out_channels": width}
        fit = {"method": method, "params": series.params, **stated}
        arm["physics"] = {"solvers": {"input_fit": fit}}
        arm["data"]["split"]["validation_fraction"] = 0.5
    arm["training"] |= {"device": "cpu", "output_dir": str(root / "out"), "max_iterations": 2}
    arm["logging"]["sinks"]["dir"] = str(root / "logs")
    arm["data"]["quantitative"] |= {
        "target_maps": list(series.maps),
        "input_maps": list(series.inputs),
        "input_holds": series.holds,
    }
    fields = [*series.scan, *(["PLD"] if "post_label_delay_ms" in series.record else [])]
    arm["data"]["acquisition_metadata"] |= {"fields": fields, "defaults": series.scan}
    arm["data"]["staging"] = {"mode": "off"}
    arm["data"]["loader"] = {"batch_size": 1, "num_workers": 0}
    arm["data"]["sampling"]["patch_size"] = [*M0.shape, 1]
    arm["data"]["source"] = {
        "root": str(root),
        "index_path": str(write(root, series)),
    }
    return arm


def settings(arm: dict[str, Any], root: Path) -> TrainingSettings:
    """``arm`` as the CLI loads it."""
    path = root / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return TrainingSettings.from_yaml(str(path))
