"""The items of ``scripts/data/build_simulated_{perfusion,spectroscopy,mrf}_items.py``, for tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "data"


def load(name: str) -> ModuleType:
    """The script ``scripts/data/<name>.py`` as a module."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def series_item(script: str, kind: str, noise: float) -> dict[str, Any]:
    """One item of ``kind``; ``noise`` is the script's own argument (an SNR for ``mrf``)."""
    build, rng = load(f"build_simulated_{script}_items"), np.random.default_rng(1)
    if script == "perfusion":
        item = build.KINDS[kind](rng)
        item["data"] = item["data"] + noise * rng.normal(size=item["data"].shape)
        return item | {"unit": "mM", "holds": "signed", "axes": ["temporal", "row", "column"]}
    if script == "spectroscopy":
        item = build.KINDS[kind](rng, noise) | {"parameters": {"dt": build.DWELL}}
    else:
        item = build.KINDS[kind](0.3, noise, rng)
    return item | {"holds": "complex"}


#: method -> its parameters, (script, kind, noise), the bound of every reference that is scored.
#: The bounds are near what the grid, the frame time or the method's own bias costs, not rounding.
SERIES = {
    "tofts_linear": ({}, ("perfusion", "tofts", 0.0), {"ktrans": 2e-4, "ve": 2e-4, "vp": 5e-4}),
    "tofts_lm": ({}, ("perfusion", "tofts", 0.0), {"ktrans": 2e-4, "ve": 2e-4, "vp": 5e-4}),
    "gamma_variate_fit": (
        {},
        ("perfusion", "bolus", 0.0),
        {"t0": 1e-6, "alpha": 1e-6, "beta": 1e-6},
    ),
    "dsc_svd": ({}, ("perfusion", "dsc", 0.0), {"cbv": 1e-4, "cbf": 0.15, "mtt": 0.3}),
    "amares": (
        {"dt": 5e-4},
        ("spectroscopy", "voxels", 0.0),
        {"amplitudes": 1e-6, "frequencies_hz": 1e-6, "linewidths_hz": 1e-6, "phases_rad": 1e-6},
    ),
    "hsvd": (
        {"dt": 5e-4, "rank": 4, "remove_low": -20.0, "remove_high": 20.0},
        ("spectroscopy", "decays", 0.0),
        {"amplitudes": 1e-5, "frequencies_hz": 1e-5, "linewidths_hz": 1e-5, "signal": 1e-5},
    ),
    "cadzow": ({"rank": 4}, ("spectroscopy", "decays", 0.05), {"whole": 2e-4}),
    "mrf_match": ({}, ("mrf", "bloch", 1e6), {"t1": 1e-3, "t2": 3e-2, "b0": 3e-2}),
    "mrf_match_svd": ({"rank": 6}, ("mrf", "epg", 1e6), {"t2": 1e-3, "b1": 1e-3, "m0": 1e-3}),
    "blip": ({}, ("mrf", "bloch_kspace", 1e6), {"t1": 1e-2, "b0": 3e-2}),
}
