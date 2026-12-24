"""``project+`` goldens of ``OperatorConsistentAugmentation`` and ``SimulateULFFromQMaps``. The given
draws (``_golden_literals``) are the owner's own draws for these inputs, recorded at pin time;
``test_golden_inputs_owner2.py`` re-derives them from the owner and compares outputs."""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane import _golden_literals as L
from tests.unit.data.plane._golden_common import apply, error, native_draws

# --- OperatorConsistentAugmentation ---------------------------------------------------------
OCA_SHAPE = (4, 3, 3, 1)  # four coils: the M4Raw noise covariance's
#: name -> (kw, element, the noise of ``kspace``)
OCA_CASES = {
    "shift": (
        {"groups": ["shift"], "sigma": 2.5, "pe_axis": "W", "run_seed": 3, "max_shift": 1},
        ("shift", (0, 1)),
        L.OCA_SHIFT,
    ),
    "rot90": (
        {"groups": ["rot90", "flip_pe"], "sigma": 1.0, "pe_axis": "H", "run_seed": 4},
        ("rot90", (0, 0)),
        L.OCA_ROT90,
    ),
}
OCA_BAD_BASE = {"groups": ["flip_pe"], "sigma": 1.0, "pe_axis": "W"}
OCA_BAD = (
    {"groups": []},
    {"groups": ["nope"]},
    {"groups": ["shift"], "max_shift": 0},
    {"sigma": 0.0},
    {"pe_axis": "X"},
    {"source_key": "zz"},
)


def oca_entries(shape=OCA_SHAPE, fid: str = "f1") -> dict:
    c, w, h, d = shape
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2 * c, w, h, d, generator=g, dtype=torch.float64)
    k[:, 1] = 0.0  # an unacquired line
    maps = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
    maps[:, 0] = 0.0  # no coil support
    return {
        "kspace": ("scalar", k.float()),
        "sensitivity_complex": ("scalar", maps),
        "sensitivity": ("scalar", maps.abs()),
        "mask": ("label", torch.ones(1, w, h, d)),
        "file_id": fid,
        "slice_index": 0,
    }


def oca_given(element, flat) -> dict:
    c, w, h, d = OCA_SHAPE  # square in-plane: (D, PE, RO, C) for either PE axis
    noise = np.asarray(flat, dtype=np.float64).reshape(d, w, h, c, 2)
    return {"OperatorConsistentAugmentation": {"element": element, "noise": {"kspace": noise}}}


# --- SimulateULFFromQMaps -------------------------------------------------------------------
Q_SHAPE = (1, 4, 3, 1)
#: name -> (kw, per render: (thermal re, thermal im, tone uniforms))
Q_CASES = {
    "full": ({"b0_source": 3.0, "run_seed": 11}, L.Q_FULL),
    "no_emi": (
        {"b0_source": 1.5, "run_seed": 2, "enable_emi": False, "render_target": False},
        L.Q_NO_EMI,
    ),
}
Q_BAD = ({"b0_source": 0.0}, {"b0_source": 3.0, "b0_target": -1.0})
Q_APPLY_ERRORS = ("missing", "seconds", "no_file_id", "complex", "half")


def q_entries(shape=Q_SHAPE, fid: str = "f1") -> dict:
    g = torch.Generator().manual_seed(0)
    u = torch.rand(shape, generator=g, dtype=torch.float64)
    t1 = 600.0 + 1400.0 * torch.rand(shape, generator=g, dtype=torch.float64)
    t2 = 40.0 + 80.0 * torch.rand(shape, generator=g, dtype=torch.float64)
    return {
        "pd": ("scalar", u.float()),
        "t1": ("scalar", t1.float()),
        "t2": ("scalar", t2.float()),
        "file_id": fid,
        "slice_index": 3,
    }


def q_bad(case: str) -> dict:
    e = q_entries((1, 4, 6, 2))
    if case == "missing":
        del e["t2"]
    elif case == "seconds":
        e["t1"] = ("scalar", torch.full((1, 4, 6, 2), 1.2))
    elif case == "no_file_id":
        del e["file_id"]
    elif case == "complex":
        e["pd"] = ("scalar", e["pd"][1].to(torch.complex64))
    elif case == "half":
        e["t2"] = ("scalar", e["t2"][1].half())
    return e


def q_given(draws) -> dict:
    return {"SimulateULFFromQMaps": {"draws": draws}}


# --- the digest cases -----------------------------------------------------------------------
def _operator_consistent() -> list:
    O = partial(P.OperatorConsistentAugmentation, run_seed=0)  # noqa: E741
    outs = [
        apply(O(**kw), oca_entries(), given=oca_given(el, flat))
        for kw, el, flat in OCA_CASES.values()
    ]
    kw = {"groups": ["flip_pe", "flip_ro", "shift"], "sigma": 1.0, "pe_axis": "W", "run_seed": 2}
    outs += native_draws(lambda: O(**kw), lambda fid: oca_entries(fid=fid))
    outs += [apply(O(["shift"], sigma=1.0, pe_axis="W"), oca_entries())]
    outs += [error(lambda b=b: O(**{**OCA_BAD_BASE, **b})) for b in OCA_BAD]
    return outs


def _qmap_ulf() -> list:
    Q = partial(P.SimulateULFFromQMaps, run_seed=0)
    outs = [apply(Q(**kw), q_entries(), given=q_given(d)) for kw, d in Q_CASES.values()]
    outs += native_draws(lambda: Q(b0_source=3.0, run_seed=2), lambda fid: q_entries(fid=fid))
    outs += [apply(Q(b0_source=3.0, enable_noise=False), q_entries())]
    outs += [apply(Q(b0_source=3.0), q_entries())]
    outs += [error(lambda kw=kw: Q(**kw)) for kw in Q_BAD]
    outs += [apply(Q(b0_source=3.0), q_bad(c), scope=("f1", 0, 1)) for c in Q_APPLY_ERRORS]
    return outs


CASES = {"operator_consistent_augmentation": _operator_consistent, "qmap_ulf_operator": _qmap_ulf}
