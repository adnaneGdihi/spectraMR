"""The offline NEX average and the coil-map recipe's mean are spectramr_io's."""

from __future__ import annotations

from pathlib import Path

import pytest

import spectramr.data.m4raw.coil_map_recipe as recipe
import spectramr.data.nex_averaging as nex_averaging
import spectramr.data.plane.datasets.m4raw as m4raw_dataset

from ._fitness_lib import SRC_ROOT, forbidden_shapes, parse_file

_CALLS = {"torch.angle", "torch.exp", "phase_aligned_mean", "_average_reps", "group_shifts"}
_NAMES = {"_average_reps", "phase_aligned_mean", "group_shifts", "write_kspace_copy"}
_MODULES = {"spectramr.data.kspace_copy", "spectramr.data.m4raw_registration"}


def nex_math_violations(source) -> list[str]:
    """Each shape a second NEX reduction takes: a phase rotation, a call or import of the
    Python reduction or shift estimator, or the Python file copy."""
    return forbidden_shapes(source, calls=_CALLS, names=_NAMES, modules=_MODULES)


@pytest.mark.parametrize("module", [nex_averaging, recipe])
def test_the_nex_callers_define_no_reduction(module) -> None:
    assert nex_math_violations(parse_file(Path(module.__file__))) == []


@pytest.mark.parametrize(
    "planted",
    [
        "import torch\ndef f(d, r):\n    return r * torch.exp(-1j * torch.angle(d))\n",
        "import torch as t\ndef f(d):\n    return t.angle(d)\n",
        "from torch import exp\ndef f(d):\n    return exp(d)\n",
        "def f(r, a):\n    return phase_aligned_mean(r, a)\n",
        "def f(r):\n    return _average_reps(r, 'phase_aligned_mean')\n",
        "def f(v):\n    return group_shifts(v)\n",
        "from spectramr.data.m4raw.nex import _average_reps\n",
        "from spectramr.data.kspace_copy import write_kspace_copy\n",
        "from spectramr.data.m4raw_registration import group_shifts\n",
        "import spectramr.data.kspace_copy\n",
        "from spectramr.data import m4raw_registration\n",
    ],
)
def test_a_planted_reduction_turns_the_detector_red(planted: str) -> None:
    assert nex_math_violations(planted)


_DATASET_NAMES = {"phase_aligned_mean", "phase_align", "shift_kspace"}
_DATASET_DEFS = {"_register_to_anchor", "_phase_align", "phase_aligned_mean", "phase_align"}


def dataset_reduction_violations(source) -> list[str]:
    """Each shape a Python repetition reduction takes inside the M4Raw dataset: an import or a
    call of the phase rotation, the mean or the k-space shift, or a local definition of one."""
    return forbidden_shapes(
        source,
        calls={"phase_aligned_mean", "phase_align", "shift_kspace"},
        names=_DATASET_NAMES,
        def_names=_DATASET_DEFS,
    )


def test_the_m4raw_dataset_defines_no_repetition_reduction() -> None:
    assert dataset_reduction_violations(parse_file(Path(m4raw_dataset.__file__))) == []


@pytest.mark.parametrize(
    "planted",
    [
        "from spectramr.infrastructure.physics.m4raw_pseudo_gt import phase_aligned_mean\n",
        "from spectramr.infrastructure.physics.m4raw_pseudo_gt import phase_align as _pa\n",
        "from spectramr.data.m4raw_registration import shift_kspace\n",
        "def _phase_align(r, ref):\n    return r\n",
        "def _register_to_anchor(reps, shifts, anchor):\n    return reps\n",
        "import spectramr.data.m4raw_registration as m\ndef f(r):\n    return m.shift_kspace(r, 1, 0)\n",
    ],
)
def test_a_planted_dataset_reduction_turns_the_detector_red(planted: str) -> None:
    assert dataset_reduction_violations(planted)


_RETIRED = {
    "phase_aligned_mean",
    "phase_align",
    "shift_kspace",
    "_phase_align",
    "_register_to_anchor",
}


def retired_reduction_violations(source) -> list[str]:
    """A definition, import or call of a retired Python NEX step, anywhere in ``src``."""
    return forbidden_shapes(source, calls=_RETIRED, names=_RETIRED, def_names=_RETIRED)


def test_no_module_of_src_defines_or_calls_a_retired_nex_step() -> None:
    bad = {
        path.relative_to(SRC_ROOT).as_posix(): v
        for path in sorted(SRC_ROOT.rglob("*.py"))
        if (v := retired_reduction_violations(parse_file(path)))
    }
    assert bad == {}


@pytest.mark.parametrize(
    "planted",
    [
        "def phase_align(r, ref):\n    return r\n",
        "def phase_aligned_mean(reps, anchor):\n    return anchor\n",
        "def shift_kspace(k, dy, dx):\n    return k\n",
        "class C:\n    def _phase_align(self, r, ref):\n        return r\n",
        "from somewhere import phase_aligned_mean as m\n",
        "def f(r, a):\n    return phase_aligned_mean(r, a)\n",
        "import spectramr.x.pgt as p\ndef f(r, a):\n    return p.phase_align(r, a)\n",
        "from spectramr.data.m4raw_registration import shift_kspace\n",
    ],
)
def test_a_planted_retired_step_turns_the_whole_src_detector_red(planted: str) -> None:
    assert retired_reduction_violations(planted)
