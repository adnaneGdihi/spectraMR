"""``resolve_compute_device`` matches the proven accelerated-run model on every input.

The input space is finite once each argument is classified, so every combination of
spec, pipeline weight, host accelerators and ``FORCE_CPU`` value is enumerated. The
test classifies each raw value itself, from the documented contract, never through the
function under test.
"""

from __future__ import annotations

import itertools
import re

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.core import compute_device as cd

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "runtime" / "device_contract" / "model.bend"

SPECS = [None, "", "auto", " AUTO ", "cpu", "cuda", "CUDA", "cuda:0", "cuda:12", "cuda:", "cuda:x"]
SPECS += ["mps", "tpu", "cudafoo", "cuda0", "cuda:²", "cuda:٣"]
PIPELINES = ["train", "probe", "report"]
ENVS = ["", "1", "true", "on", "0", "off", "maybe", "TRUE", " yes ", " Off"]
CASES = list(itertools.product(SPECS, PIPELINES, [True, False], [True, False], ENVS))

CPU_OPT_OUT, CPU_OPT_IN, CUDA, MPS, REFUSED = 0, 1, 2, 3, 4


def _spec_class(raw: str | None) -> str:
    spec = (raw or "").strip().lower() or "auto"
    if spec in {"auto", "cpu", "mps"}:
        return {"auto": "M.Auto{}", "cpu": "M.Cpu{}", "mps": "M.Mps{}"}[spec]
    if re.fullmatch(r"cuda(:[0-9]+)?", spec):
        return "M.Cuda{}"
    if spec.startswith("cuda:"):
        return "M.CudaBadIndex{}"
    return "M.BadSpec{}"


def _env_class(raw: str) -> str:
    raw = raw.strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return "M.EnvTrue{}"
    if raw in {"0", "false", "no", "off", ""}:
        return "M.EnvFalse{}"
    return "M.EnvBad{}"


def _python_side(case, resolve=cd.resolve_compute_device) -> int:
    spec, pipeline, cuda, mps, env = case
    try:
        d = resolve(
            spec,
            pipeline=pipeline,
            cuda_available=cuda,
            mps_available=mps,
            environ={"FORCE_CPU": env},
        )
    except (ValueError, cd.AcceleratorRequiredError):
        return REFUSED
    if d.device == "cpu":
        return CPU_OPT_IN if d.cpu_opt_in else CPU_OPT_OUT
    return MPS if d.device == "mps" else CUDA


_OUT = (
    "def out(d: M.Dev) -> U32:\n  match d:\n"
    "    case M.OnCpu{+o}:\n      match o:\n"
    f"        case True{{}}:\n          {CPU_OPT_IN}\n"
    f"        case False{{}}:\n          {CPU_OPT_OUT}\n"
    f"    case M.OnCuda{{}}:\n      {CUDA}\n"
    f"    case M.OnMps{{}}:\n      {MPS}\n"
    f"    case M.Refused{{}}:\n      {REFUSED}\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    b = bend_bool
    calls = [
        f"out(M.decide({_spec_class(s)}, {b(p in cd.HEAVY_PIPELINES)}, {b(c)}, {b(m)}, "
        f"{_env_class(e)}))"
        for s, p, c, m, e in CASES
    ]
    return bend_cases("device_contract", cases_program(calls, defs=_OUT), model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    assert set(bend_side) == {CPU_OPT_OUT, CPU_OPT_IN, CUDA, MPS, REFUSED}
    assert "train" in cd.HEAVY_PIPELINES and "report" not in cd.HEAVY_PIPELINES


def _cpu_fallback(spec, *, pipeline, cuda_available, mps_available, environ):
    """The defect the contract exists for: no accelerator quietly means CPU."""
    try:
        return cd.resolve_compute_device(
            spec,
            pipeline=pipeline,
            cuda_available=cuda_available,
            mps_available=mps_available,
            environ=environ,
        )
    except cd.AcceleratorRequiredError:
        return cd.DeviceDecision(device="cpu", accelerated=False, source="x", cpu_opt_in=False)


def _force_cpu_forces(spec, *, pipeline, cuda_available, mps_available, environ):
    if environ["FORCE_CPU"].strip().lower() in {"1", "true", "yes", "on"}:
        cuda_available = mps_available = False
    return cd.resolve_compute_device(
        spec,
        pipeline=pipeline,
        cuda_available=cuda_available,
        mps_available=mps_available,
        environ=environ,
    )


def _auto_ignores_mps(spec, *, pipeline, cuda_available, mps_available, environ):
    return cd.resolve_compute_device(
        spec,
        pipeline=pipeline,
        cuda_available=cuda_available,
        mps_available=mps_available and spec == "mps",
        environ=environ,
    )


def _unicode_digit_index(spec, *, pipeline, cuda_available, mps_available, environ):
    """The pre-fix ``str.isdigit`` check: ``cuda:²`` passed validation."""
    if spec in {"cuda:²", "cuda:٣"} and cuda_available and environ["FORCE_CPU"] != "maybe":
        return cd.DeviceDecision(device=spec, accelerated=True, source="x", cpu_opt_in=False)
    return cd.resolve_compute_device(
        spec,
        pipeline=pipeline,
        cuda_available=cuda_available,
        mps_available=mps_available,
        environ=environ,
    )


@pytest.mark.parametrize(
    "mutant", [_cpu_fallback, _force_cpu_forces, _auto_ignores_mps, _unicode_digit_index]
)
def test_planted_python_mutation_is_caught(mutant, bend_side) -> None:
    assert [_python_side(c, resolve=mutant) for c in CASES] != bend_side
