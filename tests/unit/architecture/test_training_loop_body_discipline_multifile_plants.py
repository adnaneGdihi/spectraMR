"""Planted violations for the multi-file loop-body sync gate (NN15).

The loop gate follows calls across the files of the loop package. Each shape a stage can take
when it is moved out of ``_execute_training_loop`` is planted here and must be reported, so a
split that hides a sync behind an import turns the gate red instead of leaving it empty.
"""

from __future__ import annotations

import pytest

from tests.architecture._loop_body_syncs import Scope, scan_sources

pytestmark = pytest.mark.architecture

PKG = "spectramr/pipelines/training/loop"
LOOP = f"{PKG}/execute.py"
STEP = f"{PKG}/step.py"
SCOPES = (Scope("_execute_training_loop", "iteration", LOOP),)

_STAGE = "def run_step(loss):\n    return loss.item()\n"


def _loop(imports: str, body: str) -> str:
    return (
        f"{imports}\n"
        "def _execute_training_loop(pbar, loss, flags):\n"
        f"    for iteration in pbar:\n        {body}\n"
    )


def _scan(loop_src: str, stage_src: str = _STAGE):
    return scan_sources({LOOP: loop_src, STEP: stage_src}, SCOPES)


def _ungated(result) -> list[tuple[str, str]]:
    return [(f.call, f.file) for f in result.findings if f.gate is None]


_RED = {
    "from_import_relative": ("from .step import run_step", "run_step(loss)"),
    "from_import_absolute": (
        "from spectramr.pipelines.training.loop.step import run_step",
        "run_step(loss)",
    ),
    "from_import_aliased": (
        "from spectramr.pipelines.training.loop.step import run_step as go",
        "go(loss)",
    ),
    "module_import_attribute_call": (
        "from spectramr.pipelines.training.loop import step",
        "step.run_step(loss)",
    ),
    "relative_module_import": ("from . import step", "step.run_step(loss)"),
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_an_ungated_sync_in_an_imported_stage_is_red(shape: str) -> None:
    imports, body = _RED[shape]
    result = _scan(_loop(imports, body))
    assert _ungated(result) == [("item()", STEP)]
    assert result.unresolved == []


def test_the_call_site_gate_carries_into_the_stage() -> None:
    loop = _loop("from .step import run_step", "if time_for_eval:\n            run_step(loss)")
    found = _scan(loop).findings
    assert [(f.call, f.gate) for f in found] == [("item()", "eval-interval")]


def test_a_stage_that_returns_stop_ends_the_run() -> None:
    stage = (
        "def run_step(loss, bad):\n    if bad:\n        x = loss.item()\n"
        "        return StepOutcome.STOP\n    return None\n"
    )
    found = _scan(_loop("from .step import run_step", "run_step(loss, 1)"), stage).findings
    assert [(f.call, f.gate) for f in found] == [("item()", "end-of-run")]


def test_a_stage_that_returns_something_else_is_still_per_step() -> None:
    stage = "def run_step(loss, bad):\n    if bad:\n        x = loss.item()\n        return 5\n"
    result = _scan(_loop("from .step import run_step", "run_step(loss, 1)"), stage)
    assert _ungated(result) == [("item()", STEP)]


def test_a_gate_read_off_an_attribute_is_not_a_gate() -> None:
    """``plan.time_for_eval`` is red on purpose: the gate names must stay local variables."""
    loop = _loop("from .step import run_step", "if plan.time_for_eval:\n            run_step(loss)")
    assert _ungated(_scan(loop)) == [("item()", STEP)]


def test_a_family_call_that_matches_no_scanned_file_is_listed() -> None:
    loop = _loop("from spectramr.pipelines.training.loop.gone import run_step", "run_step(loss)")
    result = _scan(loop)
    assert result.findings == []
    assert [u.split(" ", 1)[1] for u in result.unresolved] == [
        "spectramr.pipelines.training.loop.gone.run_step"
    ]


def test_an_import_outside_the_family_is_not_unresolved() -> None:
    result = _scan(_loop("from torch import isfinite", "isfinite(loss)"))
    assert result.unresolved == []


def test_a_stage_two_files_away_is_followed() -> None:
    far = f"{PKG}/far.py"
    sources = {
        LOOP: _loop("from .step import run_step", "run_step(loss)"),
        STEP: "from .far import deep\ndef run_step(loss):\n    return deep(loss)\n",
        far: "def deep(loss):\n    return loss.cpu()\n",
    }
    result = scan_sources(sources, SCOPES)
    assert _ungated(result) == [("cpu()", far)]


def test_a_scope_naming_a_file_that_was_not_scanned_raises() -> None:
    with pytest.raises(LookupError):
        scan_sources({STEP: _STAGE}, SCOPES)


def test_a_sync_planted_in_a_stage_of_the_real_loop_goes_red() -> None:
    """The real loop source plus one planted stage file the loop calls, found through its import."""
    from tests.architecture._fitness_lib import SRC_ROOT, rel
    from tests.architecture._loop_plant import plant_first_in_loop

    path = SRC_ROOT / "pipelines" / "training" / "loop" / "execute.py"
    src = path.read_text(encoding="utf-8")
    planted_loop = plant_first_in_loop(src, "_planted_stage(loss)").replace(
        "from __future__ import annotations\n",
        "from __future__ import annotations\n\n"
        "from spectramr.pipelines.training.loop.planted import _planted_stage\n",
        1,
    )
    assert "import _planted_stage" in planted_loop, "the module header moved; update this plant"
    plant = f"{PKG}/planted.py"
    clean = scan_sources({rel(path): src})
    red = scan_sources(
        {rel(path): planted_loop, plant: "def _planted_stage(loss):\n    return loss.item()\n"}
    )
    assert [f for f in clean.findings if f.gate is None] == []
    assert [(f.call, f.file) for f in red.findings if f.gate is None] == [("item()", plant)]
