"""SPEC-LIFECYCLE-001 U9: OODGateRuntime, its refusals and its placement in the director."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
from spectramr.infrastructure.calibration.ood_gate_runtime import (
    OODGateRuntime,
    refuse_gated_test_split,
)

SRC = Path(__file__).resolve().parents[4] / "src" / "spectramr"
_SECTION = {
    "alpha": 0.1, "n": 99, "score": "ndcr", "tie_rule": "ge", "table_sha256": "t",
    "weights_sha256": "w1", "input_sampling": "retrospective", "transform_signature": "s1",
}  # fmt: skip


def _gate() -> ConformalOODGate:
    return ConformalOODGate(0.1, None).fit(torch.linspace(0.01, 0.05, 30, dtype=torch.float64), None)


def _volume(scale: float, slices: int = 2):
    g = torch.Generator().manual_seed(0)
    y = torch.randn(slices, 1, 2, 4, 4, dtype=torch.complex64, generator=g)
    return [(y[i], y[i] * scale, torch.ones(4, 4)) for i in range(slices)]


def _observe(rt: OODGateRuntime, fid: str, scale: float) -> None:
    for y, k, m in _volume(scale):
        rt.observe(fid, k, y, m)


def test_abstain_drops_the_rejected_volume_and_writes_a_decision_row(tmp_path):
    rt = OODGateRuntime(_gate(), "abstain")
    _observe(rt, "good", 1.0)  # score 0: inside the calibration range
    _observe(rt, "bad", 1.5)  # score 0.5: above every calibration score
    rows = rt.decide_all()
    assert {r.case_id: (r.verdict, r.action) for r in rows} == {
        "bad": ("reject", "abstained"),
        "good": ("accept", "model"),
    }
    assert rt.abstained() == ["bad"]
    written = json.loads(rt.write_decisions(tmp_path).read_text())
    assert [r["case_id"] for r in written] == ["bad", "good"]
    prov = rt.provenance()
    assert prov["actions"] == {"abstained": 1, "model": 1} and prov["on_reject"] == "abstain"


def test_flag_only_keeps_every_volume():
    rt = OODGateRuntime(_gate(), "flag_only")
    _observe(rt, "bad", 1.5)
    assert [r.action for r in rt.decide_all()] == ["flagged"]
    assert rt.abstained() == []


def test_slice_sums_pool_into_one_volume_score():
    one, two = OODGateRuntime(_gate(), "flag_only"), OODGateRuntime(_gate(), "flag_only")
    (y, k, m) = _volume(1.5, 1)[0]
    one.observe("f", k, y, m)
    two.observe("f", k, y, m)
    two.observe("f", k, y, m)  # a repeated identical slice keeps the ratio
    assert one.decide_all()[0].score == pytest.approx(two.decide_all()[0].score, rel=1e-6)


def test_unknown_on_reject_and_a_grouped_gate_raise():
    with pytest.raises(ConfigurationError, match="on_reject"):
        OODGateRuntime(_gate(), "classical_sense")
    from spectramr.config.schemas.ood_gate import OODGroupingConfig

    grouped = ConformalOODGate(0.1, OODGroupingConfig(by="field_strength", bins={"a": (0.0, 9.0)}))
    with pytest.raises(ConfigurationError, match="field strength"):
        OODGateRuntime(grouped, "abstain")


def test_decide_before_observe_raises():
    with pytest.raises(ConfigurationError, match="no volume"):
        OODGateRuntime(_gate(), "abstain").decide_all()


def test_a_batch_without_the_kept_measurement_raises_naming_the_knob():
    rt = OODGateRuntime(_gate(), "abstain")
    with pytest.raises(ValueError, match="keep_measurement"):
        rt.observe_batch("f", torch.zeros(1, 2, 4, 4), {}, None)


# --- refusals at predict (the U2 half is in test_ood_gate_stamps.py) ---------------------------
def test_infer_test_split_refuses_a_gated_checkpoint_when_required():
    with pytest.raises(ConfigurationError, match="test-split"):
        refuse_gated_test_split(_SECTION)


def test_infer_test_split_allows_an_ungated_checkpoint():
    refuse_gated_test_split(None)


def _director_calls() -> tuple[list[int], int, int]:
    tree = ast.parse((SRC / "pipelines" / "infer_director.py").read_text())
    fn = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "run_infer_through_director")
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For) and "feed" in ast.dump(n.iter))
    write_all = next(
        n.lineno for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "write_all"
    )
    gate = [
        n.lineno for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "decide_all"
    ]
    return gate, loop.end_lineno, write_all


def test_the_director_loop_has_a_slice_loop_before_write_all():
    _, loop_end, write_all = _director_calls()
    assert loop_end < write_all  # characterization: the seam the gate must sit in


def test_gate_decision_sits_in_the_director_between_the_loop_and_write_all():
    gate, loop_end, write_all = _director_calls()
    assert [ln for ln in gate if loop_end < ln < write_all], (
        "no decide_all between loop and write_all"
    )


# --- rule 26: one construction site -------------------------------------------------------------
def _construction_sites(sources: dict[str, str]) -> list[tuple[str, str]]:
    """``(file, enclosing function)`` for every ``ConformalOODGate(...)`` call."""
    found = []
    for name, text in sources.items():
        for fn in (n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)):
            for c in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                if getattr(c.func, "id", getattr(c.func, "attr", "")) == "ConformalOODGate":
                    found.append((name, fn.name))
    return found


def test_construction_scanner_sees_a_planted_second_site():
    one = {"a.py": "def run():\n    return ConformalOODGate(0.1, None)\n"}
    two = {**one, "b.py": "def f():\n    return mod.ConformalOODGate(0.1, None)\n"}
    assert _construction_sites(one) == [("a.py", "run")]
    assert len(_construction_sites(two)) == 2


def test_exactly_one_conformal_ood_gate_construction_site_in_src():
    files = {
        p.relative_to(SRC).as_posix(): p.read_text()
        for p in SRC.rglob("*.py")
        if "_proto" not in p.name and "_prototypes" not in p.parts
    }
    sites = _construction_sites(files)
    assert len(sites) == 1 and sites[0][1] == "run", sites


# --- U9 fallback: the registered model ----------------------------------------------------------
def test_classical_sense_resolves_through_the_model_registry_from_a_cold_import():
    code = (
        "from spectramr.models.registry import MODEL_REGISTRY;"
        "from spectramr.models.init_registry import populate_model_registry;"
        "populate_model_registry();"
        "print('classical_sense' in MODEL_REGISTRY)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_fresh_runtime_shares_the_gate_and_no_volume():
    """Two runs that name their volume alike, as a live session does, must not pool their sums."""
    first = OODGateRuntime(_gate(), "abstain")
    _observe(first, "same", 1.0)
    first.decide_all()
    second, alone = first.fresh(), OODGateRuntime(_gate(), "abstain")
    with pytest.raises(ConfigurationError, match="observed no volume"):
        second.decide_all()
    for rt in (second, alone):
        _observe(rt, "same", 0.01)
    assert second.decide_all() == alone.decide_all()
    _observe(first, "same", 0.01)
    assert first.decide_all() != alone.decide_all()
