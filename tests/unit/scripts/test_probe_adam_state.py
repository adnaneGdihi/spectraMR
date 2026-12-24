"""``scripts/kspace_filling/probe_adam_state.py``: a planted ZeRO optimizer state with known per-parameter gradient RMS.

One parameter never receives a gradient (``exp_avg_sq`` zero), one gate and one gamma receive a
small one. The probe must call the first unreached, group the others by name, and read an
unfamiliar layout as UNSUPPORTED rather than crash.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "probe_adam_state.py"
SPEC = importlib.util.spec_from_file_location("probe_adam_state", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
sys.modules["probe_adam_state"] = probe
SPEC.loader.exec_module(probe)

NAMES = {
    "blocks.0.attn_gamma.gamma": 4,
    "blocks.0.gate": 4,
    "blocks.0.attention.inner.w": 4,
    "head.weight": 4,
    "dead.weight": 4,
}


def _osd(rms: dict[str, float]) -> dict:
    mapping, v, m, start = {}, [], [], 0
    for name, numel in NAMES.items():
        mapping[name] = SimpleNamespace(start=start, numel=numel)
        v.append(torch.full((numel,), rms[name] ** 2))
        m.append(torch.full((numel,), rms[name] * 0.5))
        start += numel
    return {
        "param_slice_mappings": [mapping],
        "base_optimizer_state": [{"exp_avg_sq": torch.cat(v), "exp_avg": torch.cat(m)}],
    }


RMS = {
    "blocks.0.attn_gamma.gamma": 1e-6,
    "blocks.0.gate": 1e-6,
    "blocks.0.attention.inner.w": 1e-3,
    "head.weight": 1e-2,
    "dead.weight": 0.0,
}


def test_groups_and_unreached_are_read_from_the_state() -> None:
    rows = probe.rows_of(_osd(RMS), eps=1e-4)
    assert {k: len(v) for k, v in rows.items()} == {
        "gamma": 1,
        "gate": 1,
        "attention_inner": 1,
        "other": 2,
    }
    assert [n for n, g, _ in rows["other"] if g == 0.0] == ["dead.weight"]
    gamma = rows["gamma"][0]
    assert gamma[1] == pytest.approx(1e-6, rel=1e-4)


def test_throttle_fraction_is_small_for_a_gradient_far_below_eps() -> None:
    lines = probe.format_rows("f.pt", probe.rows_of(_osd(RMS), 1e-4), 1e-4)
    gamma_line = next(line for line in lines if "gamma: blocks.0.attn_gamma.gamma" in line)
    assert "frac=0.010" in gamma_line
    table = next(line for line in lines if line.startswith("other"))
    assert table.split()[2] == "1"  # one unreached parameter in the group


def test_probe_reads_a_saved_file_and_reports_an_unknown_layout(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.pt", tmp_path / "bad.pt"
    torch.save({"optimizer_state_dict": _osd(RMS)}, good)
    torch.save({"optimizer_state_dict": {"something_else": 1}}, bad)
    assert any(line.startswith("gamma") for line in probe.probe(str(good), 1e-4))
    assert "UNSUPPORTED" in probe.probe(str(bad), 1e-4)[0]
    assert probe.main([str(bad)]) == 1


BEST = Path("arm/checkpoints/deepspeed/generator/best")


def test_a_glob_pattern_expands_to_the_rank_files_sorted(tmp_path: Path) -> None:
    best = tmp_path / BEST
    best.mkdir(parents=True)
    # Neither creation nor reverse-creation order is sorted, so directory order cannot pass by luck.
    for name in (
        "zero_pp_rank_1_mp_rank_00_optim_states.pt",
        "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "zero_pp_rank_2_mp_rank_00_optim_states.pt",
    ):
        torch.save({"optimizer_state_dict": _osd(RMS)}, best / name)
    (best / "mp_rank_00_model_states.pt").touch()
    files, errors = probe.expand([f"{best}/*optim_states.pt"])
    assert errors == []
    assert [Path(f).name for f in files] == [
        "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "zero_pp_rank_1_mp_rank_00_optim_states.pt",
        "zero_pp_rank_2_mp_rank_00_optim_states.pt",
    ]
    assert probe.main([f"{best}/*optim_states.pt"]) == 0


def test_a_zero_match_names_the_pattern_and_lists_the_directory(tmp_path: Path, capsys) -> None:
    best = tmp_path / BEST
    best.mkdir(parents=True)
    (best / "optim_state_rank0.bin").touch()
    pattern = f"{best}/*optim_states.pt"
    assert probe.main([pattern]) == 2
    err = capsys.readouterr().err
    assert pattern in err and "optim_state_rank0.bin" in err


def test_a_missing_best_dir_points_at_the_step_checkpoints(tmp_path: Path) -> None:
    gen = tmp_path / BEST.parent
    (gen / "step_00015000").mkdir(parents=True)
    (gen / "latest").write_text("step_00015000")
    _, errors = probe.expand([f"{gen}/best/*optim_states.pt"])
    assert "best/ does not exist" in errors[0] and "step_00015000, latest" in errors[0]


def test_a_missing_arm_dir_names_the_results_root(tmp_path: Path) -> None:
    root = tmp_path / "campaigns" / "pilot"
    (root / "other_arm").mkdir(parents=True)
    pattern = f"{root}/arm_x/checkpoints/deepspeed/generator/best/*optim_states.pt"
    _, errors = probe.expand([pattern, str(root / "plain_missing.pt")])
    assert len(errors) == 2
    assert f"{root}/arm_x/ does not exist; {root}/ contains: other_arm/" in errors[0]
