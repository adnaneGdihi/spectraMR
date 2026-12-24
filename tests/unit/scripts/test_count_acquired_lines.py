"""``scripts/kspace_filling/count_acquired_lines.py``: the core-fit threshold and the volumes it flags, on planted volumes.

The arm is a small density_nested ladder on a non-square 48x80 plane (phase-encode on columns),
whose top rung keeps 10 of 80 lines around a 7-line ACS core: ``round(10 * n / 80) >= 7`` first
holds at n = 53. Volumes acquire 80, 53, 52 and 40 columns, so the last two must be flagged and
the threshold itself must not. The threshold is cross-checked against ``core_budget_defect``,
the rule the training-time gate applies.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from spectramr.infrastructure.physics.sampling.native_spec import masks
from tests.utils import h5_fixture as h5fx
from tests.utils import manifest_v1 as mv1

core_budget_defect = masks.core_budget_defect

SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "count_acquired_lines.py"
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("count_acquired_lines", SCRIPT)
cal = importlib.util.module_from_spec(SPEC)
sys.modules["count_acquired_lines"] = cal
SPEC.loader.exec_module(cal)

PLANE = (48, 80)
THRESHOLD = 60  # round(10 * 60 / 80) = 8 keeps the 7-line core and a line beyond it


def _arm_doc(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    doc = {
        "model": {"model_type": "kspace_cold_diffusion", "in_channels": 2},
        "training": {"diffusion": {"timesteps": 4}},
        "undersampling": {
            "acceleration_type": "density_nested",
            "base_acceleration": 1.0,
            "max_acceleration": 8.0,
            "center_fraction": 0.1,
            "min_center_fraction": 0.075,
            "acceleration_range": [1.0, 2.0, 4.0, 8.0],
            "mask_direction": "phase",
            "schedule_type": "step",
            "schedule_steps": 4,
            "enable_dynamic_mask": True,
            "mask_seed": 42,
        },
        "data": {
            "dataset_type": "kspace",
            "sampling": {"patch_size": [*PLANE, 1]},
            "acquisition": {"phase_encode_axis": -1, "acquired_pe_lines": "measured"},
            "source": {"root": str(tmp_path)},
        },
    }
    doc["data"].update(extra)
    return doc


def _volume(path: Path, acquired: int, width: int = PLANE[1]) -> None:
    rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
    k = (
        rng.standard_normal((3, 2, PLANE[0], width))
        + 1j * rng.standard_normal((3, 2, PLANE[0], width))
    ).astype(np.complex64)
    k[..., acquired:] = 0
    with h5fx.File(path, "w") as fh:
        fh["kspace"] = k


def _sid(name: str) -> str:
    """A ten-digit M4Raw session standing for a volume name (the crate profile wants one)."""
    return f"20220610{sum(map(ord, name)) % 100:02d}"


def _stem(name: str) -> str:
    return f"{_sid(name)}_T101"


def _m4raw_manifest(root: Path, counts: dict[str, int], widths, split: str, out: Path) -> Path:
    def writer(path: Path) -> None:
        name = next(n for n in counts if _sid(n) == path.stem[:10])
        _volume(path, counts[name], (widths or {}).get(name, PLANE[1]))

    spec = [(split, _sid(n), "T1", 1) for n in counts]
    return mv1.build_m4raw_manifest(root, spec, writer=writer, out=out)


def _tree(tmp_path: Path, counts: dict[str, int], widths: dict[str, int] | None = None) -> Path:
    assert len({_sid(n) for n in counts}) == len(counts)
    manifest = _m4raw_manifest(tmp_path, counts, widths, "train", tmp_path / "train.json")
    doc = _arm_doc(tmp_path)
    doc["data"]["source"]["index_path"] = str(manifest)
    arm = tmp_path / "arm.yaml"
    arm.write_text(yaml.safe_dump(doc))
    return arm


def test_threshold_is_the_smallest_count_the_production_rule_accepts(tmp_path: Path) -> None:
    t = cal.core_fit_threshold(_arm_doc(tmp_path), PLANE)
    assert t["threshold"] == THRESHOLD and (t["n_core"], t["top_kept"], t["num_lines"]) == (
        7,
        10,
        80,
    )
    top = torch.tensor([t["top_kept"]])
    assert core_budget_defect(t["n_core"], top, t["num_lines"], THRESHOLD, strict=True) is None
    assert core_budget_defect(t["n_core"], top, t["num_lines"], THRESHOLD - 1, strict=True) is not None


def test_a_core_that_never_fits_has_no_threshold(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.validation.witness.checks import (
        schedule_certification_common as common,
    )

    def refuse(n: int, plane: tuple[int, int]) -> None:
        raise ValueError("core does not fit")

    stub = SimpleNamespace(check_core_budget=refuse, max_accel=8.0)
    monkeypatch.setattr(common, "build_process_from_config", lambda doc: stub)
    monkeypatch.setattr(cal, "_budget_terms", lambda *args: {"n_core": None, "top_kept": None})
    t = cal.core_fit_threshold(_arm_doc(tmp_path), PLANE)
    assert t["threshold"] is None and "does not fit" in t["note"]


def test_an_arm_with_no_mask_ladder_is_refused(tmp_path: Path) -> None:
    doc = _arm_doc(tmp_path)
    doc["model"]["model_type"] = "complex_unet"
    with pytest.raises(SystemExit, match="no k-space mask process"):
        cal.core_fit_threshold(doc, PLANE)


def test_volumes_below_the_threshold_are_flagged_and_the_threshold_itself_is_not(
    tmp_path: Path, capsys
) -> None:
    arm = _tree(tmp_path, {"full": 80, "edge": THRESHOLD, "short": THRESHOLD - 1, "poor": 40})
    out = tmp_path / "r.json"
    assert cal.main(["--arm", str(arm), "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert [(r["volume"], r["acquired"]) for r in report["below_threshold"]] == [
        (_stem("poor"), 40),
        (_stem("short"), 59),
    ]
    assert report["splits"]["train"]["min"] == 40 and report["count_is_exact"] is True
    assert f"BELOW train {_stem('poor')}: 40 < 60" in capsys.readouterr().out


def test_a_clean_cohort_exits_zero(tmp_path: Path) -> None:
    arm = _tree(tmp_path, {"a": 80, "b": 70, "c": THRESHOLD})
    assert cal.main(["--arm", str(arm)]) == 0


def test_a_volume_of_another_extent_is_scaled_to_the_served_plane(tmp_path: Path) -> None:
    arm = _tree(
        tmp_path, {"wide_ok": 120, "wide_short": 118}, widths={"wide_ok": 160, "wide_short": 160}
    )
    out = tmp_path / "r.json"
    assert cal.main(["--arm", str(arm), "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert [r["volume"] for r in report["below_threshold"]] == [_stem("wide_short")]
    assert report["count_is_exact"] is False


def test_percentiles_interpolate() -> None:
    assert cal.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert cal.percentile([0.0, 10.0], 25) == 2.5
    with pytest.raises(ValueError):
        cal.percentile([], 50)


def test_the_served_plane_prefers_the_crop_over_the_patch(tmp_path: Path) -> None:
    doc = _arm_doc(tmp_path, processing={"image_domain_crop_or_pad": [320, 320]})
    assert cal.served_plane(doc, None) == (320, 320)
    assert cal.served_plane(doc, [64, 96]) == (64, 96)
    assert cal.served_plane(_arm_doc(tmp_path), None) == PLANE


def _record_installs(monkeypatch) -> list:
    """Stub the run plan's two production calls and record what the script installed."""
    from spectramr.core import seeding

    installed: list = []
    monkeypatch.setattr(seeding.SeedPlan, "from_settings", staticmethod(lambda s: ("plan", s)))
    monkeypatch.setattr(seeding, "install_plan", installed.append)
    return installed


def test_delivered_counts_what_the_loader_serves(tmp_path: Path, monkeypatch) -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd

    k = torch.ones(2, 2, *PLANE)
    k[0, ..., 60:] = 0
    k[1, ..., 53:] = 0
    batch = {"input": k, "file_id": ["a", "b"]}
    settings = object()
    monkeypatch.setattr(TrainingSettings, "from_yaml", staticmethod(lambda path: settings))
    installed = _record_installs(monkeypatch)
    monkeypatch.setattr(dpd.DataPipelineDirector, "__init__", lambda self, ctx: None)
    monkeypatch.setattr(dpd.DataPipelineDirector, "build_dataloaders", lambda self: ([batch], None))
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.context.BuilderContext", lambda config: None
    )
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.directors.test_split.declares_test_set",
        lambda settings: False,
    )
    records = cal.delivered_records("arm.yaml", -1, None)
    assert records == [("train", "a", 60, 80), ("train", "b", 53, 80)]
    # The plane's shuffle draws from the installed plan; a script process has to install it.
    assert installed == [("plan", settings)]


def test_delivered_covers_the_declared_test_split(tmp_path: Path, monkeypatch) -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd
    from spectramr.infrastructure.builders.directors import test_split

    k = torch.ones(1, 2, *PLANE)
    k[..., 40:] = 0
    monkeypatch.setattr(TrainingSettings, "from_yaml", staticmethod(lambda path: object()))
    _record_installs(monkeypatch)
    monkeypatch.setattr(dpd.DataPipelineDirector, "__init__", lambda self, ctx: None)
    monkeypatch.setattr(dpd.DataPipelineDirector, "build_dataloaders", lambda self: (None, None))
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.context.BuilderContext", lambda config: None
    )
    monkeypatch.setattr(test_split, "declares_test_set", lambda settings: True)
    monkeypatch.setattr(
        test_split, "build_test_loader", lambda settings, **kw: [{"input": k, "file_id": ["t"]}]
    )
    assert cal.delivered_records("arm.yaml", -1, None) == [("test", "t", 40, 80)]


def test_the_raw_census_covers_the_declared_test_split(tmp_path: Path) -> None:
    arm = _tree(tmp_path, {"a": 80})
    doc = yaml.safe_load(arm.read_text())
    test_manifest = _m4raw_manifest(
        tmp_path / "held_out", {"held": 40}, None, "test", tmp_path / "test.json"
    )
    doc["data"]["source"]["test_index_path"] = str(test_manifest)
    arm.write_text(yaml.safe_dump(doc))
    out = tmp_path / "r.json"
    assert cal.main(["--arm", str(arm), "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert [(r["split"], r["volume"]) for r in report["below_threshold"]] == [
        ("test", _stem("held"))
    ]
