"""A scan world model proposes the object and the settings; the k-space says which proposal is probable.
The model here is untrained, so its proposals are bad: the way through is what is tested."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from spectramr.cli.app import main
from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import SeedPlan, install_plan
from tests.unit.infrastructure.physics._small_scanner import N
from tests.unit.pipelines._tensor_arm import saved
from tests.unit.pipelines.test_fit_scanner import SETTINGS, session

ARM = "experiments/inprogress/scanner_twin/scan_world_model.yaml"


def world(folder: Path) -> Path:
    """An untrained checkpoint of the committed arm, cut to the scans and size of ``session``."""
    raw = yaml.safe_load(Path(ARM).read_text())
    del raw["config_version"]
    twin = raw["data"]["scanner_twin"]
    twin |= {"matrix": N, "n_coils": 3, "protocol_of": {"brain": list(SETTINGS)}}
    twin["protocols"] = {n: {"tr_ms": 500, "te_ms": 15, "ideal_spoiling": True} for n in SETTINGS}
    raw["data"]["domain"]["target_channels"] = 2
    raw["model"] |= {"in_channels": 2, "out_channels": 2}
    raw["model"]["model_kwargs"] |= {
        "num_coils": 3, "image_size": [N, N], "patch_size": 8, "width": 32, "depth": 1, "heads": 2,
    }  # fmt: skip
    config = TrainingSettings.model_validate(raw)
    install_plan(SeedPlan.from_settings(config))
    torch.manual_seed(0)
    return saved(config, folder / "run")


def test_the_proposals_are_fitted_and_ranked(tmp_path, monkeypatch):
    command = [
        "fit-scanner", "-i", str(session(tmp_path, maps=False)), "--device", "cpu", "--fit", "b1",
        "--world-model", str(world(tmp_path)),
    ]  # fmt: skip
    assert main([*command, "-o", str(tmp_path / "stated")]) == 0
    (only,) = json.loads((tmp_path / "stated" / "fit.json").read_text())["proposals"]
    assert only["probability"] == pytest.approx(1.0) and "settings" not in only
    assert "scan world model" in only["object"]

    # The settings an untrained network draws are mostly unplayable, so they are planted here.
    from spectramr.pipelines import fit_proposals

    drawn = fit_proposals.scan_world_candidates
    timing = torch.tensor(
        [[[0.5, 0.03, 0.0, 1.57]], [[0.2, 0.01, 0.0, 0.5]], [[0.001, 0.03, 0.0, 1.57]]]
    )

    def planted(*args, **kwargs):
        found = drawn(*args, **kwargs)
        for one, row in zip(found, timing, strict=True):
            one.settings[:, :4], one.settings[:, 11] = row, 0.01
            one.settings[:, 4] = 0.0  # b value
        return found

    monkeypatch.setattr(fit_proposals, "scan_world_candidates", planted)
    out = tmp_path / "drawn"
    assert main([*command, "-o", str(out), "--draws", "3", "--contrasts", "se"]) == 0
    first, second, third = json.loads((out / "fit.json").read_text())["proposals"]
    assert first["probability"] + second["probability"] == pytest.approx(1.0)
    assert first["settings"]["se"]["TR_ms"] == pytest.approx(500.0)
    assert "left_out" in third and "probability" not in third


def test_a_checkpoint_of_another_arm_is_refused(tmp_path):
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.pipelines.fit_proposals import Proposer
    from tests.unit.data._session_files import tiny_arm

    path = saved(tiny_arm(), tmp_path / "run")
    with pytest.raises(ConfigurationError, match="scan_world"):
        Proposer(path)(session(tmp_path), 0, torch.device("cpu"))
