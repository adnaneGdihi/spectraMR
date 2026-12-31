"""Radial and spiral items of ``item: scan`` show the patient a Cartesian gradient echo shows."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_noncartesian", reason="needs radial and spiral")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_gridding as gridding
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c

N = 32
# Fat is shifted along the readout, which turns with the spokes, so the images are of water.
ECHO = {"tr_ms": 100, "te_ms": 6, "flip_deg": 40, "fat_suppression": 1.0}
CARTESIAN = {"family": "gradient_echo", **ECHO}
QUIET = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}
SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}
#: The options, and the largest error of the target allowed; measured: see the docs page.
FAMILIES = {
    "radial": ({"family": "radial", "dwell_us": 5.0}, 0.06),
    "golden": ({"family": "radial", "golden_angle": True, "dwell_us": 5.0}, 0.065),
    "half": ({"family": "radial", "half_spokes": True, "dwell_us": 5.0}, 0.05),
    "spiral": ({"family": "spiral", "interleaves": 16}, 0.10),
}


def _item(row, device: str = "cpu", **scanner):
    config = ScannerTwinConfigSchema(
        matrix=N, patients=["brain/tumour"], protocols={"p": row}, protocol_of={"brain": ["p"]},
        scanners={"a": QUIET | scanner},
    )  # fmt: skip
    twin = TwinScanner(config, serves_kspace=True)
    twin.device = torch.device(device)
    return twin.build("p", preset="a", **SEEDS)


def _disc_image(kspace):
    """The image of what both trajectories measure: the disc in the square of k-space."""
    step = torch.arange(N, device=kspace.device) - N // 2
    return ifft2c(kspace * (step[:, None] ** 2 + step**2 <= (N / 2 - 0.5) ** 2))


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_the_target_is_the_object_a_cartesian_echo_shows(name, monkeypatch):
    options, bound = FAMILIES[name]
    calls = []
    grid = gridding._regridded
    monkeypatch.setattr(gridding, "_regridded", lambda *a: calls.append(1) or grid(*a))
    item, want = _item(ECHO | options), _disc_image(_item(CARTESIAN)["target"])
    assert calls, "the adjoint NUFFT did not run"
    error = (_disc_image(item["target"]) - want).norm() / want.norm()
    assert error < bound
    # Mirrored or turned, the same image is far off: the bound tells the orientation.
    for wrong in (want.flip(-1), want.flip(-2), want.mT):
        assert (_disc_image(item["target"]) - wrong).norm() / want.norm() > 3 * bound
    assert (item["input"] - item["target"]).abs().max() < 1e-3 * item["target"].abs().max()
    assert item["target"].shape == (4, N, N) and item["target"].is_complex()


def test_an_accelerated_item_keeps_a_share_of_the_spokes_and_the_full_target():
    row = ECHO | {"family": "radial", "dwell_us": 5.0}
    full, fast = _item(row), _item(row, acceleration=4)
    ratio = fast["mask"].float().mean() / full["mask"].float().mean()
    assert 0.25 < ratio < 0.55  # spokes overlap at the centre
    streaks = ifft2c(fast["input"]).abs() - ifft2c(fast["target"]).abs()
    assert streaks.norm() > 0.1 * ifft2c(fast["target"]).norm()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_cuda_makes_the_cpu_item(name):
    row = ECHO | FAMILIES[name][0]
    host, item = _item(row), _item(row, device="cuda")
    assert item["target"].is_cuda and item["input"].is_cuda
    peak = host["target"].abs().max()
    assert (item["target"].cpu() - host["target"]).abs().max() < 1e-3 * peak


def _datasets(tmp_path, **radial):
    """The training and probe sets of the committed arm, at a small matrix."""
    import yaml

    from spectramr.config.settings import TrainingSettings
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    arm = Path("experiments/inprogress/scanner_twin/scanner_twin_radial_spiral.yaml")
    raw = yaml.safe_load(arm.read_text())
    twin = raw["data"]["scanner_twin"]
    twin |= {"matrix": N, "patients": ["brain/tumour"], "epoch_items": 6}
    twin |= {"train_patients": 2, "probe_patients": 1, "heldout_patients": 1}
    twin["protocols"]["radial"] |= radial
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    data = TrainingSettings.from_yaml(str(path)).data
    plan = SeedPlan(master=7)
    return DatasetInstantiator.create_datasets(data, [], [], None, None, seed_plan=plan)


def test_the_committed_arm_serves_both_families_from_its_yaml(tmp_path, monkeypatch):
    played = set()
    grid = gridding._regridded
    monkeypatch.setattr(
        gridding, "_regridded", lambda s, code, *a: played.add(code.readouts) or grid(s, code, *a)
    )
    train, probe = _datasets(tmp_path)
    items = [probe[i] for i in range(len(probe))]
    assert played == {51, 32}  # the spokes at matrix 32, and the interleaves of the arm
    assert all(item["input"].shape == (1, N, N) for item in items)
    other, _ = _datasets(tmp_path, golden_angle=False)
    assert other.evaluation_digest != train.evaluation_digest
