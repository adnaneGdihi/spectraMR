"""The M4Raw items: what is left out, what is changed, and that the solver undoes the change."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from spectramr_io import solvers

from spectramr.data.index.solver_items_index import build_solver_items_index
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from tests.utils.h5py_oracle import h5py

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data/build_m4raw_solver_items.py"
SPEC = importlib.util.spec_from_file_location("build_m4raw_solver_items", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)
import m4raw_slices  # noqa: E402  # ty: ignore[import-not-found]
from solver_phantom import (  # noqa: E402  (the script puts its folder on the path)  # ty: ignore[import-not-found]
    coil_maps,
    ellipse,
)

SIZE = (64, 48)


@pytest.fixture(scope="module")
def slices() -> torch.Tensor:
    """``(2 slices, 3 repetitions, 4 coils, H, W)`` of a noisy object, one global phase per repetition."""
    maps, objects = coil_maps(64, 4)[..., 8:56], []
    for tilt in (0.1, -0.1):
        image = ellipse(64, tilt, 0.05, 0.6, 0.5) + ellipse(64, 0.3, -tilt, 0.2, 0.1)
        objects.append(image[:, 8:56])
    images = torch.from_numpy(maps * np.stack(objects)[:, None])
    turn = torch.polar(torch.ones(3), torch.tensor([0.0, 0.7, -0.4])).to(torch.complex128)
    k = fft2c(images)[:, None] * turn[:, None, None, None]
    noise = torch.randn(k.shape, dtype=k.dtype, generator=torch.Generator().manual_seed(0))
    return (k + 0.02 * noise).to(torch.complex64)


@pytest.fixture(autouse=True)
def small(monkeypatch) -> None:
    monkeypatch.setattr(m4raw_slices, "CALIBRATION", 24)
    monkeypatch.setattr(build, "CENTRE", 8)


def _made(kind: str, slices: torch.Tensor) -> dict:
    return build.KINDS[kind][0](slices, np.random.default_rng(0))


def _arrays(item: dict, *names: str) -> dict[str, torch.Tensor]:
    return {n: torch.as_tensor(np.asarray(item["arrays"][n][0]), dtype=None) for n in names}


def _error(image: torch.Tensor, item: dict) -> float:
    truth = item["references"]["image"][0]
    return float((image.abs() - truth).square().sum() / truth.square().sum())


@pytest.mark.parametrize("kind", ["lattice", "calibrated", "points", "temporal"])
def test_a_measured_kind_only_leaves_samples_out(slices, kind) -> None:
    assert build.KINDS[kind][1] is False
    item = _made(kind, slices)
    mask = item["arrays"]["mask"][0]
    first = slices[0] if kind == "temporal" else slices[0, 0]
    mask = mask[:, None] if kind == "temporal" else mask
    # The temporal kind also turns each repetition by one constant, which no magnitude shows.
    assert torch.allclose(item["data"].abs(), first.abs() * mask, rtol=1e-5)
    assert torch.equal(item["data"][0], (first * mask)[0])
    share = {"lattice": 0.5, "calibrated": 0.5 + 4 / 48, "points": build.SHARE, "temporal": 0.5}[
        kind
    ]
    assert float(mask.mean()) == pytest.approx(share, abs=0.01)


def test_the_points_also_state_a_root_sum_of_squares(slices) -> None:
    references = _made("points", slices)["references"]
    assert torch.equal(references["rss"][0], references["image"][0].abs())
    assert references["rss"][1:] == ("a.u.", "coil_rss")


def test_the_calibrated_block_lies_about_the_centre(slices) -> None:
    lines = _made("calibrated", slices)["arrays"]["mask"][0][0]
    assert torch.equal(lines.nonzero()[lines.nonzero() % 2 == 1], torch.arange(21, 28, 2))


def test_one_coil_states_the_probability_and_the_noise_of_its_points(slices) -> None:
    assert build.KINDS["one_coil"][1] is False
    item = _made("one_coil", slices)
    mask, chance = (item["arrays"][n][0] for n in ("mask", "probability"))
    assert float(chance.mean()) == pytest.approx(build.SHARE, abs=1e-6)
    assert float(chance.min()) > 0 and float(chance.max()) <= 1
    # Independent draws: the count varies about its mean by at most a few sqrt(sum p (1 - p)).
    spread = float((chance * (1 - chance)).sum()) ** 0.5
    assert abs(float((mask - chance).sum())) < 4 * spread
    coil = int(slices[0, 0].abs().square().sum((-2, -1)).argmax())
    whole = slices[0, 0, coil] / m4raw_slices.noise_std(slices[0, 0, coil])
    assert torch.allclose(item["data"][0], whole * mask, rtol=1e-5)
    assert m4raw_slices.noise_std(whole) == pytest.approx(1, rel=1e-5)
    images = [
        solvers.solve(
            "vdamp",
            item["data"],
            mask=mask,
            arrays={"probability": p.float()},
            noise_std=1.0,
        ).image
        for p in (chance, chance.flip(0).roll(9, 1))
    ]
    assert _error(images[0], item) < 0.02 < _error(images[1], item)


def test_the_reference_aligns_the_phases_of_the_repetitions(slices) -> None:
    maps = m4raw_slices.coil_maps_of(slices[0, 1])
    whole, one = (
        m4raw_slices.mean_image(slices[0, 1:], maps),
        m4raw_slices.combined(slices[0, 1], maps).abs(),
    )
    inside = one > 0.5
    assert float((whole[inside] / one[inside]).median()) == pytest.approx(1, abs=0.02)


def test_the_solvers_undo_the_shift_the_shot_phase_and_the_ghost(slices) -> None:
    item = _made("sms", slices)
    given = _arrays(item, "shifts")
    wrong = {"shifts": torch.tensor([0.5, 0.0])}
    maps = item["arrays"]["maps"][0]
    got, bad = (
        solvers.solve(
            "sms_sense",
            item["data"],
            mask=torch.ones(SIZE),
            maps=maps,
            map_sets=True,
            arrays=a,
            mu=1e-3,
        )
        for a in (given, wrong)
    )
    assert _error(got.image, item) < 0.05 < 0.3 < _error(bad.image, item)

    item = _made("shots", slices)
    full, maps = torch.ones(SIZE[::-1]), item["arrays"]["maps"][0].contiguous()
    shot = {"shot": item["arrays"]["shot"][0].float()}
    plain = _error(
        solvers.solve("cg_sense", item["data"], mask=full, maps=maps, mu=1e-3).image, item
    )
    muse = solvers.solve("muse", item["data"], mask=full, maps=maps, shots=2, mu=1e-3, arrays=shot)
    assert _error(muse.image, item) < 0.5 * plain

    item = _made("ghost", slices)
    k = solvers.solve("epi_ghost", item["data"], arrays=_arrays(item, "reference")).outputs
    maps = item["arrays"]["maps"][0]
    fixed, ghosted = (
        (ifft2c(x) * maps.conj()).sum(0) / maps.abs().square().sum(0).clamp_min(0.01)
        for x in (k["kspace"], item["data"])
    )
    assert _error(fixed, item) < 0.1 * _error(ghosted, item)
    slope = item["references"]["phase_slope"][0]
    assert torch.allclose(k["phase_slope"], slope.to(torch.float32), atol=2e-3)


def test_the_frames_of_the_shots_add_up_to_the_shots(slices) -> None:
    apart, together = _made("shot_frames", slices), _made("shots", slices)
    assert torch.equal(apart["data"].sum(0), together["data"])
    assert torch.equal(apart["arrays"]["mask"][0].sum(0), torch.ones(SIZE[::-1]))


def test_the_script_reads_the_files_and_marks_what_it_changed(tmp_path) -> None:
    source = tmp_path / "in"
    source.mkdir()
    rng = np.random.default_rng(0)
    objects = coil_maps(256, 4) * ellipse(256, 0, 0, 0.6, 0.5)
    kspace = fft2c(torch.from_numpy(objects)).numpy()
    for contrast in ("T1", "T2"):
        for rep in (1, 2, 3):
            noisy = kspace + 0.01 * rng.standard_normal((2, *kspace.shape))
            with h5py.File(source / f"s_{contrast}0{rep}.h5", "w") as f:
                f["kspace"] = noisy.astype(np.complex64)
    for kind, simulated in (("lattice", False), ("sms", True)):
        manifest = tmp_path / f"{kind}.json"
        argv = ["--kind", kind, "--source", str(source), "--slices", "0", "1"]
        build.main([*argv, "--out", str(tmp_path / kind), "--manifest", str(manifest)])
        records = build_solver_items_index(manifest)
        assert [r["solver_item"].simulated for r in records] == [simulated] * 2
        assert np.load(records[0]["primary_path"]).shape == (4, 256, 192)


def test_a_folder_without_three_repetitions_is_refused(tmp_path) -> None:
    argv = ["--kind", "sms", "--source", str(tmp_path), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="three repetitions"):
        build.main([*argv, "--manifest", str(tmp_path / "m.json")])
