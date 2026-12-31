"""The simulated reconstruction items: the solver recovers the object each one says it holds."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from spectramr_io import solvers

from spectramr.data.index.solver_items_index import build_solver_items_index

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data/build_simulated_recon_items.py"
SPEC = importlib.util.spec_from_file_location("build_simulated_recon_items", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


@pytest.mark.parametrize("kind", build.KINDS)
def test_a_build_is_repeatable_and_every_item_is_marked(tmp_path, kind) -> None:
    data = []
    for run in ("a", "b"):
        manifest = tmp_path / f"{run}.json"
        argv = ["--kind", kind, "--out", str(tmp_path / run), "--manifest", str(manifest)]
        build.main([*argv, "--items", "1"])
        (record,) = build_solver_items_index(manifest)
        assert record["solver_item"].simulated
        data.append(np.load(record["primary_path"]))
    assert np.array_equal(*data)


def test_every_frame_samples_the_centre_and_a_fourth_of_the_columns() -> None:
    mask = build.frames(np.random.default_rng(0))["arrays"]["mask"][0]
    lines = mask[:, 0]
    assert (mask == lines[:, None]).all() and (lines[:, 44:52] == 1).all()
    outside = np.delete(lines, np.arange(44, 52), axis=1)
    assert (outside.sum(1) == 22).all() and (outside[0] != outside[1]).any()


def test_each_strip_coil_sees_a_quarter_and_pils_reads_it() -> None:
    item = build.strips(np.random.default_rng(0))
    maps, image = item["arrays"]["maps"][0], item["references"]["image"][0]
    assert np.allclose((np.abs(maps) ** 2).sum(0), 1)
    assert ((np.abs(maps[:, 0]) > 1e-12).sum(1) <= 96 / 4).all()
    data = torch.from_numpy(item["data"].astype(np.complex64))
    mask = torch.from_numpy(item["arrays"]["mask"][0]).float()

    def error(centres: torch.Tensor | None) -> float:
        given = None if centres is None else {"centres": centres}
        coils = solvers.solve("pils", data, mask=mask, arrays=given).outputs["coil_images"]
        off = (coils.numpy() * maps.conj()).sum(0) - image
        return float((np.abs(off) ** 2).sum() / (np.abs(image) ** 2).sum())

    true = torch.arange(8) * 12.0 + 6
    assert error(None) < 0.05 and error(true) < 0.05 < 0.5 < error(true.flip(0))


def test_the_interleaved_columns_move_by_one_a_frame_and_unfold_reads_them() -> None:
    item = build.interleaved(np.random.default_rng(0))
    lines = item["arrays"]["mask"][0][:, 0]
    assert (lines.sum(1) == 48).all() and np.array_equal(lines[1], np.roll(lines[0], 1))
    maps, image = item["arrays"]["maps"][0], item["references"]["image"][0]
    data = torch.from_numpy(item["data"].astype(np.complex64))
    mask = torch.from_numpy(item["arrays"]["mask"][0]).float()

    def error(series: torch.Tensor) -> float:
        got = (build.ifft2c(series).numpy() * maps.conj()).sum(1)
        return float((np.abs(got - image) ** 2).sum() / (np.abs(image) ** 2).sum())

    kspace = solvers.solve("unfold", data, mask=mask).outputs["kspace"]
    assert error(kspace) < 0.1 * error(2 * data)


def test_the_spokes_of_all_states_and_frames_differ() -> None:
    trajectory = build.motion(np.random.default_rng(0))["arrays"]["trajectory"][0]
    edges = trajectory.reshape(4 * 6, 2, 8, 128)[..., 0].transpose(0, 2, 1).reshape(-1, 2)
    assert len(np.unique(edges.round(6), axis=0)) == 4 * 6 * 8


@pytest.mark.parametrize(("kind", "peak"), [("spiral", 100), ("weak_field", 15)])
def test_the_spiral_starts_at_the_centre_and_stays_on_the_grid(kind, peak) -> None:
    item = build.KINDS[kind](np.random.default_rng(0))["arrays"]
    trajectory, times = item["trajectory"][0], item["sample_times"][0]
    radius = np.hypot(*trajectory)
    assert radius[0] < 0.1 and 3 < radius.max() <= np.pi
    assert np.array_equal(times[:2500], times[2500:]) and times.max() < 25e-3
    assert np.abs(item["field_map"][0]).max() == pytest.approx(peak)
