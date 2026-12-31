"""The radial items: spokes kept apart, and a reference that is the object of each frame."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from spectramr.infrastructure.physics.nufft import dispatch as nufft

_PATH = Path(__file__).parents[3] / "scripts/data/build_ir_radial_solver_items.py"
_SPEC = importlib.util.spec_from_file_location("build_ir_radial_solver_items", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)
from solver_phantom import (  # noqa: E402  (the script puts its folder on the path)  # ty: ignore[import-not-found]
    coil_maps,
    ellipse,
)

COILS = 4


@pytest.fixture(scope="module")
def scan() -> tuple[torch.Tensor, torch.Tensor]:
    """``(kspace (C, 1020, 512), object)``: a still object whose signal recovers spoke by spoke."""
    image = torch.from_numpy(ellipse(build.SIZE, 0.1, -0.1, 0.6, 0.4)).float()
    maps = torch.from_numpy(coil_maps(build.SIZE, COILS)).to(torch.complex64)
    inner = build.radial_trajectory(list(range(1020)), 2 * build.SIZE)
    samples = nufft.forward(nufft.DEFAULT, (maps * image)[None], inner)[0]
    recovery = 1 - 1.8 * torch.exp(-torch.arange(1020.0) / 300)
    kspace = torch.zeros(COILS, 1020, 4 * build.SIZE, dtype=torch.complex64)
    inside = slice(build.SIZE, 3 * build.SIZE)
    kspace[..., inside] = samples.reshape(COILS, 1020, -1) * recovery[:, None]
    return kspace, image


def test_test_and_reference_spokes_are_disjoint_and_share_their_mean_time() -> None:
    test, rest = build.frame_spokes(20, 200, 20)
    assert not set(test) & set(rest) and sorted(test + rest) == list(range(20, 220))
    assert sum(test) / len(test) == sum(rest) / len(rest)
    with pytest.raises(ValueError, match="--test-spokes"):
        build.frame_spokes(0, 200, 200)


def test_every_frame_has_the_contrast_of_its_own_time(scan) -> None:
    kspace, image = scan
    item = build.build_frames(kspace, 20)
    assert item["data"].shape == (build.FRAMES, COILS, 20 * 2 * build.SIZE)
    got = item["references"]["image"][0]
    inside = image > 0
    level = torch.stack([frame[inside].median() for frame in got])
    middle = build.FIRST + build.FRAME * (torch.arange(build.FRAMES) + 0.5)
    want = (1 - 1.8 * torch.exp(-middle / 300)).abs()
    assert torch.allclose(level[1:], want[1:], rtol=0.08)
    graph = item["arrays"]["laplacian"][0]
    assert graph.abs().sum(1).min() > 0 and graph.sum(1).abs().max() < 1e-4


def test_the_steady_item_is_gridded_back_by_grog(scan) -> None:
    from spectramr_io import solvers

    from spectramr.infrastructure.physics.fft_ops import ifft2c

    item = build.build_steady(scan[0], 100)
    arrays = {n: v for n, (v, _) in item["arrays"].items()}
    maps, truth = arrays.pop("maps"), item["references"]["image"][0]
    out = solvers.solve("grog", item["data"], arrays=arrays, image_shape=(build.SIZE,) * 2)
    got = (ifft2c(out.outputs["kspace"]) * maps.conj()).sum(0).abs() * (truth > 0)
    got = got * (got * truth).sum() / got.square().sum()
    assert float((got - truth).square().sum() / truth.square().sum()) < 0.03
