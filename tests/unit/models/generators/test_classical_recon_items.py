"""The solve of one item: what is handed over, and what comes back for a coil-resolved method."""

from __future__ import annotations

import pytest
import torch
from spectramr_io import solvers

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators.classical_recon import ClassicalRecon
from spectramr.models.generators.classical_recon_items import (
    COMBINED,
    refuse_lattice,
    refuse_options,
    signal_statement,
    solve_item,
)
from tests.unit.data import _solver_items as items

BLOCK = {"score": ["image"], "up_to": {}}
OWN_MAPS = [
    name
    for name, meta in ((n, solvers.solver_meta(n)) for n in solvers.list_solvers())
    if meta["output_domain"] == "image_and_coils" and not meta["coupled"]
]


def _inputs(item: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    arrays = {k: torch.from_numpy(v[0]) for k, v in item["arrays"].items()}
    return torch.from_numpy(item["data"]), arrays


@pytest.mark.parametrize("with_maps", [False, True])
def test_a_coil_resolved_result_also_comes_combined(with_maps: bool) -> None:
    data, arrays = _inputs(items.sense(maps=with_maps))
    model = ClassicalRecon(8, 8, method="grappa", solver_items=BLOCK)
    out = solve_item(model, data, arrays)
    truth = torch.from_numpy(items.sense()["references"]["image"][0])
    assert out["kspace"].shape == data.shape and out[COMBINED].is_complex() == with_maps
    error = (out[COMBINED].abs() - truth).square().sum() / truth.square().sum()
    assert error < 5e-2


@pytest.mark.parametrize("method", OWN_MAPS)
def test_a_method_with_its_own_maps_keeps_its_outputs_beside_the_combined_one(method) -> None:
    data, arrays = _inputs(items.sense(maps=False))
    out = solve_item(ClassicalRecon(8, 8, method=method, solver_items=BLOCK), data, arrays)
    assert {"image", "maps", COMBINED} <= set(out)
    assert out[COMBINED].shape == out["image"].shape  # one per set of maps for enlive


def test_a_start_image_reaches_the_solver() -> None:
    data, arrays = _inputs(items.sense())
    params = {"max_iter": 1, "mu": 1e-5}
    model = ClassicalRecon(8, 2, method="cg_sense", solver_items=BLOCK, solver_params=params)
    truth = torch.from_numpy(items.sense()["references"]["image"][0])
    plain, started = (
        (solve_item(model, data, given)["image"].abs() - truth).square().sum()
        for given in (arrays, arrays | {"x_init": truth})
    )
    assert started < plain


def test_the_maps_of_every_slice_of_a_plane_reach_the_solver_as_a_set() -> None:
    data, arrays = _inputs(items.multi_slice())
    arrays["shifts"] = arrays["shifts"].float()
    params = {"mu": 1e-5}
    model = ClassicalRecon(8, 2, method="sms_sense", solver_items=BLOCK, solver_params=params)
    truth = torch.from_numpy(items.multi_slice()["references"]["image"][0])
    swapped = arrays | {"maps": arrays["maps"].flip(-4)}
    right, wrong = (
        (solve_item(model, data, given)["image"].abs() - truth.abs()).square().sum()
        for given in (arrays, swapped)
    )
    assert right < 0.1 * wrong


@pytest.mark.parametrize("method", ["zero_filled", "sense_unfold", "cg_sense"])
def test_the_power_of_the_maps_is_divided_out_once(method) -> None:
    _, arrays = _inputs(items.sense())
    step = 2 if method == "sense_unfold" else 1
    arrays["mask"] = torch.zeros(arrays["mask"].shape)
    arrays["mask"][..., ::step] = 1
    whole = fft2c(torch.from_numpy(items.sense()["references"]["image"][0]) * arrays["maps"])
    given = arrays | {"maps": 3 * arrays["maps"]}
    out = solve_item(
        ClassicalRecon(8, 2, method=method, solver_items=BLOCK), whole * arrays["mask"], given
    )
    truth = torch.from_numpy(items.sense()["references"]["image"][0]) / 3
    error = (out["image"].abs() - truth.abs()).square().sum() / truth.abs().square().sum()
    assert error < 1e-2


def test_every_array_stays_on_the_device_of_the_data(monkeypatch) -> None:
    data, arrays = _inputs(items.multi_slice())
    model = ClassicalRecon(8, 2, method="sms_sense", solver_items=BLOCK)
    seen = {}

    def reconstruct(kspace, arrays, **inputs):
        seen.update(arrays | inputs)
        raise InterruptedError

    monkeypatch.setattr(model, "reconstruct", reconstruct)
    with pytest.raises(InterruptedError):
        solve_item(model, data.to("meta"), {k: v.to("meta") for k, v in arrays.items()})
    assert {v.device.type for v in seen.values() if torch.is_tensor(v)} == {"meta"}


def test_planted_options_of_other_routes_are_refused() -> None:
    meta = solvers.solver_meta("cg_sense")
    refuse_options(meta, density_weights=False, phase_rad_per_ppm=None)
    with pytest.raises(ValueError, match="density_weights"):
        refuse_options(meta, density_weights=True)
    with pytest.raises(ValueError, match="nonnegative_signal speaks for the sign"):
        signal_statement(meta, True)


N = 64
INCOHERENT = {"name": "planted", "sampling": "incoherent"}


def _lines(*on: int, step: int | None = None, centre: int = 0) -> torch.Tensor:
    mask = torch.zeros(N)
    mask[list(on)] = 1
    if step:
        mask[::step] = 1
    mask[N // 2 - centre // 2 : N // 2 + (centre + 1) // 2] = 1
    return mask.expand(N, N)


@pytest.mark.parametrize("centre", [0, 1, 7, 12])
@pytest.mark.parametrize("step", [2, 3, 4])
@pytest.mark.parametrize("turned", [False, True])
def test_planted_every_rth_line_is_no_incoherent_sampling(centre, step, turned) -> None:
    mask = _lines(step=step, centre=centre)
    with pytest.raises(ValueError, match="incoherent sampling"):
        refuse_lattice([INCOHERENT], mask.T if turned else mask)


@pytest.mark.parametrize(
    "mask",
    [
        _lines(1, 4, 9, 13, 20, 26, 40, 43, 51, 58, centre=8),
        torch.ones(N, N),
        torch.rand(N, N, generator=torch.Generator().manual_seed(0)).lt(0.3).float(),
    ],
    ids=["random lines", "fully sampled", "random points"],
)
def test_masks_that_pass(mask) -> None:
    refuse_lattice([INCOHERENT], mask)


def test_a_lattice_is_refused_for_the_incoherent_method_alone() -> None:
    refuse_lattice([{"name": "cg", "sampling": "any"}], _lines(step=4))
    with pytest.raises(ValueError, match="solver_items: planted needs"):
        refuse_lattice([{"name": "cg", "sampling": "any"}, INCOHERENT], _lines(step=4))
