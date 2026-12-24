"""``classical_recon`` on samples off the grid: the geometry it is handed is the one it solves on."""

from __future__ import annotations

import pytest
import torch
from spectramr_io import solvers

from spectramr.infrastructure.training.utils.metric_transform import image_magnitude
from spectramr.models.generators.classical_recon import ClassicalRecon, solver_meta
from spectramr.models.generators.classical_recon_noncartesian import off_grid, undeliverable
from tests.unit.data._noncartesian_slice import COILS, slice_arrays

SERVED = {
    "gridding": {},
    "cg_sense_nufft": {"mu": 1e-4},
    "l1_wavelet_nufft": {"lam": 1e-4, "levels": 2},
    "l1_image_nufft": {"lam": 1e-4},
}


def _batch() -> dict[str, torch.Tensor]:
    items = [slice_arrays(0), slice_arrays(1)]
    return {k: torch.stack([i[k] for i in items]) for k in items[0]}


def _solve(method: str, batch=None, **kwargs) -> torch.Tensor:
    b = _batch() if batch is None else batch
    model = ClassicalRecon(2 * COILS, 2, method=method, **kwargs).eval()
    return model(
        b["samples"],
        sensitivity_maps=b["coil_maps"],
        k_trajectory=b["trajectory_rad_per_voxel"],
        dcf=b["density"],
    )


@pytest.mark.parametrize("method", sorted(SERVED))
def test_a_fully_sampled_object_comes_back_in_place(method: str) -> None:
    out = image_magnitude(_solve(method, solver_params=SERVED[method]))[:, 0]
    target = _batch()["reference"]
    scale = (out * target).sum() / out.square().sum()
    error = (out * scale - target).square().sum() / target.square().sum()
    assert error < 0.05
    if method != "gridding":  # its scale depends on the sampling
        assert scale == pytest.approx(1.0, abs=0.03)


def test_each_item_is_solved_on_its_own_trajectory() -> None:
    batch = _batch()
    batch["trajectory_rad_per_voxel"][1] = batch["trajectory_rad_per_voxel"][1].flip(0)
    both = _solve("gridding", batch)
    alone = _solve("gridding", {k: v[1:] for k, v in batch.items()})
    assert torch.allclose(both[1:], alone, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(both[1:], _solve("gridding")[1:], rtol=1e-2, atol=1e-2)


def test_density_weights_reach_the_method_only_when_declared() -> None:
    batch = _batch()
    batch["density"] = torch.ones_like(batch["density"])
    given = {"density_weights": True, "solver_params": {"density": "given"}}
    uniform, own = _solve("gridding", batch, **given), _solve("gridding", batch)
    assert not torch.allclose(uniform, own, rtol=1e-2, atol=1e-2)
    assert torch.allclose(own, _solve("gridding"))


@pytest.mark.parametrize("missing", ["k_trajectory", "sensitivity_maps", "dcf"])
def test_planted_a_missing_input_is_named(missing: str) -> None:
    b = _batch()
    given = {
        "sensitivity_maps": b["coil_maps"],
        "k_trajectory": b["trajectory_rad_per_voxel"],
        "dcf": b["density"],
    }
    given.pop(missing)
    model = ClassicalRecon(
        2 * COILS, 2, method="gridding", density_weights=True, solver_params={"density": "given"}
    )
    with pytest.raises(ValueError, match=missing):
        model(b["samples"], **given)


@pytest.mark.parametrize(
    ("kwargs", "says"),
    [
        ({"method": "cg_sense_b0"}, "'field_map': 'Hz'"),
        ({"method": "conjugate_phase"}, "'sample_times': 's'"),
        ({"method": "grog", "out_channels": 2 * COILS}, "'calibration'"),
        ({"method": "storm_nufft"}, "'laplacian'"),
        ({"method": "grasp"}, "solves .'frame'. together"),
        ({"method": "xd_grasp"}, "together"),
        ({"method": "l1_image_nufft"}, r"\['lam'\] must be set"),
        ({"method": "gridding", "solver_params": {"density": "given"}}, "weights not given"),
        ({"method": "gridding", "density_weights": True}, "contradict"),
        ({"method": "cg_sense", "density_weights": True}, "Remove it"),
    ],
)
def test_planted_an_unmet_need_is_refused_before_the_data(kwargs, says: str) -> None:
    kwargs = dict(kwargs)
    out_channels = kwargs.pop("out_channels", 2)
    with pytest.raises(ValueError, match=says):
        ClassicalRecon(2 * COILS, out_channels, **kwargs)
    [refusal] = ClassicalRecon.model_kwarg_refusals(kwargs, out_channels=out_channels)
    assert "density_weights" in refusal.keys


def test_every_off_grid_method_of_the_library_is_served_or_refused_by_its_row() -> None:
    rows = [solver_meta(name) for name in solvers.list_solvers()]
    served = {m["name"] for m in rows if off_grid(m) and undeliverable(m) is None}
    assert served == set(SERVED)


def test_a_cartesian_method_still_refuses_a_trajectory() -> None:
    model = ClassicalRecon(2 * COILS, 2, method="cg_sense")
    with pytest.raises(ValueError, match="is Cartesian"):
        model(torch.ones(1, COILS, 8, 8, dtype=torch.complex64), k_trajectory=torch.ones(1, 2, 64))


def test_a_unit_the_loader_does_not_serve_is_refused() -> None:
    row = solver_meta("gridding")
    row = {**row, "arrays": {"trajectory": {"required": True, "unit": "cycles/voxel"}}}
    assert "cycles/voxel" in undeliverable(row)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("method", sorted(SERVED))
def test_cuda_solves_on_the_device_and_matches_the_cpu(method: str) -> None:
    batch = _batch()
    params = {"solver_params": SERVED[method]}
    device = _solve(method, {k: v.cuda() for k, v in batch.items()}, **params)
    host = _solve(method, batch, **params)
    assert device.is_cuda
    assert torch.linalg.vector_norm(device.cpu() - host) < 1e-2 * torch.linalg.vector_norm(host)
