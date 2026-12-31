"""``classical_recon``: a ``spectramr_io`` solver in the generator's seat."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip(
    "spectramr_io.solvers",
    reason="classical_recon NOT TESTED: the installed spectramr_io has no `solvers` module",
)

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.core.parameter_free import declares_parameter_free
from spectramr.data.plane.collation.image import ImageCollateStrategy
from spectramr.data.plane.datasets.quantitative import QuantitativeMapDataset
from spectramr.data.plane.project.multi_echo import BundleMultiEcho
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators import classical_recon as cr
from spectramr.models.generators import classical_recon_refusals
from spectramr.models.generators.classical_recon_arrays import solver_arrays, target_map_stack
from spectramr.models.generators.classical_recon_health import STATUS, SolveTally
from spectramr.models.interfaces.bottleneck import scored_reconstruction


def _problem() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A fully sampled two-coil object and its interleaved k-space."""
    image = torch.zeros(1, 32, 32, dtype=torch.complex64)
    # Random inside the box: a flat box has exactly zero k-space lines, read as never acquired.
    image[:, 8:24, 10:22] = torch.randn(
        16, 12, dtype=torch.complex64, generator=torch.manual_seed(0)
    )
    maps = torch.ones(1, 2, 32, 32, dtype=torch.complex64) / 2**0.5
    kspace = fft2c(maps * image.unsqueeze(1))
    interleaved = torch.view_as_real(kspace).movedim(-1, 2).flatten(1, 2)
    return interleaved, torch.ones(1, 1, 32, 32), maps, image


def _lattice_mask(items: int = 1) -> torch.Tensor:
    """Every second column plus the centre block."""
    mask = torch.zeros(items, 1, 32, 32)
    mask[..., ::2] = 1
    mask[..., 10:22] = 1
    return mask


def test_cg_sense_recovers_a_fully_sampled_object() -> None:
    kspace, mask, maps, image = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense", solver_params={"mu": 0.0})
    out = model(kspace, mask=mask, sensitivity_maps=maps)
    torch.testing.assert_close(torch.complex(out[:, 0], out[:, 1]), image, atol=1e-4, rtol=0)
    assert declares_parameter_free(model)
    assert model.solver_record["solver"] == "cg_sense"
    assert model.solver_record["parameters"]["mu"] == 0.0


def test_the_image_is_zero_where_no_coil_measures() -> None:
    kspace, mask, maps, _ = _problem()
    maps[..., :4] = 0
    model = cr.ClassicalRecon(4, 2, method="cg_sense")
    assert model(kspace, mask=mask, sensitivity_maps=maps)[..., :4].abs().max() == 0


def test_extra_leading_dims_pass_through() -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense")
    complex_k = torch.complex(kspace[:, 0::2], kspace[:, 1::2])
    series = torch.stack((complex_k, complex_k), dim=1)
    result = model.reconstruct(series, mask=mask.squeeze(1), maps=maps)
    assert result.image.shape == (1, 2, 32, 32)


@pytest.mark.parametrize(
    ("method", "params", "says"),
    [
        ("sense_of_wonder", {}, "a method newer than this build"),
        ("cg_sense", {"bogus": 1}, "unknown parameter"),
        ("cg_sense", {"mu": -1.0}, "at least 0"),
        ("l1_wavelet", {}, "must be set"),
    ],
)
def test_planted_a_bad_method_or_parameter_is_refused(method, params, says) -> None:
    refusals = cr.ClassicalRecon.model_kwarg_refusals(
        {"method": method, "solver_params": params}, out_channels=2
    )
    assert len(refusals) == 1 and says in refusals[0].message
    with pytest.raises(ValueError, match=says):
        cr.ClassicalRecon(method=method, solver_params=params)


@pytest.mark.parametrize("needs", ["trajectory", "acs"])
def test_planted_a_requirement_nothing_delivers_is_refused(monkeypatch, needs) -> None:
    meta = cr.solver_meta("cg_sense")
    monkeypatch.setattr(cr, "solver_meta", lambda method: {**meta, "required": ["maps", needs]})
    with pytest.raises(ValueError, match=needs):
        cr.ClassicalRecon(method="cg_sense")


def test_every_listed_solver_builds_or_is_refused_by_name() -> None:
    """The list is the installed ``spectramr_io``'s, so a new solver is covered with no edit here."""
    built = []
    for method in cr.solvers.list_solvers():
        declared = cr.solver_meta(method)["parameters"].items()
        required = {name: 0.01 for name, spec in declared if spec.get("required")}
        try:
            cr.ClassicalRecon(method=method, solver_params=required)
        except ValueError as exc:
            assert method in str(exc)
        else:
            built.append(method)
    assert {"cg_sense", "l1_wavelet"} <= set(built)


def _with_row(monkeypatch: pytest.MonkeyPatch, **changes) -> None:
    meta = {**cr.solver_meta("cg_sense"), **changes}
    for module in (cr, classical_recon_refusals):
        monkeypatch.setattr(module, "solver_meta", lambda method: meta)


def test_planted_a_non_cartesian_method_is_refused(monkeypatch) -> None:
    _with_row(monkeypatch, trajectory="noncartesian")
    with pytest.raises(ValueError, match="noncartesian"):
        cr.ClassicalRecon(method="cg_sense")


def test_planted_an_array_in_another_unit_than_its_owner_is_refused(monkeypatch) -> None:
    _with_row(monkeypatch, arrays={"te": {"required": True, "unit": "s"}})
    with pytest.raises(ValueError, match="'s'"):
        cr.ClassicalRecon(method="cg_sense")


@pytest.mark.parametrize("handed", ["k_trajectory", "dcf"])
def test_planted_a_cartesian_method_handed_a_trajectory_raises(handed: str) -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense")
    with pytest.raises(ValueError, match="Cartesian"):
        model(kspace, mask=mask, sensitivity_maps=maps, **{handed: torch.zeros(1)})


def test_planted_a_coupled_method_without_its_axis_raises(monkeypatch) -> None:
    _with_row(monkeypatch, coupled=["echo"])
    kspace, mask, maps, _ = _problem()
    with pytest.raises(ValueError, match="echo"):
        cr.ClassicalRecon(4, 2, method="cg_sense")(kspace, mask=mask, sensitivity_maps=maps)


@pytest.mark.parametrize("method", ["grappa", "spirit"])
def test_a_kspace_method_returns_interleaved_kspace(method: str) -> None:
    kspace, _, _, _ = _problem()
    mask = _lattice_mask()
    model = cr.ClassicalRecon(4, 4, method=method)
    out = model(kspace * mask, mask=mask)
    assert out.shape == kspace.shape
    with pytest.raises(ValueError, match="out_channels"):
        cr.ClassicalRecon(4, 2, method=method)


def test_a_fit_reads_its_echo_times_and_returns_named_maps() -> None:
    te = torch.tensor([10.0, 20.0, 40.0, 80.0])
    series = torch.exp(-te / 50.0).view(1, 4, 1, 1, 1) * torch.ones(1, 4, 1, 16, 16)
    x = series[:, :, 0]
    model = cr.ClassicalRecon(method="t2_loglin")
    assert model.array_names == ("te",)
    out = model(x, solver_arrays={"te": te})
    torch.testing.assert_close(out["t2"], torch.full((1, 16, 16), 50.0), rtol=1e-3, atol=0)
    assert bool(out["valid"].all())


def test_an_echo_series_from_the_loader_is_fitted_to_its_target_map(tmp_path) -> None:
    """NIfTI echoes through the quantitative dataset, ``BundleMultiEcho`` and collation."""
    nib = pytest.importorskip("nibabel", reason="echo series NOT TESTED: nibabel is missing")
    te, t2 = [10.0, 20.0, 40.0, 80.0], np.full((16, 16, 1), 50.0, np.float32)
    records = []
    for subject in ("a", "b"):
        paths = [str(tmp_path / f"{subject}_{i}.nii.gz") for i in range(len(te))]
        for path, t in zip(paths, te, strict=True):
            nib.save(nib.Nifti1Image(np.exp(-t / t2).astype(np.float32), np.eye(4)), path)
        target = str(tmp_path / f"{subject}_t2.nii.gz")
        nib.save(nib.Nifti1Image(t2, np.eye(4)), target)
        records.append({"subject_id": subject, "input_paths": paths, "map_paths": {"t2": target}})
    block = QuantitativeConfigSchema(enabled=True, target_maps=["t2"], input_source="contrasts")
    dataset = QuantitativeMapDataset(records, block, transform=BundleMultiEcho())
    batch = ImageCollateStrategy().collate([dataset[0], dataset[1]])
    series = batch["input"]
    assert series.shape == (2, 4, 16, 16, 1) and list(batch["n_echoes"]) == [4, 4]

    scan = SimpleNamespace(enabled=True, source="yaml_inline", defaults={"TE": te})
    data = SimpleNamespace(acquisition_metadata=scan, quantitative=block)
    model = cr.ClassicalRecon(method="t2_loglin")
    arrays = solver_arrays(model.array_names, data, batch, series.device)
    out = model(series[..., 0], solver_arrays=arrays)
    torch.testing.assert_close(
        target_map_stack(out, data, cr.solver_meta("t2_loglin")),
        batch["target"][..., 0],
        rtol=1e-3,
        atol=0,
    )


def test_planted_a_target_map_the_method_does_not_return_raises() -> None:
    data = SimpleNamespace(quantitative=SimpleNamespace(target_maps=["adc"]))
    with pytest.raises(ValueError, match="adc"):
        target_map_stack({"t2": torch.zeros(1, 4, 4)}, data, cr.solver_meta("t2_loglin"))


def test_planted_a_method_nothing_can_score_is_refused_by_name(monkeypatch) -> None:
    _with_row(monkeypatch, output_domain="sinogram")
    with pytest.raises(ValueError, match=r"cg_sense.*cannot score"):
        cr.ClassicalRecon(8, 2, method="cg_sense")
    refused = cr.ClassicalRecon.model_kwarg_refusals({"method": "cg_sense"}, out_channels=2)
    assert "cannot score" in refused[0].message


def test_a_fit_with_named_maps_is_allowed_and_an_empty_list_raises() -> None:
    assert cr.ClassicalRecon(method="t2_loglin").method == "t2_loglin"
    data = SimpleNamespace(quantitative=SimpleNamespace(target_maps=[]))
    with pytest.raises(ValueError, match="target_maps is empty"):
        target_map_stack({"t2": torch.zeros(1, 4, 4)}, data, cr.solver_meta("t2_loglin"))


@pytest.mark.parametrize("cols", [slice(6, 26)])
def test_planted_an_unacquired_column_is_not_handed_to_the_solver(monkeypatch, cols) -> None:
    kspace, _, maps, _ = _problem()
    acquired = torch.zeros(1, 1, 32, 32)
    acquired[..., cols] = 1
    seen = {}

    def _solve(self, data, *, mask=None, maps=None, arrays=None):
        seen["mask"] = mask
        return SimpleNamespace(outputs={"image": data[:, 0]})

    monkeypatch.setattr(cr.ClassicalRecon, "reconstruct", _solve)
    cr.ClassicalRecon(4, 2, method="cg_sense")(
        kspace * acquired, mask=torch.ones(1, 1, 32, 32), sensitivity_maps=maps
    )
    torch.testing.assert_close(seen["mask"], acquired)


def test_reachable_from_a_cold_import_of_the_registry() -> None:
    code = (
        "from spectramr.models.init_registry import populate_model_registry;"
        "from spectramr.models.registry import get_model_class;"
        "populate_model_registry();"
        "print(get_model_class('classical_recon').__name__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("ClassicalRecon")


@pytest.mark.parametrize("method", ["grappa", "spirit"])
def test_a_kspace_method_solves_only_the_acquired_window(method: str) -> None:
    kspace, _, _, _ = _problem()
    acquired = torch.zeros(1, 1, 32, 32)
    acquired[..., 6:27] = 1  # sampled at both ends: an unsampled end line is not visible
    mask = _lattice_mask()
    ran: dict = {}
    model = cr.ClassicalRecon(4, 4, method=method)
    real = model.reconstruct

    def _spy(data, **kwargs):
        result = real(data, **kwargs)
        ran.update(shape=data.shape, quality=result.info["quality"])
        return result

    model.reconstruct = _spy
    out = model(kspace * mask * acquired, mask=mask)
    assert ran["shape"][-1] == 21
    assert out[..., :6].abs().max() == 0 and out[..., 27:].abs().max() == 0
    if method == "grappa":
        assert ran["quality"]["holes_without_sources"]["value"] == 0


@pytest.mark.parametrize("option", ["map_sets", "strict"])
def test_planted_a_call_option_is_not_a_solver_parameter(option: str) -> None:
    with pytest.raises(ValueError, match=f"unknown parameter.*{option}"):
        cr.ClassicalRecon(method="cg_sense", solver_params={option: True})


def test_the_solves_of_a_pass_are_counted_and_reported_once(caplog) -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense").eval()
    for _batch in range(2):
        with scored_reconstruction():
            model(kspace * mask, mask=mask, sensitivity_maps=maps)
    with caplog.at_level("INFO"):
        record = model.take_solve_report()
    items = 2 * len(kspace)
    assert sum(v for k, v in record.items() if "_status_" in k) == items
    assert "val_solver_quality_g_factor_p95_items_past_limit" in record
    assert "solves of this validation pass" in caplog.text
    assert model.take_solve_report() == {}


def test_a_solve_with_no_signal_is_visible_in_the_report() -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense").eval()
    with scored_reconstruction():
        model(kspace * mask, mask=mask, sensitivity_maps=maps * 0)
    assert model.take_solve_report()["val_solver_status_no_signal"] == len(kspace)


def test_failed_items_are_counted_and_the_line_says_they_are_scored(caplog) -> None:
    codes = [STATUS.index(s) for s in ("converged", "breakdown", "nonfinite", "max_iter")]
    solve = SimpleNamespace(info={"status": torch.tensor(codes), "quality": {}})
    tally = SolveTally()
    tally.add(solve)
    with caplog.at_level("WARNING"):
        assert tally.report()["val_solver_failed_items"] == 2
    assert "2 items FAILED: a finite image counts in this pass's scores" in caplog.text
    solve.info["status"] = torch.tensor(codes[:1])
    tally.add(solve)
    assert tally.report()["val_solver_failed_items"] == 0


def test_a_pass_that_never_reported_leaves_no_counts() -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense").eval()
    with scored_reconstruction():
        model(kspace * mask, mask=mask, sensitivity_maps=maps)
    model.clear_solve_report()
    assert model.take_solve_report() == {}


@pytest.mark.parametrize("method", ["cg_sense", "grappa"])
def test_an_all_zero_item_ends_as_no_signal_and_leaves_the_others(method: str) -> None:
    kspace, _, maps, _ = _problem()
    mask = _lattice_mask(2)
    x = torch.cat([kspace, torch.zeros_like(kspace)]) * mask
    channels = 4 if method == "grappa" else 2
    model = cr.ClassicalRecon(4, channels, method=method).eval()
    two = torch.cat([maps, maps]) if method == "cg_sense" else None
    with scored_reconstruction():
        out = model(x, mask=mask, sensitivity_maps=two)
    record = model.take_solve_report()
    assert record["val_solver_status_no_signal"] == 1
    assert sum(v for k, v in record.items() if "_status_" in k) == 2
    alone = model(x[:1], mask=mask[:1], sensitivity_maps=None if two is None else two[:1])
    torch.testing.assert_close(out[:1], alone)


def test_planted_a_dataparallel_replica_is_refused() -> None:
    kspace, mask, maps, _ = _problem()
    model = cr.ClassicalRecon(4, 2, method="cg_sense").eval()
    model._is_replica = True
    with pytest.raises(ValueError, match="'dp' is not supported"):
        model(kspace, mask=mask, sensitivity_maps=maps)


def test_items_with_different_windows_are_each_solved_in_their_own() -> None:
    kspace, _, _, _ = _problem()
    batch = torch.cat([kspace, kspace])
    batch[0, ..., 28:] = 0
    batch[1, ..., :4] = 0
    mask = _lattice_mask(2)
    model = cr.ClassicalRecon(4, 4, method="grappa")
    x = batch * mask
    out = model(x, mask=mask)
    alone = torch.cat([model(x[i : i + 1], mask=mask[i : i + 1]) for i in range(2)])
    torch.testing.assert_close(out, alone)


@pytest.mark.parametrize(
    ("column", "value", "over", "worst"),
    [
        ([float("nan")] * 2, 9.0, 2, 9.0),
        ([1.0, 9.0], None, 1, 9.0),
        ([float("nan")] * 2, None, None, None),
    ],
)
def test_a_check_is_read_from_the_solve_else_from_the_mask(column, value, over, worst) -> None:
    entry = {"limit": ("<=", 4.0), "value": value, "ok": value is None}
    info = {
        "status": torch.zeros(2, dtype=torch.float64),
        "quality": {"g_factor_p95": entry},
        "g_factor_p95": torch.tensor(column, dtype=torch.float64),
    }
    tally = SolveTally()
    tally.add(SimpleNamespace(info=info))
    record = tally.report()
    assert record.get("val_solver_quality_g_factor_p95_items_past_limit") == over
    assert record.get("val_solver_quality_g_factor_p95_worst") == worst


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA solve NOT TESTED: no GPU")
@pytest.mark.parametrize("method", ["cg_sense", "grappa"])
def test_cuda_solves_and_counts_as_the_cpu_does(method: str) -> None:
    kspace, _, maps, _ = _problem()
    mask = _lattice_mask()
    model = cr.ClassicalRecon(4, 4 if method == "grappa" else 2, method=method).eval()
    outs, records = [], []
    for device in ("cpu", "cuda"):
        given = maps.to(device) if method == "cg_sense" else None
        with scored_reconstruction():
            out = model((kspace * mask).to(device), mask=mask.to(device), sensitivity_maps=given)
        assert out.device.type == device
        outs.append(out.cpu())
        records.append(model.take_solve_report())
    torch.testing.assert_close(outs[1], outs[0], rtol=1e-3, atol=1e-4)
    assert records[1] == pytest.approx(records[0], rel=1e-3)


@pytest.mark.parametrize("maps", [1, 3])
def test_a_fit_takes_one_channel_per_target_map(maps: int) -> None:
    assert cr.ClassicalRecon(14, maps, method="t2_loglin").returns_maps
    assert not cr.ClassicalRecon(4, 2, method="cg_sense").returns_maps


def test_planted_a_susceptibility_arm_stating_its_own_field_direction_is_refused() -> None:
    geometry = dict.fromkeys(("voxel_y", "voxel_x", "voxel_z", "b0_y", "b0_x"), 0.0) | {"b0_z": 1.0}
    with pytest.raises(ValueError, match=r"data\.quantitative"):
        cr.ClassicalRecon(
            1, 1, method="qsm_tkd", solver_params={"b0_y": 1.0}, field_geometry=geometry
        )
