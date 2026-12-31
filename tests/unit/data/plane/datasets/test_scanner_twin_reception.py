"""What a receiver leaves in a scan of ``item: scan``: echo position, coloured noise, unmeasured lines,
estimated coil maps and a target with noise of its own. SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_reception import acquired_support
from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit

N = 128
AXES = pytest.mark.parametrize("axis", [-2, -1])
COVARIANCE = [[[1.2, 0.0], [0.3, -0.2]], [[0.3, 0.2], [0.8, 0.0]]]


def _item(axis: int, coils: dict | None = None, device: str = "cpu", **protocol: Any) -> dict:
    config = {
        "matrix": N, "patients": ["brain/healthy"], "field_t": 0.3, "phase_encode_axis": axis,
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, **protocol}}, "n_coils": 2,
        "protocol_of": {"brain": ["t1w"]},
        "scanners": {"a": {"snr0": {"brain": 6.0}, "snr0_field_t": 0.3, "acceleration": 2.0,
                           "center_fraction": 0.19, "coils": coils or {}}},
    }  # fmt: skip
    twin = TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=True)
    twin.device = torch.device(device)
    item = twin.build(
        "t1w", preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=5, coil_seed=1
    )
    for name in ("target", "measured_kspace"):
        item[name] = item[name] * item["scale"]
    return item


def _noise(item: dict, clean: torch.Tensor) -> torch.Tensor:
    """``(coils, samples)`` of the input on its sampled lines."""
    return (item["measured_kspace"] - clean)[:, item["mask"][0].bool()]


@AXES
def test_the_echo_moves_along_the_readout_alone(axis):
    centred, late = (_item(axis, echo_shift=s)["target"].abs().sum(0) for s in (0.0, 4.0))
    before, after = (divmod(int(k.argmax()), N) for k in (centred, late))
    readout = 0 if axis == -1 else 1
    assert after[readout] - before[readout] == 4
    assert after[1 - readout] == before[1 - readout]


def test_the_echo_moves_input_and_target_together():
    item = _item(-1, echo_shift=4.0)
    head = item["target"].abs()[item["mask"].bool().expand(2, -1, -1)] > 5 * item["target"].abs().median()  # fmt: skip
    a, b = (
        item[k][item["mask"].bool().expand(2, -1, -1)][head] for k in ("target", "measured_kspace")
    )
    assert (a - b).norm() < 0.2 * a.norm()


def test_the_support_is_that_of_an_m4raw_file():
    lines = acquired_support(256, 195).nonzero().flatten()
    assert (len(lines), int(lines[0]), int(lines[-1])) == (195, 30, 224)
    assert acquired_support(8, None).all()


@AXES
@pytest.mark.parametrize("averages", [None, 2])
def test_lines_not_acquired_are_zero_in_input_and_target(axis, averages):
    item = _item(axis, acquired_lines=97, target_averages=averages)
    support = acquired_support(N, 97)
    across = -2 if axis == -1 else -1
    for name in ("target", "measured_kspace"):
        assert not (item[name].abs().sum((0, across)) > 0)[~support].any()
    assert (item["target"].abs().sum((0, across)) > 0)[support].all()
    assert int(item["mask"][0].amax(across).sum()) == round(97 / 2)


@pytest.mark.parametrize("averages", [1, 3])
def test_the_target_is_the_mean_of_scans_with_their_own_noise(averages):
    clean = _item(-1)["target"]
    item = _item(-1, target_averages=averages)
    noise = item["target"] - clean
    ratio = noise.abs().square().mean() / _noise(item, clean).abs().square().mean()
    assert float(ratio) == pytest.approx(1 / averages, rel=0.05)
    kept = item["mask"].bool().expand_as(noise)
    pair = noise[kept] * (item["measured_kspace"] - clean)[kept].conj()
    assert pair.mean().abs() < 0.03 * pair.abs().mean()
    assert torch.equal(item["target"], _item(-1, target_averages=averages)["target"])


def test_the_target_of_a_coarser_scan_has_noise_where_and_as_strong_as_its_input():
    clean = _item(-1, matrix=N // 2)["target"]
    item = _item(-1, matrix=N // 2, target_averages=1)
    noise = item["target"] - clean
    inside = torch.zeros(N, N, dtype=torch.bool)
    inside[N // 4 : 3 * N // 4, N // 4 : 3 * N // 4] = True
    assert not noise[:, ~inside].any()
    sampled = (item["measured_kspace"] - clean)[:, item["mask"][0].bool() & inside]
    ratio = noise[:, inside].abs().square().mean() / sampled.abs().square().mean()
    assert float(ratio) == pytest.approx(1.0, rel=0.1)


@pytest.mark.parametrize("averages", [None, 1])
def test_the_noise_has_the_covariance_and_the_signal_does_not_change(averages):
    plain = _item(-1)
    item = _item(-1, {"noise_covariance": COVARIANCE}, target_averages=averages)
    clean = plain["target"]
    want = torch.view_as_complex(torch.tensor(COVARIANCE))
    size = _noise(plain, clean).abs().square().mean()
    noises = [_noise(item, clean)]
    if averages is None:
        torch.testing.assert_close(
            item["target"], clean, atol=1e-4 * float(clean.abs().max()), rtol=0
        )
        torch.testing.assert_close(
            item["sensitivity_complex"], plain["sensitivity_complex"], atol=3e-3, rtol=0
        )
    else:
        noises.append((item["target"] - clean).flatten(1))
    for x in noises:
        found = x @ x.mH / x.shape[1] / size
        assert (found - want).abs().max() < 0.05


@AXES
def test_estimated_maps_are_those_of_the_m4raw_estimator_on_the_input(axis):
    item = _item(axis, {"maps": "espirit", "map_phase": "first_coil"})
    maps = item["sensitivity_complex"]
    again = estimate_csm_espirit(item["measured_kspace"][None], 2, acs_size=24)[0]
    torch.testing.assert_close(maps, again, atol=1e-4, rtol=0)
    empty = maps.abs().sum(0) == 0
    assert 0.2 < empty.float().mean() < 0.7
    assert maps[0].imag.abs().max() < 1e-6
    exact = _item(axis, {"map_phase": "first_coil"})
    torch.testing.assert_close(item["target"], exact["target"])
    head = item["lesion_mask"][0].new_zeros(N, N).bool()
    head[N // 2 - 16 : N // 2 + 16, N // 2 - 16 : N // 2 + 16] = True
    turn = (maps * exact["sensitivity_complex"].conj()).sum(0)[head]
    assert (turn.abs() > 0.9).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_every_option_runs_on_the_device_of_the_scan():
    coils = {"maps": "espirit", "map_phase": "first_coil", "noise_covariance": COVARIANCE}
    kw = {"echo_shift": 3.0, "acquired_lines": 97, "target_averages": 2}
    host, device = (_item(-1, coils, device=d, **kw) for d in ("cpu", "cuda"))
    assert device["target"].is_cuda and device["sensitivity_complex"].is_cuda
    gap = (device["target"].cpu() - host["target"]).norm() / host["target"].norm()
    assert gap < 1e-3
