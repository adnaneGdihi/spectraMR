"""``data.scanner_twin.item: volume`` on a small slab. All data is SIMULATED."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("spectramr_io.scanner_closed", reason="needs a spectramr_io with scan_volume")

from spectramr_io.scanner_closed import scan_volume

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_body as body
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_volume import VolumeScanner
from spectramr.infrastructure.physics.fft_ops import ifftnc

N, NZ = 32, 8
GRE = {
    "family": "gradient_echo",
    "tr_ms": 10,
    "te_ms": 4.6,
    "flip_deg": 15,
    "ideal_spoiling": True,
}


def _config(**over):
    scanner = {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}
    rows: dict[str, Any] = {
        "patients": ["brain/healthy"],
        "protocols": {"t1w": GRE},
        "protocol_of": {"brain": ["t1w"]},
        "scanners": {"a": scanner},
        "item": "volume",
        "volume": {"partitions": NZ, "slice_mm": 4.0},
    }
    return ScannerTwinConfigSchema(matrix=N, fov_mm={"brain": 224.0}, **(rows | over))


def _item(config):
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    return item_kind("volume").build(
        scanner, protocol="t1w", patient_class="brain/healthy", preset="a",
        patient_seed=3, item_seed=5, coil_seed=1,
    )  # fmt: skip


def test_a_fully_sampled_quiet_scan_gives_its_target():
    item = _item(_config())
    for key in ("input", "target", "lesion_mask", "t1_ms", "map_mask"):
        assert item[key].shape == (1, N, N, NZ), key
    assert item["target"].amax() > 0.3
    torch.testing.assert_close(item["input"], item["target"], atol=1e-3, rtol=1e-3)


def test_undersampling_changes_the_input_and_not_the_target():
    full = _item(_config())
    under = _item(
        _config(scanners={"a": {"snr0": {"brain": 1e7}, "acceleration": 4.0, "b0_hz_max": 0.0}})
    )
    assert (under["input"] - full["input"]).norm() > 0.05 * full["input"].norm()
    got = under["target"] * under["scale"]
    torch.testing.assert_close(got, full["target"] * full["scale"], atol=1e-5, rtol=1e-4)


def test_without_ideal_spoiling_a_short_tr_is_refused():
    with pytest.raises(ValueError, match="spoil"):
        _item(_config(protocols={"t1w": GRE | {"ideal_spoiling": False}}))


@pytest.mark.parametrize(
    "over, message",
    [
        ({"item": "scan", "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}}, "declare both"),
        ({"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}}, "t1w.family is read by"),
        (
            {"protocols": {"t1w": GRE | {"min_amplitude": 0.01}}},
            "t1w.min_amplitude is not read by volume.imaging: closed_form",
        ),
    ],
)
def test_what_the_volume_item_would_not_apply_is_refused(over, message):
    with pytest.raises(ValueError, match=message):
        _config(**over)


def test_a_measured_patient_gives_consecutive_source_slices(tmp_path):
    nib = pytest.importorskip("nibabel")
    head = torch.zeros(64, 64, 12)
    head[12:52, 12:52, :] = 1.0
    affine = torch.diag(torch.tensor([3.5, 3.5, 4.0, 1.0], dtype=torch.float64)).numpy()
    for name, value in (("T1", 1.0), ("T2", 0.08), ("M0", 100.0)):
        for volunteer in "abc":
            image = nib.Nifti1Image((head * value).numpy(), affine)
            nib.save(image, tmp_path / f"{volunteer}_{name}.nii")
    measured = {
        "pattern": str(tmp_path / "{volunteer}_{map}.nii"),
        "field_t": 3.0,
        "train": ["a"],
        "probe": ["b"],
        "heldout": ["c"],
        "slices": [1, 10],
    }
    config = _config(patients=["brain/measured"], measured=measured)
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    layers = cast(Any, scanner).volume("brain/measured", 3, "a", "a")
    assert len(layers) == NZ
    assert {m.slice_mm for m in layers} == {4.0}
    bad = _config(
        patients=["brain/measured"], measured=measured, volume={"partitions": NZ, "slice_mm": 2.0}
    )
    with pytest.raises(ValueError, match="thickness"):
        cast(Any, TwinScanner.for_item(bad, serves_kspace=False)).volume(
            "brain/measured", 3, "a", "a"
        )


def test_the_item_serves_the_closed_form_of_its_slab_bit_for_bit():
    """``volume_item`` goes through ``acquire``; this is the direct scan it replaces."""
    scanners = {"a": {"snr0": {"brain": 30.0}, "acceleration": 4.0}}
    config = _config(scanners=scanners, r2_prime="off")
    item = _item(config)
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    layers = cast(VolumeScanner, scanner).volume("brain/healthy", 3, None, "a")
    gen, [(_, noise_seed, lines)] = scanner.plays("brain", "t1w", "a", 5)
    condition = scanner.condition(gen, layers[NZ // 2], "a", "brain", 1)
    seq = scanner.full_sequence("brain", "t1w", 4.0)[1]

    def image(seed, mask):
        kspace = scan_volume(
            seq, layers, condition.scanner, matrix=(NZ, N, N), slab_mm=NZ * 4.0,
            noise_seed=seed, offset_mm=condition.offset_mm, ideal_spoiling=True,
        ).signal.reshape(-1, NZ, N, N)  # fmt: skip
        x = ifftnc(kspace * mask, dims=(-3, -2, -1)).abs().square().sum(0, keepdim=True).sqrt()
        return x.movedim(1, -1)

    mask = torch.zeros(NZ * N)
    mask[lines] = 1.0
    observed = image(noise_seed, mask.reshape(1, NZ, N, 1))
    scale = 1.5 * observed.amax()
    assert torch.equal(item["input"], observed / scale)
    assert torch.equal(item["target"], image(None, 1.0) / scale)


TSE = {
    "family": "fast_spin_echo",
    "tr_ms": 4000,
    "te_ms": 96,
    "echo_train": 16,
    "echo_spacing_ms": 8,
    "refocus_deg": 150,
    "dummies": 4,
    "ideal_spoiling": True,
}


def _tse(**over):
    return _config(protocols={"t1w": TSE | over})


def test_a_fully_sampled_quiet_fast_spin_echo_blurs_its_object_and_not_its_grid():
    """The echo train filters ky-kz alike in input and target, and brightens fluid."""
    item, gre = _item(_tse()), _item(_config())
    torch.testing.assert_close(item["input"], item["target"], atol=1e-3, rtol=1e-3)
    fluid = item["t2_ms"] > 1000
    assert fluid.any()
    brain = (item["t2_ms"] > 50) & (item["t2_ms"] < 150) & (item["target"] > 0.02)
    ratio = item["target"][fluid].mean() / item["target"][brain].mean()
    assert ratio > 1.3 > gre["target"][fluid].mean() / gre["target"][brain].mean()


def test_the_volume_conditions_on_the_effective_echo_time():
    scanner = TwinScanner.for_item(_tse(ti_ms=1000), serves_kspace=False)
    stamped = scanner.stamp("t1w")
    assert (stamped["te_ms"], stamped["echo_train"], stamped["ti_ms"]) == (96, 16, 1000)
    assert stamped["family"] == "fast_spin_echo" and stamped["refocus_deg"] == 150
    assert set(TwinScanner.for_item(_config(), serves_kspace=False).stamp("t1w")) == {
        "partitions", "slice_mm", "imaging", "ideal_spoiling", "error_tolerance",
    }  # fmt: skip


def test_every_family_of_the_closed_form_has_a_row():
    from spectramr.config.schemas.data.scanner_twin_families import SLAB_FAMILIES
    from spectramr.config.schemas.data.scanner_twin_kinds import VOLUME_FAMILIES
    from spectramr.data.plane.datasets._scanner_twin_volume import _FAMILIES

    assert set(_FAMILIES) | set(SLAB_FAMILIES) == set(VOLUME_FAMILIES)


def test_a_mixed_session_of_both_families_serves_both():
    config = _config(protocols={"t1w": GRE, "t2w": TSE}, protocol_of={"brain": ["t1w", "t2w"]})
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    items = [
        scanner.build(
            protocol=name, patient_class="brain/healthy", preset="a",
            patient_seed=3, item_seed=5, coil_seed=1,
        )
        for name in ("t1w", "t2w")
    ]  # fmt: skip
    assert [i["contrast"] for i in items] == ["t1w", "t2w"]
    assert (items[0]["target"] - items[1]["target"]).norm() > 0.1 * items[0]["target"].norm()


@pytest.mark.parametrize(
    "over, message",
    [
        ({"refocus_deg": [150] * 15}, "one angle per echo_train"),
        ({"refocus_deg": [190] * 16}, "less than or equal to 180"),
        ({"flip_deg": 30}, "does not read"),
    ],
)
def test_what_a_fast_spin_echo_protocol_refuses(over, message):
    with pytest.raises(ValueError, match=message):
        _tse(**over)


def test_the_linear_view_order_is_played_and_stamped():
    linear = _tse(view_order="linear")
    stamped = TwinScanner.for_item(linear, serves_kspace=False).stamp("t1w")
    assert stamped["view_order"] == "linear"
    assert TwinScanner.for_item(_tse(), serves_kspace=False).stamp("t1w")["view_order"] == "radial"
    radial, rising = _item(_tse())["target"], _item(linear)["target"]
    assert (radial - rising).norm() > 0.01 * radial.norm()
    with pytest.raises(ValueError, match="view_order linear needs te_ms"):
        _item(_tse(view_order="linear", te_ms=8))


def test_a_copied_scanner_forgets_the_order_of_sequences_it_no_longer_holds():
    import pickle

    scanner = TwinScanner.for_item(_config(), serves_kspace=False)
    cast(Any, scanner)._orders[7] = torch.arange(3)
    assert pickle.loads(pickle.dumps(scanner))._orders == {}


def test_a_volume_scans_the_patient_with_contrast_agent():
    plain, changed = (
        _item(_config()),
        _item(_config(protocols={"t1w": GRE | {"contrast_minutes": 2}})),
    )
    a, b = (item["input"] * item["scale"] for item in (plain, changed))
    assert (a - b).norm() > 1e-4 * a.norm()
    torch.testing.assert_close(b, changed["target"] * changed["scale"], atol=1e-3, rtol=1e-3)


def test_a_volume_scans_the_label_and_the_control_of_spin_labelling():
    names = ["control", "label"]
    config = _config(
        protocols={side: GRE | {"asl": side} for side in names}, protocol_of={"brain": names}
    )
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    control, label = (
        item_kind("volume").build(
            scanner, protocol=side, patient_class="brain/healthy", preset="a",
            patient_seed=3, item_seed=5, coil_seed=1,
        )
        for side in names
    )  # fmt: skip
    delta = control["input"] * control["scale"] - label["input"] * label["scale"]
    assert delta.sum() > 0


def test_the_moved_phases_of_a_volume_are_prepared_like_the_still_one(monkeypatch):
    seen = []

    class _Library:
        def scan_moving_volume(self, seq, render, *args, **kwargs):
            return render((0.5, 0.0))

    still = SimpleNamespace(heartbeat=None)
    monkeypatch.setattr(body, "drawn_body", lambda *a: (_Library(), still))
    config = _config(r2_prime="off")  # the layers below are not prepared, so they have no rates
    layers = VolumeScanner(config, serves_kspace=False).volume("brain/healthy", 3, None, "a")

    def tissue(maps):
        seen.append(maps)
        return maps

    layers[0].record["lesion_volume"] = "a grown one"  # redraw moves it, not the renderer
    scan = body.moving_volume(
        config, "brain", config.protocols["t1w"], layers, 0,
        redraw=lambda slab, phase: slab, tissue=tissue,
    )  # fmt: skip
    assert scan is not None
    scan(None, None, None)
    assert len(seen) == NZ
