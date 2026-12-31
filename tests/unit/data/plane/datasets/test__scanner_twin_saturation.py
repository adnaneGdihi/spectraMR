"""``data.scanner_twin.item: saturation``: MT pairs and CEST series with their maps. SIMULATED."""

import copy
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_saturation_ask import readout_of
from spectramr.core.saturation_scan import library, scan_of
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

N = 32
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
MT = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
      "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "solutes": [], "target": "mt_ratio"}  # fmt: skip
CEST = {"scan": {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]},
        "train": {"b1_ut": 1.5, "pulse_ms": 500.0}, "solutes": ["amide"], "target": "asymmetry",
        "asymmetry_ppm": 3.5, "reference_ppm": 300.0}  # fmt: skip
GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 60}
EPI = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90, "dwell_us": 4.0}


def _scanner(
    block, *, preset=None, device="cpu", corrects=("noise",), patients=("healthy",), fat=0.0,
    **over,
):
    quiet = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    row: dict[str, Any] = {
        "item": "saturation", "matrix": N, "fov_mm": {"brain": 224.0},
        "patients": [f"brain/{p}" for p in patients], "protocol_of": {"brain": ["p"]},
        "protocols": {
            "p": (EPI if block["scan"]["kind"] == "cest" else GRE) | {"fat_suppression": fat}
        },
        "scanners": {"a": quiet | (preset or {})}, "saturation": block, "corrects": list(corrects), **over,
    }  # fmt: skip
    scanner: Any = TwinScanner.for_item(
        ScannerTwinConfigSchema(**copy.deepcopy(row)), serves_kspace=False
    )
    scanner.device = torch.device(device)
    return scanner


def _item(scanner, item_seed=5, patient_seed=3):
    [name] = scanner.classes
    return item_kind("saturation").build(
        scanner, protocol="p", patient_class=name, preset="a", patient_seed=patient_seed,
        item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("block", "images"), [(MT, 2), (CEST, 3)])
def test_the_keys_of_an_item(block, images, device):
    item = _item(_scanner(block, device=device))
    plane = (1, N, N)
    shapes = {
        "input": (images, N, N), "target": plane, "bound_fraction": plane, block["target"]: plane,
        "saturation_weight": (images, N, N), "offsets_ppm": (images,),
        "saturation_b1_ut": (images,), "contrast_kspace": (images, 4, N, N),
        "contrast_mask": (images, N, N), "sensitivity_complex": (4, N, N), "map_mask": plane,
        "b0_hz": plane, "lesion_mask": plane, "input_estimate": plane, "b_values": (), "scale": (),
    }  # fmt: skip
    # A CEST scan alone says how far its asymmetry is from people.
    assert set(item.pop("metadata", {})) == ({"asymmetry_check"} if block is CEST else set())
    assert set(item) == set(shapes)
    for key, shape in shapes.items():
        assert item[key].shape == shape, key
        assert item[key].device.type == device, key
        assert item[key].dtype in (torch.float32, torch.complex64), key
        assert torch.isfinite(item[key]).all(), key


def test_the_images_hold_the_ratio_their_target_states():
    item = _item(_scanner(MT))
    without, saturated = item["input"]
    solid = (item["map_mask"][0] > 0) & (item["bound_fraction"][0] > 0.04)
    seen = 1 - saturated[solid] / without[solid]
    truth = item["target"][0][solid]
    assert float(truth.mean()) > 0.05
    assert float((seen - truth).abs().mean()) < 0.15 * float(truth.mean())
    assert not item["target"][item["map_mask"] == 0].any()
    torch.testing.assert_close(item["input_estimate"][0][solid], seen)


def test_the_asymmetry_has_the_sign_of_an_amide():
    """Without the bound pool, whose line has a side of its own, the amide saturates at +3.5."""
    values = {"white_matter": {"bound_ratio": 0.0}, "cortical_grey": {"bound_ratio": 0.0},
              "deep_grey": {"bound_ratio": 0.0}, "cerebellum_brainstem": {"bound_ratio": 0.0}}  # fmt: skip
    brain = _item(_scanner(CEST))["bound_fraction"] > 0.04
    item = _item(_scanner(CEST | {"values": values}))
    assert item["asymmetry"][brain].min() > 0.001
    # Fat has its own line near -3.5 ppm, which that train saturates.
    assert item["asymmetry"].amin() < -0.5
    assert not item["bound_fraction"].any()
    far, below, above = item["saturation_weight"]
    inside = item["map_mask"][0] > 0
    torch.testing.assert_close(((below - above) / far)[inside], item["target"][0][inside])


def test_the_lines_are_shared_or_drawn_per_image_and_explain_the_input():
    preset, corrects = {"acceleration": 3.0}, ("noise", "undersampling")
    block = CEST | {"target": "series", "asymmetry_ppm": None, "reference_ppm": None}
    for sampling in ("same", "per_image"):
        scanner = _scanner(block | {"line_sampling": sampling}, preset=preset, corrects=corrects)
        item = _item(scanner)
        lines = item["contrast_mask"][..., 0]
        assert torch.equal(lines[0], lines[1]) == (sampling == "same")
        _, [(_, _, played)] = scanner.plays("brain", "p", "a", 5)
        assert played == lines.flatten().nonzero().flatten().tolist()
        assert not item["contrast_kspace"][
            (item["contrast_mask"] == 0)[:, None].expand(-1, 4, -1, -1)
        ].any()
        coils = item["sensitivity_complex"]
        again = (coils.conj() * ifft2c(item["contrast_kspace"])).sum(1).abs()
        torch.testing.assert_close(again, item["input"])
        assert item["target"].shape == item["input"].shape


def test_the_noise_is_that_of_the_preset_and_in_the_input_alone():
    series = MT | {"target": "series"}
    quiet, loud, louder = (
        _item(_scanner(series, preset={"snr0": {"brain": s}})) for s in (1e6, 100.0, 50.0)
    )
    torch.testing.assert_close(quiet["target"] * quiet["scale"], loud["target"] * loud["scale"])
    clean = quiet["contrast_kspace"] * quiet["scale"]
    spread = [(i["contrast_kspace"] * i["scale"] - clean).abs().std() for i in (loud, louder)]
    assert float(spread[1] / spread[0]) == pytest.approx(2.0, rel=0.02)
    from spectramr_io.saturation_scan import acquire_mt

    # As much as the library's own noisy scan of this protocol.

    scanner = _scanner(series, preset={"snr0": {"brain": 100.0}})
    maps = scanner.render("brain/healthy", 3)
    gen = scanner.plays("brain", "p", "a", 5)[0]
    condition = scanner.condition(gen, maps, "a", "brain", 1).scanner
    pools = library("tissue_pools").tissue_pools(maps, solutes=())
    kw = {**scan_of(library("saturation_scan"), scanner.config.saturation),
          "readout": readout_of(scanner.config, scanner.config.protocols["p"])}  # fmt: skip
    a, b = (acquire_mt(maps, pools, condition, noise_seed=s, **kw).kspace for s in (7, None))
    assert float((a - b).abs().std() / spread[0]) == pytest.approx(1.0, rel=0.02)


def test_a_map_is_free_of_the_field_and_a_series_keeps_it_unless_named():
    preset = {"b0_hz_max": 60.0, "b1_range": [0.8, 0.8]}
    plain = _item(_scanner(MT))
    item = _item(_scanner(MT, preset=preset, corrects=("noise", "b0", "b1")))
    torch.testing.assert_close(item["target"], plain["target"])
    assert item["b0_hz"].any()
    kept = _item(_scanner(MT | {"target": "series"}, preset=preset))
    named = _item(
        _scanner(MT | {"target": "series"}, preset=preset, corrects=("noise", "b0", "b1"))
    )
    seen = kept["input"] * kept["scale"]
    torch.testing.assert_close(kept["target"] * kept["scale"], seen, atol=2e-4, rtol=1e-2)
    assert (named["target"] * named["scale"] - seen).abs().amax() > 1e-2


@pytest.mark.parametrize(
    "errors", [{"errors": {"eddy": [[0.02, 10.0]]}}, {"digitiser": {"bits": 6}}]
)
def test_errors_and_the_converter_reach_the_input(errors):
    named = ("noise", *("eddy" if k == "errors" else k for k in errors))
    quiet, item = _item(_scanner(MT)), _item(_scanner(MT, preset=errors, corrects=named))
    torch.testing.assert_close(item["target"], quiet["target"])
    assert (item["input"] * item["scale"] - quiet["input"] * quiet["scale"]).abs().amax() > 1e-5


def test_a_named_receive_bias_is_taken_out_of_the_series_alone():
    series, wire = MT | {"target": "series"}, {"coils": {"kind": "loop_ring"}, "field_t": 1.5}
    kept = _item(_scanner(series, preset=wire))
    flat = _item(_scanner(series, preset=wire, corrects=("noise", "receive_bias")))
    for key in kept.keys() - {"target"}:
        assert torch.equal(kept[key], flat[key]), key
    even = _item(_scanner(series, preset={"field_t": 1.5}))
    solid = even["map_mask"].expand(2, -1, -1) * (even["target"] > 0.1 * even["target"].amax()) > 0

    def spread(item):  # of the quotient with the images of coils without a bias
        ratio = (item["target"] * item["scale"])[solid] / (even["target"] * even["scale"])[solid]
        return float(ratio.std() / ratio.mean())

    # What is left is the bias within a pixel: half as much at twice the matrix.
    assert spread(kept) > 0.3
    assert spread(flat) < 0.05


def test_the_asymmetry_reads_a_repeated_offset_where_the_series_has_settled():
    scan = {"kind": "cest", "offsets_ppm": [-3.5, 300.0, -3.5, 3.5]}
    item = _item(_scanner(CEST | {"scan": scan}))
    first, far, below, above = item["saturation_weight"]
    inside = item["map_mask"][0] > 0
    torch.testing.assert_close(((below - above) / far)[inside], item["target"][0][inside])
    assert float((first - below).abs().amax()) > 0.1


def test_the_seeds_decide_the_item():
    scanner = _scanner(MT, preset={"snr0": {"brain": 10.0}})
    one, again, other = _item(scanner), _item(scanner), _item(scanner, item_seed=6)
    for key, value in one.items():
        assert torch.equal(value, again[key]), key
    assert torch.equal(one["target"], other["target"])
    assert not torch.equal(one["input"], other["input"])
    assert not torch.equal(one["target"], _item(scanner, patient_seed=4)["target"])


def test_a_series_is_the_fourier_transform_of_what_was_sampled():
    item = _item(_scanner(MT | {"target": "series"}))
    coils = item["sensitivity_complex"]
    image = (coils.conj() * ifft2c(item["contrast_kspace"])).sum(1, keepdim=True)
    again = fft2c(coils * image)
    assert (again - item["contrast_kspace"]).norm() < 0.1 * item["contrast_kspace"].norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("target", ["series", "asymmetry"])
def test_suppressed_fat_leaves_the_images_and_not_a_map(target, device):
    block = CEST | {"target": target}
    if target == "series":
        block = {k: v for k, v in block.items() if k not in ("asymmetry_ppm", "reference_ppm")}
    plain, dark = (_item(_scanner(block, device=device, fat=fat)) for fat in (0.0, 1.0))
    keys = ("input", "target") if target == "series" else ("input",)
    for key in keys:
        fat, none = (i[key] * i["scale"] for i in (plain, dark))
        assert (fat - none).norm() > 0.05 * none.norm(), key
    if target == "asymmetry":
        assert torch.equal(plain["target"], dark["target"])


def test_r2_prime_dims_every_image_alike():
    pytest.importorskip("spectramr_io.tissue_dephasing")
    plain, lossy = (_item(_scanner(MT, r2_prime=name)) for name in ("off", "published"))
    levels = [item["input"] * item["scale"] for item in (plain, lossy)]
    assert 0.9 < float(levels[1].mean() / levels[0].mean()) < 0.99
    assert (plain["saturation_weight"] - lossy["saturation_weight"]).abs().max() < 0.02
