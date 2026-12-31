"""Slabs of the further sequence families: encoded along z, or slice by slice. SIMULATED."""

import pytest
import torch

pytest.importorskip(
    "spectramr_io.sequence_multislice", reason="needs a spectramr_io with the multislice families"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_item
from spectramr.data.plane.datasets._scanner_twin_volume import VolumeScanner
from spectramr.infrastructure.physics.fft_ops import ifftnc

SPOILED = {"ideal_spoiling": True}
THIN = {"pulses": {"slice_bins": 9, "slice_extent": 3.0}}
GRE = SPOILED | {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20}
MPRAGE = SPOILED | {
    "family": "mprage", "tr_ms": 2000, "ti_ms": 900, "te_ms": 4, "flip_deg": 8,
    "sequence": {"echo_spacing_ms": 10},
}  # fmt: skip
DIXON = SPOILED | {
    "family": "dixon",
    "tr_ms": 100,
    "flip_deg": 20,
    "sequence": {"te_ms": [11.5, 23]},
}
SLICES = SPOILED | THIN | {
    "family": "multislice_gradient_echo", "tr_ms": 180, "te_ms": 8, "flip_deg": 20,
}  # fmt: skip
PLANAR = THIN | {
    "family": "multislice_echo_planar", "tr_ms": 2000, "te_ms": 45, "flip_deg": 70, "dwell_us": 10,
}  # fmt: skip


def _twin(protocol, partitions=4, device="cpu", snr=1e7, options=None, **scanner):
    preset = {"snr0": {"brain": snr}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    config = ScannerTwinConfigSchema(
        item="volume", volume={"partitions": partitions, "slice_mm": 6.0, "imaging": "engine"},
        matrix=16, field_t=0.3, patients=["brain/healthy"], protocols={"p": protocol},
        protocol_of={"brain": ["p"]}, scanners={"a": preset | scanner}, **(options or {}),
    )  # fmt: skip
    found = VolumeScanner.for_item(config, serves_kspace=False)
    found.device = torch.device(device)
    return found


def _scan(twin, seed=5):
    layers = twin.volume("brain/healthy", 3, None, "a")
    gen, [(_, noise, lines)] = twin.plays("brain", "p", "a", seed)
    condition = twin.condition(gen, layers[len(layers) // 2], "a", "brain", 1, layers=layers)
    return twin.acquire("brain", "p", layers, condition, lines, noise)


def _image(kspace):
    return ifftnc(kspace, dims=(-3, -2, -1)).abs().square().sum(0).sqrt()


def _off(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize(
    ("protocol", "want"),
    [(MPRAGE, (2000, 4, 900, 8)), (DIXON | {"image": 1}, (100, 23, 0, 20)), (SLICES, (180, 8, 0, 20))],
)  # fmt: skip
def test_a_slab_has_the_timing_of_its_image_and_no_error_of_its_own(protocol, want):
    scan = _scan(_twin(protocol))
    timing = scan.timing
    got = (timing.tr_ms, timing.te_ms, timing.ti_ms, timing.flip_deg)
    assert got == pytest.approx(want, abs=0.02)
    assert scan.mask.min() == 1 and _off(scan.measured, scan.reference) < 1e-3


def test_the_slices_of_a_multislice_scan_are_those_of_the_encoded_slab():
    """The same echo by a hard pulse and by the pulse of each slice; the slices lie in the same order."""
    slab, slices = (_image(_scan(_twin(p)).reference) for p in (GRE | {"tr_ms": 180}, SLICES))
    near = torch.stack(
        [torch.stack([(a * b).sum() / a.norm() / b.norm() for b in slab]) for a in slices]
    )
    assert near.argmax(1).tolist() == [0, 1, 2, 3] and near.diagonal().min() > 0.97


def test_a_thinned_slab_leaves_its_target_whole():
    thin = _scan(_twin(GRE | {"sequence": {"acceleration": 2, "acs_lines": 4}}))
    whole = _scan(_twin(GRE))
    assert thin.mask.mean() == pytest.approx(10 / 16)
    assert torch.equal(thin.mask[:, :1].expand_as(thin.mask), thin.mask)
    torch.testing.assert_close(thin.reference, whole.reference)
    assert _off(thin.measured, thin.reference * thin.mask) < 0.01


@pytest.mark.parametrize(
    ("protocol", "bands", "shift", "partitions"),
    [(SLICES, 2, 1, 4), (SLICES, 2, 2, 4), (SLICES, 3, 3, 6), (PLANAR, 2, 2, 4)],
)
def test_slices_excited_together_are_a_slab_undersampled_along_z(
    protocol, bands, shift, partitions
):
    given = {"sequence": {"bands": bands, "caipi_shift": shift}}
    scan = _scan(_twin(protocol | given, partitions))
    assert scan.mask.mean() == pytest.approx(1 / bands)
    first = scan.mask[0, :, :, 0].argmax(0)  # the lowest kz of each line
    assert len(first.unique()) == shift
    # What is read is the slab itself, but for the dephasing of the blips through a slice.
    assert _off(scan.measured, scan.reference * scan.mask) < 0.2
    one = _scan(_twin(protocol, partitions))
    torch.testing.assert_close(_image(scan.reference), _image(one.reference), rtol=1e-3, atol=1e-6)
    assert float(one.noise_std / scan.noise_std) == pytest.approx(bands**0.5, rel=1e-3)


def test_the_noise_of_slices_excited_together_is_that_which_is_stated():
    row = SLICES | {"sequence": {"bands": 2}}
    noisy, clean = (_scan(_twin(row, snr=snr)) for snr in (5.0, 1e7))
    read = noisy.mask[0, ..., 0] > 0
    left = (noisy.measured - clean.measured)[:, read]
    # ``noise_std`` is that of the real and of the imaginary part.
    want = float(noisy.noise_std) * 2**0.5
    assert float(left.abs().square().mean().sqrt()) == pytest.approx(want, rel=0.05)


def test_an_error_of_the_scanner_reaches_the_input_alone():
    wrong = {"errors": {"motion": {"kind": "step", "translation_mm": 4.0}}}
    still, moved = _scan(_twin(SLICES)), _scan(_twin(SLICES, **wrong))
    assert _off(moved.measured, still.measured) > 0.01
    torch.testing.assert_close(moved.reference, still.reference)


def test_the_record_names_the_family_and_the_assumption():
    stamp = _twin(SLICES | {"sequence": {"bands": 2}}).stamp("p")
    assert stamp["family"] == "multislice_gradient_echo" and stamp["ideal_spoiling"] is True
    assert stamp["bands"] == 2 and stamp["imaging"] == "engine"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("protocol", [MPRAGE, SLICES | {"sequence": {"bands": 2}}])
def test_cuda_serves_the_same_slab(protocol):
    want, got = (_scan(_twin(protocol, device=d)).reference.cpu() for d in ("cpu", "cuda"))
    assert _off(got, want) < 1e-3


def test_the_prescan_of_a_slab_adjusts_to_the_field_of_its_metal(monkeypatch):
    """The shim is set on what lies in the magnet, so the implant is there before the adjustment."""
    seen = []
    adjust = _scanner_twin_item.adjusted

    def spy(config, row, condition, *rest):
        seen.append(condition.implant)
        return adjust(config, row, condition, *rest)

    monkeypatch.setattr(_scanner_twin_item, "adjusted", spy)
    screw = {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}
    _scan(_twin(GRE, options={"implants": screw}, prescan={"shim_order": 1}))
    assert seen and seen[0] is not None


def test_the_parts_of_a_slice_share_the_change_of_the_field_across_it():
    """An implant sets how far the field changes in a voxel; a part of a slice is thinner than the slice."""
    from spectramr.data.plane.datasets._scanner_twin_slab import _thin_spread

    spread = torch.ones(3, 4, 8, 8)
    parts = _thin_spread(spread, 3)
    assert parts.shape == (3, 12, 8, 8)
    assert parts[:2].eq(1).all() and torch.allclose(parts[2], torch.tensor(1 / 3))
    screw = {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}
    images = [_image(_scan(_twin(SLICES, options=o)).measured) for o in ({}, {"implants": screw})]
    assert images[1].isfinite().all() and _off(images[1], images[0]) > 0.05
