"""Options of ``item: saturation`` used together, each against ``spectramr_io`` called by hand.
SIMULATED."""

import dataclasses
import hashlib
import json
from typing import Any

import pytest
import torch
from spectramr_io import saturation_scan as library
from spectramr_io.functional_nuisance import HeadMotion, draw_poses
from spectramr_io.patient_twin import Disease, PatientSpec, render_patient
from spectramr_io.scanner_fields import dielectric_maps, positions
from spectramr_io.scanner_twin import ScannerCondition, object_coils
from spectramr_io.tissue_pools import tissue_pools
from spectramr_io.tumour_growth import DENSITY_KNOTS

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.saturation_scan import GROWTH
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N, COILS, PATIENT, ITEM, COIL = 64, 4, 3, 5, 1
OFFSETS = [300.0, -3.5, 3.5]
GRE = {"family": "gradient_echo", "tr_ms": 40.0, "te_ms": 8.0, "flip_deg": 8.0, "dummies": 60,
       "min_amplitude": 0.01}  # fmt: skip
EPI = {"family": "echo_planar", "tr_ms": 3000.0, "te_ms": 40.0, "flip_deg": 90.0, "dwell_us": 4.0,
       "min_amplitude": 0.01}  # fmt: skip
CEST = {"scan": {"kind": "cest", "offsets_ppm": OFFSETS}, "solutes": ["amide"],
        "train": {"b1_ut": 1.5, "pulse_ms": 500.0}, "target": "series"}  # fmt: skip
MT = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "solutes": [],
      "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "target": "bound_fraction"}  # fmt: skip
MOTION = {"walk_mm": 6.0, "walk_deg": 5.0, "jerk_rate": 0.0}
SPREAD = {"pool_cv": 0.2, "pool_spatial_cv": 0.1, "pool_length_mm": 20.0}


class _Made:
    """An item, and what a caller of the library would build for it from the same seeds."""

    def __init__(self, block, corrects, device, *, patient="brain/tumour", kspace=False, preset=None,
                 n=N,
                 **more):  # fmt: skip
        quiet = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
        self.n = (n, n)
        self.block, self.cest = block, block["scan"]["kind"] == "cest"
        config = ScannerTwinConfigSchema(
            item="saturation", matrix=n, fov_mm={"brain": 224.0}, patients=[patient],
            protocols={"p": EPI if self.cest else GRE}, protocol_of={"brain": ["p"]},
            n_coils=COILS, scanners={"a": quiet | (preset or {})}, saturation=block,
            corrects=corrects, **{"r2_prime": "off"} | more,  # the call by hand has no rates
        )  # fmt: skip
        self.scanner: Any = TwinScanner.for_item(config, serves_kspace=kspace)
        self.scanner.device = torch.device(device)
        self.item = self.scanner.build(
            "p", preset="a", patient_class=patient, patient_seed=PATIENT, item_seed=ITEM,
            coil_seed=COIL,
        )  # fmt: skip
        _, pathology, *stage = patient.split("+")[0].split("/")
        also = tuple(Disease(d) for d in patient.split("+")[1:])
        spec = PatientSpec(
            "brain", pathology, PATIENT, stage=stage[0] if stage else None, also=also
        )
        self.maps = render_patient(spec, matrix=n, fov_mm=224.0, field_t=3.0, device=device)

    def poses(self):
        seed = int.from_bytes(hashlib.sha256(b"saturation.motion:5").digest()[:7], "big")
        return draw_poses(HeadMotion(**MOTION), 3 if self.cest else 2, seed)

    def pools(self, maps=None, **spread):
        solutes = self.block["solutes"]
        return tissue_pools(maps or self.maps, solutes=solutes, **spread)

    def acquired(self, pools, poses=None, coils=None, b1=1.0, maps=None):
        """The library's scan without noise; the coils are those of ``COIL`` unless given."""
        maps = maps or self.maps
        if coils is None:
            seeded = ScannerCondition(3.0, COILS, coil_seed=COIL)
            coils = object_coils(seeded, maps, self.n)
        scanner = ScannerCondition(
            3.0, len(coils), coil_seed=None, coil_maps=coils, b1_scale=b1, b0_hz=0.0
        )
        row = dict(EPI if self.cest else GRE)
        family, least = row.pop("family"), row.pop("min_amplitude")
        own = {k: row.pop(k) for k in ("tr_ms", "te_ms", "flip_deg")}
        # The dwell time of a config's protocol is written into its sequence.
        row.setdefault("dwell_us", self.scanner.config.protocols["p"].dwell_us)
        call = library.acquire_cest if self.cest else library.acquire_mt
        offsets = {k: v for k, v in self.block["scan"].items() if k != "kind"}
        return call(
            maps, pools, scanner, train=library.SaturationTrain(**self.block["train"]), **offsets,
            readout=library.Readout(family, self.n, **own, sequence=row), noise_seed=None,
            poses=poses, min_amplitude=least,
        )  # fmt: skip


def _near(found, wanted, share=1e-5):
    assert found.shape == wanted.shape
    assert float((found - wanted).abs().max()) < share * float(wanted.abs().max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("corrected", [True, False])
def test_kspace_with_motion_and_a_spread(corrected, device):
    corrects = ["noise", "undersampling", *(["motion"] if corrected else [])]
    made = _Made(
        CEST | SPREAD | {"motion": MOTION, "line_sampling": "per_image"}, corrects, device,
        kspace=True, preset={"acceleration": 2.0, "center_fraction": 0.125},
    )  # fmt: skip
    item, poses, pools = made.item, made.poses(), made.pools(**SPREAD)
    _near(item["motion"], torch.as_tensor(poses, dtype=torch.float32, device=device))
    assert json.loads(item["metadata"]["pool_spread"]) == pools.record["spread"]
    moved = made.acquired(pools, poses).kspace.movedim(0, -1)
    rest = made.acquired(pools).kspace.movedim(0, -1)
    plain = made.acquired(made.pools()).kspace.movedim(0, -1)
    target = item["target"] * item["scale"]
    _near(target, rest if corrected else moved)
    for wrong in (moved if corrected else rest, plain):
        assert float((target - wrong).abs().max()) > 1e-3 * float(target.abs().max())
    # The measured samples are those of the moved head, whatever the target is.
    _near(item["input"] * item["scale"], moved * item["mask"], 1e-3)
    assert 0 < float(item["mask"].mean()) < 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("target", ["bound_fraction", "mt_ratio", "series"])
def test_a_grown_tumour_with_a_spread(target, device):
    grown = {"generators": {"brain/tumour": {"name": "fisher_kpp"}}}
    made = _Made(MT | SPREAD | {"target": target}, ["noise"], device, **grown)
    maps = made.scanner.render("brain/tumour", PATIENT)
    density, host = maps.record[GROWTH]
    names = maps.label_names

    def held(labels):
        return made.pools(dataclasses.replace(maps, labels=labels), **SPREAD)

    # Between two knots every value is interpolated by its logarithm, the line position as it is.
    pools = held(maps.labels)
    levels = [held(host).values]
    for n in ("oedema", "tumour_rim", "tumour_core"):
        levels.append(held(torch.full_like(maps.labels, names.index(n))).values)
    values = pools.values.clone()
    for low, high, a, b in zip(DENSITY_KNOTS, DENSITY_KNOTS[1:], levels, levels[1:], strict=False):
        at = (density > low) & (density <= high)
        t = (density[at] - low) / (high - low)
        for q in range(len(values)):
            x, y = a[q][at], b[q][at]
            linear, log = x + t * (y - x), torch.exp(x.abs().log() * (1 - t) + y.abs().log() * t)
            values[q][at] = torch.where((x > 0) & (y > 0), log, linear)
    scan = made.acquired(dataclasses.replace(pools, values=values), maps=maps)
    found = made.item["target"]
    inside = made.item["map_mask"] > 0
    if target == "series":
        coils = made.item["sensitivity_complex"]
        wanted = (coils.conj() * ifft2c(scan.kspace)).sum(1).abs()
        _near(found * made.item["scale"], wanted, 1e-4)
    elif target == "mt_ratio":
        wanted = 1 - scan.weight[1:] / scan.weight[:1]
        _near(found[inside], wanted[inside], 1e-4)
    else:
        _near(found[inside], scan.bound_fraction[None][inside], 1e-4)
    if target == "bound_fraction":
        lesion = (made.item["lesion_mask"] > 0.5) & inside
        by_label = made.acquired(pools, maps=maps).bound_fraction[None]
        assert float((found - by_label)[lesion].abs().max()) > 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("target", ["mt_ratio", "series"])
def test_several_diseases_with_motion(target, device):
    made = _Made(
        MT | {"motion": MOTION, "target": target}, ["noise", "motion"], device,
        patient="brain/tumour+multiple_sclerosis", n=128,
    )  # fmt: skip
    names = made.maps.label_names
    present = {names[int(i)] for i in made.maps.labels.unique()}
    assert {"tumour_core", "ms_lesion"} <= present
    rest, moved = made.acquired(made.pools()), made.acquired(made.pools(), made.poses())
    item, coils = made.item, made.item["sensitivity_complex"]
    images = [(coils.conj() * ifft2c(s.kspace)).sum(1).abs() for s in (rest, moved)]
    if target == "series":
        _near(item["target"] * item["scale"], images[0])
    else:
        inside = item["map_mask"] > 0
        _near(item["target"][inside], (1 - rest.weight[1:] / rest.weight[:1])[inside])
    _near(item["input"] * item["scale"], images[1], 1e-3)
    assert float((images[0] - images[1]).abs().max()) > 0.05 * float(images[0].max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("corrected", [True, False])
def test_the_shading_stays_with_the_scanner_while_the_head_moves(corrected, device):
    """The target against a scan by one uniform coil at the same poses, which has no shading: it
    agrees only when the shading divided out is that of the scanner and not of the moved head."""
    corrects = ["noise", "receive_bias", "b1", *(["motion"] if corrected else [])]
    made = _Made(
        CEST | {"motion": MOTION}, corrects, device, preset={"coils": {"kind": "dielectric"}}
    )
    item, maps = made.item, made.maps
    where = positions(tuple(maps.pd.shape), (N, N), tuple(maps.fov_mm), device=maps.pd.device)
    coils, transmit = dielectric_maps(where, COILS, field_t=3.0, seed=COIL)
    parts = torch.view_as_real(coils).movedim(-1, 0)
    pixels = torch.nn.functional.avg_pool2d(parts, maps.oversample).movedim(0, -1).contiguous()
    pixels = torch.view_as_complex(pixels)
    rss = pixels.abs().square().sum(0).sqrt()
    poses = None if corrected else made.poses()

    # By the coils: conj(C) x summed, over the squared root sum of squares at the pixel.
    ideal = made.acquired(made.pools(), poses, coils)
    image = (pixels.conj() * ifft2c(ideal.kspace)).sum(1).abs() / rss.square()
    target = item["target"] * item["scale"]
    _near(target, image)
    _near(item["input"] * item["scale"], (
        (pixels.conj() * ifft2c(made.acquired(made.pools(), made.poses(), coils, transmit).kspace))
        .sum(1).abs() / rss
    ), 1e-3)  # fmt: skip

    # Without any coil shading: the same images, up to how the shading varies inside a pixel.
    flat = made.acquired(made.pools(), poses, torch.ones_like(coils[:1]))
    truth = ifft2c(flat.kspace)[:, 0].abs()
    brain = truth > 0.2 * truth.amax()
    error = float(((target - truth).abs() / truth)[brain].median())
    assert error < 0.01
    # A shading turned with the head would be off by far more.
    turned = torch.roll(rss, (4, 4), (0, 1))
    wrong = float(((target * rss / turned - truth).abs() / truth)[brain].median())
    assert wrong > 5 * error
