"""Clean-up, registration, templates and labels through ``spectramr analyse`` on a made-up head."""

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._head import dice, grid_affine, head, structures
from tests.unit.infrastructure.analysis._route import analyse, nifti

SIZE = (48, 56, 48)
AFFINE = grid_affine(SIZE, 3.6)
MOVE = np.eye(4)  # RAS mm, scan to head
MOVE[:3, :3] = [[np.cos(0.08), -np.sin(0.08), 0], [np.sin(0.08), np.cos(0.08), 0], [0, 0, 1]]
MOVE[:3, 3] = [4, -3, 2]


def _volume(folder, name, array, kind="volume", affine=AFFINE) -> dict:
    return {name: {"kind": kind, "path": nifti(folder, name, array, affine)}}


def test_brain_mask_n4_and_deface(tmp_path) -> None:
    image, brain = head(SIZE, AFFINE)
    x = np.linspace(-1, 1, SIZE[0])[:, None, None]
    bias = np.exp(0.4 * x)
    inputs = _volume(tmp_path, "biased", image * bias)
    steps = [
        {"name": "brain_mask", "reads": {"image": "biased"}},
        {
            "name": "n4",
            "reads": {"image": "biased", "mask": "brain_mask.mask"},
            "options": {"shrink": 2},
        },
        {"name": "deface", "reads": {"image": "n4.image", "brain": "brain_mask.mask"}},
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    inside = done.image("brain_mask.mask") == 1
    assert dice(inside, brain == 1) > 0.9
    ratio = np.log(done.image("n4.field") / bias)[brain == 1]
    assert ratio.std() < 0.25 * np.log(bias * np.ones(SIZE))[brain == 1].std()
    removed = done.image("deface.removed") == 1
    assert removed.any() and not (removed & inside).any()
    assert (done.image("deface.image")[removed] == 0).all()


def test_register_then_carry_labels_between_different_grids(tmp_path) -> None:
    other = grid_affine((40, 48, 40), 4.0)
    fixed, moving = head(SIZE, AFFINE)[0], head((40, 48, 40), other, MOVE)[0]
    inputs = {
        **_volume(tmp_path, "fixed", fixed),
        **_volume(tmp_path, "moving", moving, affine=other),
        **_volume(tmp_path, "atlas", structures((40, 48, 40), other, MOVE), "labels", other),
    }
    carry = {"reference": "fixed", "transform": "register.transform"}
    steps = [
        {"name": "register", "reads": {"fixed": "fixed", "moving": "moving"}},
        {"name": "transfer_labels", "reads": {"labels": "atlas", **carry}},
        {"name": "resample", "reads": {"image": "moving", **carry}},
        {
            "name": "region_statistics",
            "reads": {"labels": "transfer_labels.labels", "image": "fixed"},
        },
        {
            "name": "fuse_labels",
            "reads": {"labels": ["transfer_labels.labels"] * 3, "images": ["resample.image"] * 3,
                      "target": "fixed"},
        },
    ]  # fmt: skip
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    from spectramr_io.spatial import load_transform

    lps = np.diag([-1.0, -1, 1, 1])
    want = lps @ np.linalg.inv(MOVE) @ lps  # a point of the fixed head to the moving scan
    got = load_transform(done.path("register.transform", ".tfm"))
    corners = np.array([[x, y, z, 1] for x in (-60, 60) for y in (-70, 70) for z in (-60, 60)])
    assert np.linalg.norm(corners @ (got - want).T, axis=1).max() < 1.0
    np.testing.assert_allclose(
        done.image("resample.image"), done.image("register.image"), atol=1e-5
    )
    truth, labels = structures(SIZE, AFFINE), done.image("transfer_labels.labels")
    assert dice(labels > 0, truth > 0) > 0.9
    np.testing.assert_array_equal(done.image("fuse_labels.labels"), labels)
    volumes = dict(
        zip(done.column("region_statistics.regions", "label"),
            done.column("region_statistics.regions", "volume_mm3"), strict=True)
    )  # fmt: skip
    first = labels[labels > 0].min()
    assert volumes[first] == pytest.approx((labels == first).sum() * 3.6**3, rel=1e-6)


def test_to_template_brings_the_atlas_back_to_the_scan(tmp_path) -> None:
    size = (36, 44, 36)
    affine = grid_affine(size, 4.8)
    template, scan = head(size, affine), head(size, affine, MOVE)
    inputs = {
        **_volume(tmp_path, "scan", scan[0], affine=affine),
        **_volume(tmp_path, "template", template[0], affine=affine),
        **_volume(tmp_path, "atlas", structures(size, affine), "labels", affine),
    }
    steps = [
        {
            "name": "to_template",
            "reads": {"scan": "scan", "template": "template"},
            "options": {"iterations": [20, 10]},
        },
        {
            "name": "transfer_labels",
            "reads": {
                "labels": "atlas", "reference": "scan",
                "transform": "to_template.inverse_transform",
                "displacement": "to_template.inverse_displacement",
            },
        },
    ]  # fmt: skip
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    truth = structures(size, affine, MOVE)
    assert dice(done.image("transfer_labels.labels") > 0, truth > 0) > 0.85
    report = done.json("to_template.report")
    assert report["min_jacobian"] > 0 and report["correlation"] >= report["correlation_affine"]
    assert done.image("to_template.displacement").shape == (*size, 3)


def test_susceptibility_field_unwarps_a_series(tmp_path) -> None:
    image = head(SIZE, AFFINE)[0]
    at = np.stack(np.meshgrid(*map(np.arange, SIZE), indexing="ij"), -1)
    field = 3.0 * np.exp(-((at - [24, 40, 16]) ** 2).sum(-1) / 9**2)  # ty: ignore[unsupported-operator]
    y, rate = np.arange(SIZE[1], dtype=float), 1 + np.gradient(field, axis=1)

    def distorted(sign: int) -> np.ndarray:
        slope, out = 1 + sign * (rate - 1), np.zeros(SIZE, "float32")
        for i, k in np.ndindex(SIZE[0], SIZE[2]):
            out[i, :, k] = np.interp(y, y + sign * field[i, :, k], image[i, :, k] / slope[i, :, k])
        return out

    up, down = distorted(1), distorted(-1)
    inputs = {
        **_volume(tmp_path, "up", up),
        **_volume(tmp_path, "down", down),
        **_volume(tmp_path, "bold", np.stack([down, down], -1), "series"),
    }
    steps = [
        {
            "name": "estimate_susceptibility",
            "id": "topup",
            "reads": {"up": "up", "down": "down"},
            "options": {"axis": 1},
        },
        {
            "name": "unwarp",
            "reads": {"image": "bold", "field": "topup.field"},
            "options": {"axis": 1, "polarity": -1},
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    near = field > 0.3
    error = (done.image("topup.field") - field)[near]
    assert np.sqrt((error**2).mean()) < 0.35 * np.sqrt((field[near] ** 2).mean())
    corrected = done.image("unwarp.image")
    assert corrected.shape == (*SIZE, 2)
    assert np.abs(corrected[..., 1] - image)[near].mean() < 0.6 * np.abs(down - image)[near].mean()


def test_unring_lowers_the_ringing_beside_an_edge(tmp_path) -> None:
    fine = np.zeros((256, 256))
    fine[74:186, 62:198] = 1.0  # edges in the middle of a voxel, where the ringing is largest
    k = np.fft.fftshift(np.fft.fft2(fine))[96:160, 96:160]
    f = np.fft.fftshift(np.fft.fftfreq(256))[96:160]
    turn = np.exp(2j * np.pi * f * 1.5)
    rung = np.fft.ifft2(np.fft.ifftshift(k * turn[:, None] * turn)).real / 16
    truth = fine.reshape(64, 4, 64, 4).mean((1, 3))
    inputs = _volume(tmp_path, "rung", rung[..., None].repeat(2, -1))
    steps = [{"name": "unring", "reads": {"image": "rung"}, "options": {"axes": [0, 1]}}]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    after = done.image("unring.image")[..., 1]
    assert np.square(after - truth).mean() < 0.1 * np.square(rung - truth).mean()
