"""Each clean-up, series and template step, declared in a config and served by the production train
and validation loaders, against a known answer."""

import struct

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from spectramr_io import cleanup, fmri, spatial

from tests.unit.data.plane.project import _series_route as route
from tests.utils import nifti_fixture as nii

GRID = spatial.Grid.from_affine(route.affine(), route.SIZE)
HEAD = route.small_head()
BRAIN = route.small_head() * 0 + (route.head()[1][0, ::2, ::2, ::2].numpy())


def _calls(monkeypatch, module, name) -> list:
    """Counts the library function ``name`` as the step looks it up."""
    real, seen = getattr(module, name), []

    def spied(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spied)
    return seen


def _serve(monkeypatch, tmp_path, series, target, steps, edits=None, **beside):
    route.write_corpus(tmp_path, series, target, **beside)
    out = route.batches(monkeypatch, route.settings(tmp_path, steps, **(edits or {})))
    return [{k: v[0] for k, v in b.items() if torch.is_tensor(v)} for b in out.values()]


def _spread(x, inside) -> float:
    values = np.asarray(x)[np.asarray(inside, bool)]
    return float(values.std() / values.mean())


def test_n4_divides_the_input_alone_and_the_target_only_when_named(monkeypatch, tmp_path):
    x = np.linspace(-1, 1, route.SIZE[0])[:, None, None]
    flat = np.where(BRAIN > 0, 0.6, 0.0) + 0.001
    shaded = (flat * np.exp(0.5 * x)).astype(np.float32)
    seen = _calls(monkeypatch, cleanup, "n4")
    series = route.frames(shaded)
    step = {"name": "n4_bias_correction", "kwargs": {"shrink": 2}}
    for got in _serve(monkeypatch, tmp_path, series, series, [step]):
        assert _spread(got["input"][0], BRAIN) < 0.4 * _spread(shaded, BRAIN)
        assert torch.equal(got["target"], series)
    assert seen and all(call["shrink"] == 2 for call in seen)
    both = {"name": "n4_bias_correction", "kwargs": {
        "images": ["input", "target"], "field_from": "target", "shrink": 2}}  # fmt: skip
    for got in _serve(monkeypatch, tmp_path, series * 3, series, [both]):
        assert torch.allclose(got["input"], 3 * got["target"], rtol=1e-4)
        assert not torch.equal(got["target"], series)


def test_unringing_lowers_the_oscillation_in_the_declared_plane(monkeypatch, tmp_path):
    fine = np.zeros((256, 288))
    fine[50:201, 70:215] = 1.0
    k = np.fft.fftshift(np.fft.fft2(fine))[112:144, 126:162]
    phase = [np.exp(2j * np.pi * np.arange(-n // 2, n // 2) * 3.5 / (8 * n)) for n in k.shape]
    cut = np.fft.ifft2(np.fft.ifftshift(k * phase[0][:, None] * phase[1])).real / 64
    volume = np.repeat(cut[:, :, None], route.SIZE[2], 2).astype(np.float32)
    seen = _calls(monkeypatch, cleanup, "unring")
    series = route.frames(volume)
    step = {"name": "gibbs_unringing", "kwargs": {"axes": [0, 1]}}
    flat = (slice(None), slice(10, 21), slice(13, 23))
    for got in _serve(monkeypatch, tmp_path, series, series, [step]):
        assert float(got["input"][flat].std()) < 0.5 * float(series[flat].std())
        assert torch.equal(got["target"], series)
    assert all(call["axes"] == (1, 2) for call in seen) and seen


def test_defacing_clears_input_and_target_alike_and_keeps_the_brain(monkeypatch, tmp_path):
    seen = _calls(monkeypatch, cleanup, "deface")
    series = route.frames(HEAD + 0.1)
    for got in _serve(monkeypatch, tmp_path, series, 2 * series, [{"name": "deface"}]):
        gone = got["input"][0] == 0
        assert 0.02 < float(gone.float().mean()) < 0.6
        assert torch.equal(gone, got["target"][0] == 0)
        assert float(gone[torch.as_tensor(BRAIN) > 0].float().mean()) < 0.01
    assert seen


def _bump() -> np.ndarray:
    x, y, z = np.meshgrid(*[np.arange(n, dtype=float) for n in route.SIZE], indexing="ij")
    return 2.0 * np.exp(-((x - 16) ** 2 + (y - 24) ** 2 + (z - 14) ** 2) / 49)


def _distorted(image, h) -> np.ndarray:
    y, rate, out = np.arange(image.shape[1], dtype=float), 1 + np.gradient(h, axis=1), 0 * image
    for i, k in np.ndindex(image.shape[0], image.shape[2]):
        out[i, :, k] = np.interp(y, y + h[i, :, k], image[i, :, k] / rate[i, :, k])
    return out


def test_a_pair_with_opposite_encoding_gives_the_field_and_one_geometry(monkeypatch, tmp_path):
    field, seen = _bump(), _calls(monkeypatch, cleanup, "estimate_susceptibility")
    image = gaussian_filter(HEAD, 0.6)
    up, down = _distorted(image, field), _distorted(image, -field)
    inside = BRAIN > 0
    before = np.abs(up - down)[inside].mean()
    steps = [{"name": "susceptibility_unwarp"}]
    for got in _serve(monkeypatch, tmp_path, route.frames(up), route.frames(down), steps):
        apart = (got["input"] - got["target"])[0].abs().numpy()[inside].mean()
        assert apart < 0.35 * before
        found = got["susceptibility_field"][0].numpy()
        assert np.abs(found - field)[inside].mean() < 0.5 * np.abs(field)[inside].mean()
    # Voxel axis 1 is the loader's phase_encode_axis -2 of (T, X, Y, Z).
    assert seen and {call["axis"] for call in seen} == {1}


def _turn(degrees, shift) -> np.ndarray:
    a = np.deg2rad(degrees)
    out = np.eye(4)
    out[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    out[:3, 3] = shift
    return out


def _seen_moved(moves, contrast=1.0) -> torch.Tensor:
    x = torch.as_tensor(gaussian_filter(route.small_head(contrast=contrast), 0.7))
    return torch.stack(
        [x if m is None else spatial.resample_to(x, GRID, GRID, spatial.invert(m)) for m in moves]
    )


def test_a_moving_series_is_laid_over_its_reference_and_the_target_follows(monkeypatch, tmp_path):
    moves = [None, _turn(4, (4, 0, 0)), _turn(-5, (0, -5, 2)), None]
    series, seen = _seen_moved(moves), _calls(monkeypatch, fmri, "correct_motion")
    before = (series - series[0])[:, BRAIN > 0].std()
    step = {"name": "series_motion_correction", "kwargs": {"target": "follow", "reference": 0}}
    for got in _serve(monkeypatch, tmp_path, series, series, [step]):
        assert (got["input"] - got["input"][0])[:, BRAIN > 0].std() < 0.5 * before
        assert torch.allclose(got["input"], got["target"], atol=1e-3)
        assert got["motion_parameters"].shape == (4, 6)
        np.testing.assert_allclose(got["motion_parameters"][1, :3], [4, 0, 0], atol=0.8)
        assert set(got["motion_covered"].unique().tolist()) <= {0.0, 1.0}
    assert seen


@pytest.mark.parametrize("orientation", [1.0, -1.0])
def test_a_diffusion_series_turns_its_directions(monkeypatch, tmp_path, orientation):
    """The directions are read, turned and served in the axes of the ``.bvec`` file."""
    moves = [None, _turn(9, (3, 0, 0)), None, _turn(-8, (0, 3, 0))]
    series = _seen_moved(moves)
    at = route.affine()
    at[0] *= orientation
    monkeypatch.setattr(route, "affine", lambda: at)
    if orientation < 0:
        series = series.flip(1)
    table = ([0, 1000, 1000, 1000], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.6, 0, 0.8]])
    seen = _calls(monkeypatch, cleanup, "correct_diffusion")
    step = {"name": "diffusion_motion_correction", "kwargs": {"kind": "rigid", "target": "keep"}}
    fields = {
        "enabled": True, "source": "yaml_inline", "fields": ["b_value", "bvec"], "strict": False,
    }  # fmt: skip
    # .bvec x runs along -x (RAS) for a positive determinant and along the voxel axis for a negative
    # one; both are -x here, so LPS is (x, -y, z) of the file.
    flip = np.array([1.0, -1.0, 1.0])
    want = np.array(table[1]) * flip
    want = np.stack([w if m is None else m[:3, :3].T @ w for w, m in zip(want, moves, strict=True)])
    for got in _serve(
        monkeypatch, tmp_path, series, series, [step],
        {"data__acquisition_metadata": fields}, table=table,
    ):  # fmt: skip
        turned = got["b_vectors"].numpy()
        assert np.abs(turned - want * flip).max() < 0.03
        assert np.abs(turned - table[1]).max() > 0.1
        assert torch.equal(got["target"], series)
    assert seen


TIMES = [round(2.0 * k / route.SIZE[2], 4) for k in range(route.SIZE[2])]


@pytest.mark.parametrize("times", ["sidecar", "header", "list"])
def test_slices_are_moved_to_one_time(monkeypatch, tmp_path, times):
    """A course sampled later in later slices becomes the same course in every slice."""
    n, seen = 24, _calls(monkeypatch, fmri, "correct_slice_timing")
    at = np.arange(n)[:, None] * 2.0 + np.array(TIMES)
    course = 10 + np.sin(2 * np.pi * at / 12)
    series = np.broadcast_to(course[:, None, None, :], (n, *route.SIZE)).astype(np.float32)
    route.write_corpus(
        tmp_path, series, series, sidecar={"SliceTiming": TIMES, "RepetitionTime": 2.0}
    )
    if times == "header":
        for path in tmp_path.glob("*_bold.nii"):
            raw = bytearray(path.read_bytes())
            raw[39] = 3 << 4  # dim_info: slices along voxel axis 2
            raw[122], raw[123] = 1, 2 | 8  # slice_code sequential; xyzt_units mm and s
            struct.pack_into("<f", raw, 132, 2.0 / route.SIZE[2])  # slice_duration
            path.write_bytes(raw)
    kwargs = {"target": "follow", "times": TIMES if times == "list" else times}
    if times == "list":
        kwargs["slice_axis"] = 2
    step = {"name": "slice_timing_correction", "kwargs": kwargs}
    for got in route.batches(monkeypatch, route.settings(tmp_path, [step])).values():
        x = got["input"][0][4:-4]
        assert float(x.std(-1).max()) < 0.1 * float(torch.as_tensor(series[4:-4]).std(-1).max())
        assert torch.equal(got["input"], got["target"])
    assert seen and {call["slice_axis"] for call in seen} == {2}


def test_smoothing_has_the_declared_width_in_millimetres(monkeypatch, tmp_path):
    point = np.zeros(route.SIZE, np.float32)
    point[16, 18, 15] = 1
    seen = _calls(monkeypatch, fmri, "smooth")
    step = {"name": "spatial_smoothing", "kwargs": {"fwhm_mm": 18.0}}
    series = route.frames(point)
    for got in _serve(monkeypatch, tmp_path, series, series, [step]):
        line = got["input"][2, :, 18, 15].numpy()
        spread = (line * (np.arange(len(line)) - 16) ** 2).sum() / line.sum()
        assert abs(6.0 * spread**0.5 * 2.3548 - 18.0) < 0.6
        assert torch.equal(got["target"], series)
    assert seen


def test_a_head_and_its_target_end_on_the_template(monkeypatch, tmp_path):
    seen = _calls(monkeypatch, spatial, "to_template")
    template = tmp_path / "template"
    template.mkdir()
    at = route.affine()
    at[:3, 3] += (0, 6, 0)
    want = torch.as_tensor(gaussian_filter(HEAD, 0.7))
    nii.save(nii.Nifti1Image(want.numpy(), at), str(template / "t1.nii"))
    moved = _seen_moved([_turn(5, (8, 0, 0))] * route.FRAMES)
    kwargs = {"template": str(template / "t1.nii"), "iterations": [5]}
    step = {"name": "normalise_to_template", "kwargs": kwargs}
    before = (moved[0] - want).abs().mean()
    for got in _serve(monkeypatch, tmp_path, moved, 2 * moved, [step]):
        assert (got["input"][0] - want).abs().mean() < 0.6 * before
        assert torch.allclose(2 * got["input"], got["target"], atol=1e-3)
    assert seen


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("deface", {}),
        ("gibbs_unringing", {}),
        ("n4_bias_correction", {}),
        ("normalise_to_template", {"template": "{template}", "iterations": [2]}),
        ("spatial_smoothing", {"fwhm_mm": 12.0}),
        ("susceptibility_unwarp", {"axis": 1}),
    ],
)
def test_a_paired_image_run_is_served_under_every_name_of_its_input(
    monkeypatch, tmp_path, name, kwargs
):
    """That route serves the input as ``image`` too: a face left there would still be there."""
    route.write_pairs(tmp_path, 0.5 * HEAD + 0.05, HEAD + 0.05)
    path = tmp_path / "template"
    path.mkdir()
    nii.save(nii.Nifti1Image(HEAD, route.affine()), str(path / "t1.nii"))
    kwargs = {k: str(path / "t1.nii") if v == "{template}" else v for k, v in kwargs.items()}
    plain = route.batches(monkeypatch, route.paired_settings(tmp_path, []))
    config = route.paired_settings(tmp_path, [{"name": name, "kwargs": kwargs}])
    for role, got in route.batches(monkeypatch, config).items():
        assert not torch.equal(got["input"], plain[role]["input"])
        assert torch.equal(got["image"], got["input"])
        moved = name in ("deface", "normalise_to_template", "susceptibility_unwarp")
        assert torch.equal(got["target"], plain[role]["target"]) != moved
