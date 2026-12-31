"""Functional MRI through ``spectramr analyse``, on series whose answer is known."""

import json

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._route import analyse, nifti, text

SHAPE, T, TR = (8, 8, 4), 80, 2.0
EVENTS = "onset\tduration\ttrial_type\n" + "".join(f"{t}\t10\ttask\n" for t in range(10, 150, 40))


def _response(times: np.ndarray) -> np.ndarray:
    from spectramr_io import fmri
    from spectramr_io.functional_paradigm import Events

    task = Events(tuple(range(10, 150, 40)), (10.0,) * 4)
    return fmri.design_matrix({"task": task}, times, high_pass_s=None).matrix[:, 0]


def _active() -> np.ndarray:
    region = np.zeros(SHAPE, bool)
    region[2:5, 2:5, 1:3] = True
    return region


def test_slice_timing_then_first_level_finds_the_planted_effect(tmp_path) -> None:
    rng = np.random.default_rng(0)
    times = np.array([0.0, 1.0, 0.5, 1.5])
    series = 100 + 0.5 * rng.standard_normal((*SHAPE, T))
    for z, start in enumerate(times):
        series[:, :, z] += 3.0 * _active()[:, :, z, None] * _response(np.arange(T) * TR + start)
    inputs = {
        "bold": {"kind": "series", "path": nifti(tmp_path, "bold", series), "tr_s": TR},
        "events": {"kind": "table", "path": text(tmp_path, "events.tsv", EVENTS)},
        "brain": {"kind": "mask", "path": nifti(tmp_path, "brain", np.ones(SHAPE, "uint8"))},
    }
    steps = [
        {
            "name": "slice_timing",
            "reads": {"series": "bold"},
            "options": {"slice_times_s": times.tolist(), "slice_axis": 2},
        },
        {
            "name": "first_level",
            "id": "model",
            "reads": {"series": "slice_timing.series", "events": "events", "mask": "brain"},
            "options": {
                "contrasts": {"task": {"task": 1}},
                "f_contrasts": {"any": [{"task": 1}]},
                "threshold": "fdr",
            },
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    effect, found = done.image("model.task_effect"), done.image("model.task_significant") == 1
    assert effect[_active()].mean() == pytest.approx(3.0, abs=0.15)
    assert found[_active()].all() and found[~_active()].mean() < 0.05
    np.testing.assert_allclose(
        done.image("model.any_f"), done.image("model.task_t") ** 2, rtol=1e-3, atol=1e-3
    )
    report = done.json("model.report")
    assert report["reference_s"] == 0.75  # carried from slice_timing
    assert report["contrasts"]["task"]["degrees_of_freedom"] == T - len(done.table("model.design"))
    assert "spectramr_io.fmri.correct_slice_timing" in done.provenance["steps"][0]["library"]


def test_the_design_uses_the_response_of_the_options(tmp_path) -> None:
    path = nifti(tmp_path, "bold", np.random.default_rng(4).random((2, 2, 2, T)))
    inputs = {
        "bold": {"kind": "series", "path": path, "tr_s": TR},
        "events": {"kind": "table", "path": text(tmp_path, "events.tsv", EVENTS)},
    }
    options = {"contrasts": {"task": {"task": 1}}, "noise": "ols", "reference_s": 0}
    read = {"series": "bold", "events": "events"}
    late = {**options, "hrf": {"response_delay_s": 9.0}}
    steps = [
        {"name": "first_level", "id": "usual", "reads": read, "options": options},
        {"name": "first_level", "id": "late", "reads": read, "options": late},
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    usual, late = (done.column(f"{n}.design", "task") for n in ("usual", "late"))
    np.testing.assert_allclose(usual, _response(np.arange(T) * TR), atol=1e-6)
    center = np.arange(T) * TR
    assert (late * center).sum() / late.sum() > (usual * center).sum() / usual.sum() + 1.5


@pytest.mark.parametrize("source", ["options", "sidecar", "header", "far end first"])
def test_slice_times_from_three_sources_agree(tmp_path, source) -> None:
    nib = pytest.importorskip("nibabel")
    from spectramr_io import fmri

    series = np.random.default_rng(3).standard_normal((3, 3, 4, 20)).astype("float32")
    times = [0.0, 1.0, 0.5, 1.5]  # alternating upwards, 0.5 s apart
    image = nib.Nifti1Image(series, np.eye(4))
    image.header.set_zooms((1, 1, 1, TR))
    image.header.set_xyzt_units("mm", "sec")
    image.header.set_dim_info(slice=2)
    image.header.set_slice_duration(0.5)
    image.header["slice_code"], image.header["slice_end"] = 3, 3
    nib.save(image, tmp_path / "bold.nii")
    inputs = {"bold": {"kind": "series", "path": str(tmp_path / "bold.nii")}}
    step = {"name": "slice_timing", "reads": {"series": "bold"}}
    if source in ("sidecar", "far end first"):
        doc = {"SliceTiming": times}
        if source == "far end first":
            doc = {"SliceTiming": times[::-1], "SliceEncodingDirection": "k-"}
        path = text(tmp_path, "bold.json", json.dumps(doc))
        inputs["sidecar"] = {"kind": "json", "path": path}
        step["reads"]["sidecar"] = "sidecar"
    if source != "header":
        step["options"] = {"slice_axis": 2}
    if source == "options":
        step["options"]["slice_times_s"] = times  # ty: ignore[invalid-assignment]
    done = analyse(tmp_path, inputs, [step])
    assert done.code == 0
    import torch

    want = fmri.correct_slice_timing(
        torch.from_numpy(series), times, TR, slice_axis=2, reference_s=0.75
    )
    np.testing.assert_allclose(done.image("slice_timing.series"), want.numpy(), atol=1e-6)


def test_motion_is_recovered_and_its_parameters_are_confounds(tmp_path) -> None:
    grid = np.stack(np.meshgrid(*[np.arange(24.0)] * 3, indexing="ij"))

    def blobs(shift: float) -> np.ndarray:
        at = [((10, 12, 11), 5.0, 100), ((15, 8, 14), 3.0, 80), ((7, 15, 8), 2.5, 60)]
        return sum(
            a * np.exp(-((((grid.T - c) - [shift, 0, 0]) ** 2).sum(-1).T) / (2 * s * s))  # ty: ignore[unsupported-operator]
            for c, s, a in at
        )

    moved = [0.0, 0.0, 0.5, 1.0, 1.0]  # voxels of 3 mm
    series = np.stack([blobs(m) for m in moved], -1)
    path = nifti(tmp_path, "bold", series, np.diag([3.0, 3.0, 3.0, 1.0]))
    steps = [
        {"name": "motion_correct", "reads": {"series": "bold"}, "options": {"reference": 0}},
        {"name": "quality", "reads": {"series": "motion_correct.series"}},
    ]
    done = analyse(tmp_path, {"bold": {"kind": "series", "path": path}}, steps)
    assert done.code == 0
    # +x voxels are RAS right, which is -x in LPS.
    np.testing.assert_allclose(
        done.column("motion_correct.parameters", "trans_x"), -3.0 * np.array(moved), atol=0.1
    )
    fd = done.column("motion_correct.framewise_displacement", "framewise_displacement")
    np.testing.assert_allclose(fd, [0, 0, 1.5, 1.5, 0], atol=0.25)
    inside = done.image("motion_correct.covered") == 1
    corrected = done.image("motion_correct.series")
    assert np.abs(corrected - series[..., :1])[inside].max() < 3 < np.abs(np.ptp(series, -1)).max()


def test_quality_smooth_and_seed_correlation(tmp_path) -> None:
    rng = np.random.default_rng(1)
    course = rng.standard_normal(T)
    series = 100 + 2.0 * rng.standard_normal((*SHAPE, T))
    series[0, 0] = 100 + course
    seed = np.zeros(SHAPE, "uint8")
    seed[0, 0, 0] = 1
    inputs = {
        "bold": {"kind": "series", "path": nifti(tmp_path, "bold", series)},
        "seed": {"kind": "mask", "path": nifti(tmp_path, "seed", seed)},
    }
    steps = [
        {"name": "quality", "reads": {"series": "bold"}},
        {"name": "seed_correlation", "reads": {"series": "bold", "seed": "seed"}},
        {"name": "smooth", "reads": {"image": "bold"}, "options": {"fwhm_mm": 6}},
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    np.testing.assert_allclose(
        done.image("quality.tsnr"), series.mean(-1) / series.std(-1, ddof=1), rtol=1e-4
    )
    r = done.image("seed_correlation.correlation")
    np.testing.assert_allclose(r[0, 0], 1.0, atol=1e-5)
    assert np.abs(r[2:]).max() < 0.5
    assert done.image("smooth.image")[4, 4, 2].std() < 0.5 * series[4, 4, 2].std()


def test_group_and_sign_flip_over_many_subjects(tmp_path) -> None:
    rng = np.random.default_rng(2)
    effects = [2.0 * _active() + 0.3 * rng.standard_normal(SHAPE) for _ in range(10)]
    age = np.linspace(-1, 1, 10)
    paths = [nifti(tmp_path, f"e{i}", e) for i, e in enumerate(effects)]
    flat = [nifti(tmp_path, f"v{i}", np.full(SHAPE, 0.01)) for i in range(10)]
    design = "mean\tage\n" + "".join(f"1\t{a}\n" for a in age)
    inputs = {
        "effects": {"kind": "volume", "paths": paths},
        "variances": {"kind": "volume", "paths": flat},
        "design": {"kind": "table", "path": text(tmp_path, "design.tsv", design)},
    }
    steps = [
        {
            "name": "group",
            "reads": {"effects": "effects", "variances": "variances", "design": "design"},
            "options": {
                "contrasts": {"mean": {"mean": 1}, "age": {"age": 1}},
                "threshold": "bonferroni",
            },
        },
        {
            "name": "sign_flip",
            "reads": {"effects": "effects"},
            "options": {"permutations": 1024, "cluster_t": 3.0},
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    np.testing.assert_allclose(done.image("group.mean_effect"), np.mean(effects, 0), atol=0.1)
    found = done.image("group.mean_significant") == 1
    assert found[_active()].mean() > 0.9 and not found[~_active()].any()
    assert done.image("group.age_significant").sum() == 0
    assert (done.image("sign_flip.p_voxel")[_active()] < 0.05).all()
    assert (done.image("sign_flip.p_cluster")[_active()] < 0.05).all()
    assert done.json("sign_flip.report")["subjects"] == 10
