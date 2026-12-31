"""What the headers and the small files already refuse, through ``spectramr analyse --check``."""

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._route import AFFINE, analyse, nifti, text

SHAPE = (6, 6, 4)
EVENTS = "onset\tduration\ttrial_type\n0\t4\ttask\n"
MODEL = {
    "name": "first_level",
    "reads": {"series": "bold", "events": "events"},
    "options": {"contrasts": {"task": {"task": 1}}},
}


def _inputs(folder, shape=(*SHAPE, 12), **bold) -> dict:
    return {
        "bold": {"kind": "series", "path": nifti(folder, "bold", np.ones(shape)), "tr_s": 2} | bold,
        "events": {"kind": "table", "path": text(folder, "events.tsv", EVENTS)},
    }


def _refused(folder, inputs, steps, caplog) -> str:
    done = analyse(folder, inputs, steps, "--check")
    assert done.code == 2 and not done.root.exists()
    return caplog.text


def test_a_right_config_passes_and_runs_nothing(tmp_path, capsys) -> None:
    done = analyse(tmp_path, _inputs(tmp_path), [MODEL], "--check")
    assert done.code == 0 and not done.root.exists()
    assert "ok: first_level" in capsys.readouterr().out


def test_a_missing_file(tmp_path, caplog) -> None:
    inputs = _inputs(tmp_path, path=str(tmp_path / "gone.nii.gz"))
    assert "gone.nii.gz" in _refused(tmp_path, inputs, [MODEL], caplog)


def test_a_file_of_another_layout_or_suffix(tmp_path, caplog) -> None:
    said = _refused(tmp_path, _inputs(tmp_path, SHAPE), [MODEL], caplog)
    assert "'series' has 4 axes" in said
    inputs = _inputs(tmp_path, path=text(tmp_path, "bold.txt", "x"))
    assert "is not a .nii.gz or .nii file" in _refused(tmp_path, inputs, [MODEL], caplog)


def test_an_unknown_repetition_time_through_a_chain(tmp_path, caplog) -> None:
    smooth = {"name": "smooth", "reads": {"image": "bold"}, "options": {"fwhm_mm": 4}}
    model = MODEL | {"reads": {"series": "smooth.image", "events": "events"}}
    said = _refused(tmp_path, _inputs(tmp_path, tr_s=None), [smooth, model], caplog)
    assert "'first_level' needs the repetition time: the header of 'bold'" in said


def test_a_contrast_of_a_condition_that_the_events_lack(tmp_path, caplog) -> None:
    model = MODEL | {"options": {"contrasts": {"x": {"tusk": 1}}}}
    said = _refused(tmp_path, _inputs(tmp_path), [model], caplog)
    assert "contrasts use ['tusk']" in said and "'task'" in said


@pytest.mark.parametrize("fault", ["shape", "affine"])
def test_images_on_two_grids(tmp_path, caplog, fault) -> None:
    shape = (6, 6, 5) if fault == "shape" else SHAPE
    affine = AFFINE + np.eye(4)[[0]].T @ [[0, 0, 0, 0.5]] if fault == "affine" else AFFINE
    mask = {"kind": "mask", "path": nifti(tmp_path, "mask", np.ones(shape, "uint8"), affine)}
    model = MODEL | {"reads": MODEL["reads"] | {"mask": "mask"}}  # ty: ignore[unsupported-operator]
    said = _refused(tmp_path, _inputs(tmp_path) | {"mask": mask}, [model], caplog)
    assert "'mask'" in said and "is not on the grid of 'series'" in said


def test_one_variance_per_effect(tmp_path, caplog) -> None:
    paths = [nifti(tmp_path, f"e{i}", np.ones(SHAPE)) for i in range(3)]
    inputs = {
        "effects": {"kind": "volume", "paths": paths},
        "variances": {"kind": "volume", "paths": paths[:2]},
    }
    step = {"name": "group", "reads": {"effects": "effects", "variances": "variances"}}
    assert "one effect, variance and design row per subject" in _refused(
        tmp_path, inputs, [step], caplog
    )
