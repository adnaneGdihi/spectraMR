"""The run: its record, its output folder, its device, and what stays in memory."""

import hashlib

import numpy as np
import pytest

from spectramr import __version__
from spectramr.infrastructure.analysis import runner
from tests.unit.infrastructure.analysis._route import analyse, nifti

SMOOTH = {"name": "smooth", "reads": {"image": "bold"}, "options": {"fwhm_mm": 4}}
QUALITY = {"name": "quality", "reads": {"series": "smooth.image"}}


@pytest.fixture
def inputs(tmp_path) -> dict:
    series = 10 + np.random.default_rng(0).standard_normal((6, 6, 4, 8))
    return {"bold": {"kind": "series", "path": nifti(tmp_path, "bold", series), "tr_s": 2}}


def test_the_record_can_repeat_the_run(tmp_path, inputs) -> None:
    done = analyse(tmp_path, inputs, [{**SMOOTH, "write": False}, QUALITY])
    record = done.provenance
    assert (done.code, record["status"]) == (0, "complete")
    assert record["spectramr"] == __version__ and record["spectramr_io"]["version"]
    assert (record["device"]["device"], record["device"]["source"]) == ("cpu", "cli")
    [file] = record["inputs"]["bold"]["files"]
    data = (tmp_path / "bold.nii.gz").read_bytes()
    assert file["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["config"]["analysis"]["steps"][0]["options"] == {"fwhm_mm": 4}
    smooth, quality = record["steps"]
    assert smooth["library"] == ["spectramr_io.fmri.smooth"]
    assert smooth["options"] == {"fwhm_mm": 4.0} and smooth["outputs"] == {}
    assert not (done.root / "smooth").exists()
    assert quality["reads"] == {"series": ["smooth.image"]}
    assert quality["outputs"] == {"tsnr": "quality/tsnr.nii.gz", "dvars": "quality/dvars.tsv"}
    assert "not a clinical tool" in record["notice"]


def test_every_option_is_recorded_with_its_default(tmp_path) -> None:
    path = nifti(tmp_path, "image", np.ones((8, 8, 8)))
    step = {"name": "unring", "reads": {"image": "image"}, "options": {"axes": [0, 1]}}
    done = analyse(tmp_path, {"image": {"kind": "volume", "path": path}}, [step])
    options = done.provenance["steps"][0]["options"]
    assert options == {"axes": [0, 1], "shifts": 20, "window": [1, 3]}


def test_outputs_are_not_overwritten_unasked(tmp_path, inputs, caplog) -> None:
    assert analyse(tmp_path, inputs, [SMOOTH]).code == 0
    assert analyse(tmp_path, inputs, [SMOOTH]).code == 2
    assert "is not empty; pass --overwrite" in caplog.text
    assert analyse(tmp_path, inputs, [SMOOTH], "--overwrite").code == 0
    other = tmp_path / "other"
    assert analyse(tmp_path, inputs, [SMOOTH], "--output", str(other)).code == 0
    assert (other / "provenance.json").is_file()


def test_a_value_is_let_go_after_its_last_reader(tmp_path, inputs, monkeypatch) -> None:
    live, free = [], runner._Values.free

    def spy(self, refs):
        free(self, refs)
        live.append(sorted(self._live))

    monkeypatch.setattr(runner._Values, "free", spy)
    assert analyse(tmp_path, inputs, [SMOOTH, QUALITY]).code == 0
    assert live == [["smooth.image"], []]


def test_a_step_that_breaks_its_declaration_fails_the_run(tmp_path, inputs, monkeypatch) -> None:
    from dataclasses import replace

    from spectramr.infrastructure.analysis import ANALYSIS_STEPS

    broken = replace(ANALYSIS_STEPS["smooth"], run=lambda o, **k: {"picture": k["image"]})
    monkeypatch.setitem(ANALYSIS_STEPS, "smooth", broken)
    done = analyse(tmp_path, inputs, [SMOOTH])
    assert done.code == 1 and done.provenance["status"] == "failed"
    assert done.provenance["failed_step"] == "smooth"
    assert "declares ['image'] but returned ['picture']" in done.provenance["error"]


def test_a_failed_write_fails_the_run_and_names_its_step(tmp_path, inputs, monkeypatch) -> None:
    from dataclasses import replace

    from spectramr.data.analysis import KINDS

    def full(path, value):
        raise OSError("disk full")

    monkeypatch.setitem(KINDS, "series", replace(KINDS["series"], write=full))
    done = analyse(tmp_path, inputs, [SMOOTH, QUALITY])
    record = done.provenance
    assert (done.code, record["status"], record["failed_step"]) == (1, "failed", "smooth")
    assert "disk full" in record["error"] and record["inputs"]["bold"]["files"][0]["sha256"]


def test_only_a_time_axis_keeps_the_repetition_time(tmp_path) -> None:
    """A map of components has four axes too, and its zooms must not hold a time."""
    from spectramr.data.readers import read

    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((3, 12))
    vectors /= np.linalg.norm(vectors, axis=0)
    text = "\n".join(" ".join(map(str, row)) for row in vectors)
    (tmp_path / "a.bvec").write_text(text + "\n")
    (tmp_path / "a.bval").write_text(" ".join(["0", "0", *["1000", "2000"] * 5]) + "\n")
    path = nifti(tmp_path, "dwi", 100 + rng.random((3, 3, 3, 12)))
    given = {
        "dwi": {"kind": "series", "path": path, "tr_s": 7},
        "table": {"kind": "gradients", "path": str(tmp_path / "a.bval"),
                  "bvec": str(tmp_path / "a.bvec")},
    }  # fmt: skip
    steps = [
        {"name": "smooth", "reads": {"image": "dwi"}, "options": {"fwhm_mm": 1}},
        {"name": "noddi", "reads": {"series": "smooth.image", "gradients": "table"}},
    ]
    done = analyse(tmp_path, given, steps)
    assert done.code == 0
    assert read(done.path("smooth.image", ".nii.gz")).attrs["tr"] == 7
    assert read(done.path("noddi.direction", ".nii.gz")).attrs["tr"] != 7


def test_without_an_accelerator_the_run_is_refused(tmp_path, inputs, monkeypatch, caplog) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("FORCE_CPU", raising=False)
    done = analyse(tmp_path, inputs, [SMOOTH], device=None)
    assert done.code != 0 and not done.root.exists()
    assert "--device cpu" in caplog.text


@pytest.mark.gpu
def test_cuda_computes_on_cuda_and_agrees_with_the_cpu(tmp_path, monkeypatch) -> None:
    import torch

    from spectramr.data.analysis import Image
    from tests.unit.infrastructure.analysis._head import grid_affine, head

    size, affine = (40, 48, 40), grid_affine((40, 48, 40), 4.2)
    moved = np.eye(4)
    moved[:3, 3] = [4, -3, 2]
    rng = np.random.default_rng(0)
    series = head(size, affine)[0][..., None] + 0.05 * rng.standard_normal((*size, 6))
    inputs = {
        "fixed": {"kind": "volume", "path": nifti(tmp_path, "fixed", head(size, affine)[0], affine)},
        "moving": {
            "kind": "volume", "path": nifti(tmp_path, "moving", head(size, affine, moved)[0], affine),
        },
        "bold": {"kind": "series", "path": nifti(tmp_path, "bold", series, affine), "tr_s": 2},
    }  # fmt: skip
    steps = [
        SMOOTH,
        QUALITY,
        {"name": "brain_mask", "reads": {"image": "fixed"}},
        {"name": "n4", "reads": {"image": "fixed", "mask": "brain_mask.mask"}},
        {"name": "register", "reads": {"fixed": "fixed", "moving": "moving"}},
        {"name": "unring", "reads": {"image": "bold"}, "options": {"axes": [0, 1]}},
    ]
    devices, write = [], runner._write

    def spy(step, outputs, *where):
        devices.extend(v.data.device.type for v in outputs.values() if isinstance(v, Image))
        return write(step, outputs, *where)

    monkeypatch.setattr(runner, "_write", spy)
    folders = {d: tmp_path / d for d in ("cpu", "cuda")}
    results = {}
    for device, folder in folders.items():
        folder.mkdir()
        devices.clear()
        results[device] = analyse(folder, inputs, steps, device=device)
        assert results[device].code == 0 and set(devices) == {device}
    torch.cuda.synchronize()
    for ref, atol in (("smooth.image", 1e-4), ("quality.tsnr", 0.05), ("n4.image", 0.02),
                      ("register.image", 0.02), ("unring.image", 0.05)):  # fmt: skip
        gap = np.abs(results["cuda"].image(ref) - results["cpu"].image(ref))
        assert np.median(gap) <= atol, ref
