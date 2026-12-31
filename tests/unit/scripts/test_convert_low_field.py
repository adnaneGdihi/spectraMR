"""The command line of the low-field converter, on a synthetic head."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "convert_low_field", ROOT / "scripts" / "data" / "scanner_twin" / "convert_low_field.py"
)
assert SPEC is not None and SPEC.loader is not None
script = importlib.util.module_from_spec(SPEC)
sys.modules["convert_low_field"] = script
SPEC.loader.exec_module(script)


def _head(folder: Path) -> list[str]:
    """A lopsided head: white matter, a ventricle, and one bright spot, 2.5 mm voxels."""
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, 48)] * 3, indexing="ij")
    labels = np.where(x**2 / 0.5 + y**2 / 0.8 + z**2 / 0.7 < 1, 2, 0)
    labels[(x**2 + (y - 0.2) ** 2 + z**2) < 0.05] = 4
    labels[((x - 0.3) ** 2 + (y - 0.4) ** 2 + (z - 0.3) ** 2) < 0.03] = 3
    texture = np.random.default_rng(0).normal(size=labels.shape)
    head = labels > 0
    images = {
        "t1w": head * (300.0 - 60 * labels + 4 * texture) * (1 + 0.2 * x),
        "t2w": head * (40.0 + 50 * labels + 4 * texture),
        "labels": labels.astype(float),
    }
    argv = []
    for key, values in images.items():
        image = sitk.GetImageFromArray(values.astype(np.float32))
        image.SetSpacing([2.5] * 3)
        sitk.WriteImage(image, str(folder / f"{key}.nii.gz"))
        argv += [f"--{key}", str(folder / f"{key}.nii.gz")]
    return argv


def test_raw_scans_become_pairs_with_the_flags_stamped(tmp_path):
    argv = _head(tmp_path)
    argv += ["--protocol", "hyperfine_rc8_axial", "--out", str(tmp_path / "out"), "--seed", "1"]
    argv += ["--device", "cpu", "--noise-scale", "0.5", "--target-grid", "anatomy"]
    manifest = script.main(argv)
    assert manifest.is_file()
    volumes = json.loads((tmp_path / "out" / "provenance.json").read_text())["volumes"]
    assert sorted(volumes) == ["person_T1w_00", "person_T2w_00"]
    options = volumes["person_T1w_00"]["options"]
    assert (options["noise_scale"], options["target_grid"]) == (0.5, "anatomy")


def test_a_person_is_named_by_files_or_by_a_list(tmp_path):
    common = ["--protocol", "hyperfine_rc8_axial", "--out", str(tmp_path), "--seed", "1"]
    for argv in (common, [*common, "--t1w", "a.nii"]):
        with pytest.raises(SystemExit):
            script.main([*argv, "--device", "cpu"])


def test_a_converter_with_its_own_noise_turns_ours_off(tmp_path):
    argv = [*_head(tmp_path), "--protocol", "hyperfine_rc8_axial", "--seed", "1", "--device", "cpu"]
    argv += ["--converter", "histogram", "--contrasts", "T1w"]
    script.main([*argv, "--out", str(tmp_path / "out")])
    record = json.loads((tmp_path / "out" / "provenance.json").read_text())["volumes"]
    made = record["person_T1w_00"]
    assert made["converter"]["step"] == "histogram" and made["options"]["noise_scale"] == 0.0
    with pytest.raises(ValueError, match="already provides noise"):
        script.main([*argv, "--out", str(tmp_path / "x"), "--noise-scale", "1"])
    with pytest.raises(SystemExit):
        script.main([*argv, "--out", str(tmp_path / "x"), "--checkpoint", "T1w"])
