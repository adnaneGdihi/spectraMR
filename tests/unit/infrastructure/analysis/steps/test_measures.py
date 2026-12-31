"""Measures of labels and velocity through ``spectramr analyse``, against arithmetic."""

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._route import analyse, nifti

VOXEL = np.diag([2.0, 2.0, 4.0, 1.0])  # 0.016 mL


def test_organ_and_ventricle(tmp_path) -> None:
    labels = np.zeros((20, 20, 8), "int16")
    labels[4:14, 5:10, 2:6] = 7
    beat = np.zeros((20, 20, 8, 3), "int16")
    for frame, half in enumerate((6, 4, 5)):  # blood shrinks to end systole in frame 1
        beat[10 - half : 10 + half, 10 - half : 10 + half, 1:7, frame] = 1
    beat[0, :, :, :] = 2
    inputs = {
        "organs": {"kind": "labels", "path": nifti(tmp_path, "organs", labels, VOXEL)},
        "beat": {"kind": "label_series", "path": nifti(tmp_path, "beat", beat, VOXEL)},
    }
    steps = [
        {"name": "organ_measures", "reads": {"labels": "organs"}, "options": {"ids": [7]}},
        {
            "name": "ventricle_function",
            "reads": {"labels": "beat"},
            "options": {"blood": 1, "myocardium": 2, "heart_rate_bpm": 60},
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    organ = done.json("organ_measures.report")["organs"]["7"]
    assert organ["volume_ml"] == pytest.approx(10 * 5 * 4 * 0.016)
    assert done.column("organ_measures.organs", "voxels").tolist() == [200]
    heart = done.json("ventricle_function.report")
    edv, esv = 144 * 6 * 0.016, 64 * 6 * 0.016
    assert (heart["ed_frame"], heart["es_frame"]) == (0, 1)
    assert heart["edv_ml"] == pytest.approx(edv)
    fraction = heart["ejection_fraction"]
    assert fraction == pytest.approx((edv - esv) / edv, rel=1e-6) or fraction == pytest.approx(
        100 * (edv - esv) / edv, rel=1e-6
    )
    assert "not clinical" in heart["notice"]
    assert done.column("ventricle_function.volumes", "volume_ml")[1] == pytest.approx(esv)


def test_wall_thickness_of_a_ring(tmp_path) -> None:
    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    x, y = np.meshgrid(np.arange(80) - 40, np.arange(80) - 40, indexing="ij")
    r = np.hypot(x, y)
    labels = np.zeros((80, 80, 6), "int16")
    labels[(r < 28) & (r >= 18)] = 2
    labels[r < 18] = 1
    labels[(np.hypot(x + 40, y) < 14) & (r >= 28)] = 3
    inputs = {"heart": {"kind": "labels", "path": nifti(tmp_path, "heart", labels, affine)}}
    options = {"blood": 1, "myocardium": 2, "right_blood": 3, "base": "last"}
    steps = [{"name": "wall_thickness", "reads": {"labels": "heart"}, "options": options}]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    table = "wall_thickness.segments"
    np.testing.assert_allclose(done.column(table, "thickness_mm"), 10.0, atol=0.6)
    assert len(done.table(table)["name"]) == 16 and "basal anterior" in done.table(table)["name"]


@pytest.mark.parametrize("moving", [False, True])
def test_vessel_flow(tmp_path, moving) -> None:
    lumen = np.zeros((16, 16, 1), "uint8")
    lumen[4:8, 4:9] = 1  # 20 pixels of 4 mm2
    speed = np.array([10.0, 30.0, -5.0, 5.0])
    velocity = np.where(lumen[..., None] == 1, speed, 99.0)
    drawn = lumen[..., None].repeat(4, -1) if moving else lumen
    inputs = {
        "velocity": {"kind": "series", "path": nifti(tmp_path, "velocity", velocity, VOXEL)},
        "lumen": {
            "kind": "mask_series" if moving else "mask",
            "path": nifti(tmp_path, "lumen", drawn, VOXEL),
        },
    }
    steps = [
        {
            "name": "vessel_flow_measures",
            "reads": {"velocity": "velocity", "lumen": "lumen"},
            "options": {"period_ms": 1000},
        }
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    flow = speed * 80 / 100  # mL/s
    np.testing.assert_allclose(done.column("vessel_flow_measures.frames", "flow_ml_s"), flow)
    assert done.json("vessel_flow_measures.report")["net_ml"] == pytest.approx(flow.mean())
