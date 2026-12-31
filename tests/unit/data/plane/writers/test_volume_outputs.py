import nibabel as nib
import numpy as np

from spectramr.data.plane.writers.volume_outputs import write_volume_outputs


def test_writes_volume_gaussians_and_surface(tmp_path):
    occupancy = np.zeros((6, 6, 6))
    occupancy[2:4, 2:4, 2:4] = 1.0
    write_volume_outputs(
        tmp_path, "case", occupancy, {"gaussians": np.ones((3, 7)), "occupancy": occupancy}
    )
    assert nib.load(tmp_path / "case.nii.gz").shape == (6, 6, 6)
    ply = (tmp_path / "case.ply").read_text().splitlines()
    assert "element vertex 3" in ply and len(ply) - ply.index("end_header") - 1 == 3
    assert (tmp_path / "case.obj").read_text().startswith("v ")
