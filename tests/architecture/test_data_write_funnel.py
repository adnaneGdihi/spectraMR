"""Direct writes of arrays, images and volumes anywhere in ``src/spectramr`` may only fall.

``WriterService`` (``spectramr/data/plane/writers/``) is the one owner of array-to-file; its
encoders are native, so no module may call the libraries. The writes it does not own yet
(checkpoint-adjacent stores, report caches, the volumes backend) are baselined per
file and per call in ``_data_write_funnel_baseline.json``: a count above its baseline fails, and a
count below it fails too, so every routed site lowers the baseline in the same change.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from tests.architecture._data_write_funnel import count_direct_writes, diff, scan

BASELINE_FILE = Path(__file__).parent / "_data_write_funnel_baseline.json"


def _baseline() -> dict[str, dict[str, int]]:
    return json.loads(BASELINE_FILE.read_text())


@pytest.mark.architecture
def test_direct_writes_do_not_rise() -> None:
    rises, _ = diff(scan(), _baseline())
    assert not rises, "direct writes rose above the baseline (use WriterService):\n" + "\n".join(
        rises
    )


@pytest.mark.architecture
def test_the_baseline_is_lowered_when_a_write_is_routed() -> None:
    _, falls = diff(scan(), _baseline())
    assert not falls, "direct writes fell: lower _data_write_funnel_baseline.json:\n" + "\n".join(
        falls
    )


@pytest.mark.architecture
class TestDetectorIsNotVacuous:
    """One plant per write shape the counter claims (non-negotiable 15)."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("import nibabel as nib\nnib.save(img, p)\n", {"nib.save": 1}),
            ("import nibabel\nnibabel.save(img, p)\n", {"nib.save": 1}),
            ("from nibabel import save\nsave(img, p)\n", {"nib.save": 1}),
            ("import nibabel as nib\nnib.loadsave.save(img, p)\n", {"nib.save": 1}),
            ("def f(img, p):\n    import nibabel as nib\n    nib.save(img, p)\n", {"nib.save": 1}),
            ("nib.Nifti1Image(a, aff).to_filename(p)\n", {"to_filename": 1}),
            ("import SimpleITK as sitk\nsitk.WriteImage(img, p)\n", {"sitk.WriteImage": 1}),
            ("from PIL import Image\nImage.fromarray(a).save(p)\n", {"PIL.Image.save": 1}),
            ("import PIL.Image\nPIL.Image.fromarray(a).convert('L').save(p)\n",
             {"PIL.Image.save": 1}),
            ("from PIL import Image\nimg = Image.fromarray(a)\nimg.save(p)\n",
             {"PIL.Image.save": 1}),
            ("from PIL import Image\nwith Image.open(q) as im:\n    small = im.resize(s)\n"
             "small.save(p)\n", {"PIL.Image.save": 1}),
            ("from torchvision.utils import save_image\nsave_image(t, p)\n",
             {"torchvision.save_image": 1}),
            ("import matplotlib.image as mpimg\nmpimg.imsave(p, a)\n", {"imsave": 1}),
            ("import matplotlib.pyplot as plt\nplt.imsave(p, a)\n", {"imsave": 1}),
            ("import imageio.v3 as iio\niio.imwrite(p, a)\n", {"imageio.imwrite": 1}),
            ("import numpy as np\nnp.save(p, a)\n", {"np.save": 1}),
            ("from numpy import savez\nsavez(p, a=a)\n", {"np.savez": 1}),
            ("import numpy\nnumpy.savez_compressed(p, a=a)\n", {"np.savez_compressed": 1}),
            ("import h5py\nh5py.File(p, 'w')\n", {"h5py.File(write)": 1}),
            ("import h5py\nh5py.File(p, mode='a')\n", {"h5py.File(write)": 1}),
            ("import h5py\nh5py.File(p, mode)\n", {"h5py.File(write)": 1}),
            ("from h5py import File as F\nF(p, 'x')\n", {"h5py.File(write)": 1}),
            ("from s.utils.safe_io import atomic_publish\nimport numpy as np\n"
             "atomic_publish(p, lambda tmp: np.save(tmp, a))\n", {"np.save": 1}),
        ],
    )  # fmt: skip
    def test_every_write_shape_is_counted(self, src: str, expected: dict) -> None:
        assert dict(count_direct_writes(src)) == expected

    @pytest.mark.parametrize(
        "src",
        [
            "import h5py\nh5py.File(p)\n",
            "import h5py\nh5py.File(p, 'r')\n",
            "import h5py\nh5py.File(p, mode='r')\n",
            "state.save()\n",
            "scripted.save(p)\n",
            "import torch\ntorch.save(obj, p)\n",
            "import json as np\nnp.save(p, a)\n",
            '"""Never calls ``nib.save`` or ``Image.fromarray(a).save``."""\n',
            "from PIL import Image\nimg = load()\nimg.save(p)\n",
            "import matplotlib.pyplot as plt\nplt.savefig(p)\n",
        ],
    )
    def test_reads_figures_and_other_saves_are_not_counted(self, src: str) -> None:
        assert count_direct_writes(src) == Counter()

    def test_scan_counts_a_plant_anywhere_in_the_tree(self, tmp_path) -> None:
        root = tmp_path / "src" / "spectramr"
        (root / "infrastructure").mkdir(parents=True)
        (root / "data" / "plane" / "writers").mkdir(parents=True)
        (root / "infrastructure" / "planted.py").write_text(
            "from PIL import Image\nImage.fromarray(a).save(p)\n"
        )
        writes = "import nibabel as nib\nnib.save(i, p)\n"
        (root / "data" / "plane" / "writers" / "encoders.py").write_text(writes)
        assert scan(root, tmp_path / "src") == {
            "spectramr/data/plane/writers/encoders.py": {"nib.save": 1},
            "spectramr/infrastructure/planted.py": {"PIL.Image.save": 1},
        }

    def test_a_planted_rise_and_a_new_file_are_reported(self) -> None:
        base = {"spectramr/x.py": {"np.save": 1}}
        rises, falls = diff(
            {"spectramr/x.py": {"np.save": 2}, "spectramr/y.py": {"np.save": 1}}, base
        )
        assert len(rises) == 2 and not falls

    def test_a_baseline_that_is_too_high_fails(self) -> None:
        base = {"spectramr/x.py": {"np.save": 2}}
        rises, falls = diff({"spectramr/x.py": {"np.save": 1}}, base)
        assert falls and not rises
