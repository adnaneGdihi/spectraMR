"""Planted violations for P1, the Python transform sublayer gate, and for the file-read shapes the
owner of "a transform reads a file" (``test_data_io_funnel.py``) does and does not see."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture.test_data_io_funnel import count_direct_opens
from tests.architecture.test_data_sublayers import scan

T = "spectramr/data/plane/project/planted.py"


def _tree(tmp_path: Path, rel: str, text: str) -> Path:
    root = tmp_path / "spectramr"
    for pkg in ("", "data", "data/plane", "data/plane/project", "data/plane/datasets", "data/builders", "data/readers"):
        (root / pkg).mkdir(parents=True, exist_ok=True)
        (root / pkg / "__init__.py").touch()
    for mod in ("data/plane/datasets/m4raw.py", "data/plane/project/normalization.py"):
        (root / mod).touch()
    (tmp_path / rel).write_text(text, encoding="utf-8")
    return root


RED = {
    "transform_from_import": (T, "from spectramr.data.plane.datasets.m4raw import X\n",
                              "spectramr.data.plane.datasets.m4raw"),
    "transform_function_local": (
        T, "def f():\n    from spectramr.data.plane.datasets.m4raw import X\n    return X\n",
        "spectramr.data.plane.datasets.m4raw",
    ),
    "transform_aliased_import": (T, "import spectramr.data.plane.datasets.m4raw as maps\n",
                                 "spectramr.data.plane.datasets.m4raw"),
    "transform_relative_import": (T, "from ..datasets import m4raw\n",
                                  "spectramr.data.plane.datasets.m4raw"),
    "transform_package_import": (T, "from spectramr.data.plane import datasets\n", "spectramr.data.plane.datasets"),
    "transform_import_module_literal": (
        T, "import importlib\nm = importlib.import_module('spectramr.data.plane.datasets.m4raw')\n",
        "spectramr.data.plane.datasets.m4raw",
    ),
    "transform_type_checking_import": (
        T, "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from spectramr.data.plane.datasets import m4raw\n",
        "spectramr.data.plane.datasets.m4raw",
    ),
    "transform_imports_a_builder": (T, "from spectramr.data.builders import x\n", "spectramr.data.builders"),
}


@pytest.mark.parametrize("shape", sorted(RED))
def test_p1_plant_turns_red(tmp_path, shape: str) -> None:
    rel, text, target = RED[shape]
    assert f"{rel} -> {target}" in scan(_tree(tmp_path, rel, text))


GREEN = {
    "comment_and_string": (T, "# from spectramr.data.plane.datasets import x\nS = 'spectramr.data.plane.datasets.x'\n"),
    "transform_on_transforms": (T, "from spectramr.data.plane.project.normalization import N\n"),
    "a_name_that_only_starts_like_datasets": (T, "from spectramr.data.plane.datasets_index import x\n"),
}


@pytest.mark.parametrize("shape", sorted(GREEN))
def test_p1_compliant_stays_green(tmp_path, shape: str) -> None:
    rel, text = GREEN[shape]
    assert scan(_tree(tmp_path, rel, text)) == set()


def test_p1_an_unparsable_member_says_so(tmp_path) -> None:
    with pytest.raises(AssertionError, match="does not parse"):
        scan(_tree(tmp_path, T, "def (:\n"))


@pytest.mark.parametrize(
    "text",
    [
        "import h5py\nh5py.File(p, 'r')\n",
        "import h5py as h\nh.File(p, 'r')\n",
        "from h5py import File as F\nF(p, 'r')\n",
        "def f(p):\n    import nibabel as nib\n    return nib.load(p)\n",
    ],
    ids=["h5py_file", "aliased_module", "aliased_member", "function_local_nib_load"],
)
def test_the_funnel_sees_a_transform_opening_a_file(text: str) -> None:
    """P1's "transforms open no file" is owned by the funnel, which counts these shapes."""
    assert sum(count_direct_opens(text).values()) == 1


@pytest.mark.xfail(
    strict=True,
    reason="Known blindness of test_data_io_funnel.py (its owner extends DIRECT_OPENS): text reads "
    "are not counted, so dwi_metadata.py:76,88, acquisition_params_extractors.py:171 and "
    "acquisition_metadata_readers.py:52 are unseen. XPASS means the funnel sees them: drop this.",
)
@pytest.mark.parametrize(
    "text",
    ["text = path.read_text()\n", "with path.open('r') as f:\n    pass\n", "with open(p) as f:\n    pass\n"],
    ids=["path_read_text", "path_open", "builtin_open"],
)
def test_the_funnel_does_not_yet_see_a_text_read(text: str) -> None:
    assert sum(count_direct_opens(text).values()) == 1
