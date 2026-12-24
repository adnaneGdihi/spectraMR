"""Direct file opens inside ``spectramr/data/`` (outside ``readers/``) may only fall.

The reader facade (``spectramr/data/readers``) is the one home of format decoding. Until each
remaining open is routed through it, the open sites are baselined per file and per call in
``_data_io_funnel_baseline.json``: a count above its baseline fails, and a count below it fails
too, so every fall is recorded by lowering the baseline in the same change. The baseline never
rises (non-negotiable 20).
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest

from ._fitness_lib import dotted_parts, import_bindings

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "src" / "spectramr" / "data"
FUNNEL_HOME = "spectramr/data/readers/"
BASELINE_FILE = Path(__file__).parent / "_data_io_funnel_baseline.json"

#: ``(module, attribute)`` -> the reported call name. ``module`` is the real module the call
#: resolves to, so ``np.load``, ``numpy.load`` and ``from numpy import load`` all count.
DIRECT_OPENS: dict[tuple[str, str], str] = {
    ("numpy", "load"): "np.load",
    ("h5py", "File"): "h5py.File",
    ("nibabel", "load"): "nib.load",
    ("pydicom", "dcmread"): "pydicom.dcmread",
    ("SimpleITK", "ReadImage"): "sitk.ReadImage",
    ("scipy.io", "loadmat"): "scipy.io.loadmat",
    ("PIL.Image", "open"): "PIL.Image.open",
    ("torch", "load"): "torch.load",
    ("pickle", "load"): "pickle.load",
    ("pydicom", "read_file"): "pydicom.read_file",
    ("nibabel.freesurfer", "read_morph_data"): "nib.freesurfer.read_morph_data",
    ("nibabel.freesurfer", "read_geometry"): "nib.freesurfer.read_geometry",
    ("nibabel.freesurfer", "read_annot"): "nib.freesurfer.read_annot",
    ("nibabel.freesurfer", "read_label"): "nib.freesurfer.read_label",
    ("nibabel.Nifti1Image", "from_bytes"): "Nifti1Image.from_bytes",
    ("nibabel.Nifti2Image", "from_bytes"): "Nifti2Image.from_bytes",
    ("nibabel.Nifti1Image", "from_filename"): "Nifti1Image.from_filename",
    ("nibabel.Nifti2Image", "from_filename"): "Nifti2Image.from_filename",
}


def count_direct_opens(source: str) -> Counter[str]:
    """Calls to a direct file opener in ``source``, by reported name. AST, so prose is ignored."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return Counter()
    bound = import_bindings(tree)
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        parts = dotted_parts(node.func)
        if not parts:
            continue
        if len(parts) == 1:
            if parts[0] not in bound:
                continue
            mod, _, fn = bound[parts[0]].rpartition(".")
            name = DIRECT_OPENS.get((mod, fn))
        else:
            head, *middle, attr = parts
            name = DIRECT_OPENS.get((".".join([bound.get(head, head), *middle]), attr))
        if name is not None and not _opens_for_writing(node):
            found[name] += 1
    return found


def _opens_for_writing(call: ast.Call) -> bool:
    """A literal write mode ("w", "a", "x", "r+"); writes belong to the write-funnel gate."""
    mode = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and any(flag in mode.value for flag in "wax+")
    )


def _scan(root: Path = DATA_ROOT, rel_to: Path = REPO_ROOT / "src") -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(rel_to).as_posix()
        if rel.startswith(FUNNEL_HOME):
            continue
        found = count_direct_opens(path.read_text(encoding="utf-8"))
        if found:
            counts[rel] = dict(found)
    return counts


def _baseline() -> dict[str, dict[str, int]]:
    return json.loads(BASELINE_FILE.read_text())


def _diff(actual: dict[str, dict[str, int]], base: dict[str, dict[str, int]]):
    rises, falls = [], []
    for file in sorted(set(actual) | set(base)):
        for call in sorted(set(actual.get(file, {})) | set(base.get(file, {}))):
            a, b = actual.get(file, {}).get(call, 0), base.get(file, {}).get(call, 0)
            if a > b:
                rises.append(f"  {file}  {call}: {b} -> {a}")
            elif a < b:
                falls.append(f"  {file}  {call}: {b} -> {a}")
    return rises, falls


@pytest.mark.architecture
def test_direct_opens_in_the_data_layer_do_not_rise() -> None:
    rises, _ = _diff(_scan(), _baseline())
    assert not rises, (
        "direct file opens rose above the baseline (route through readers.read):\n"
        + ("\n".join(rises))
    )


@pytest.mark.architecture
def test_the_baseline_is_lowered_when_an_open_is_routed() -> None:
    _, falls = _diff(_scan(), _baseline())
    assert not falls, (
        "direct file opens fell: lower _data_io_funnel_baseline.json to match:\n" + "\n".join(falls)
    )


@pytest.mark.architecture
class TestDetectorIsNotVacuous:
    """One plant per shape the counter claims, per non-negotiable 15."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("import numpy as np\nnp.load(p)\n", {"np.load": 1}),
            ("import numpy\nnumpy.load(p)\n", {"np.load": 1}),
            ("from numpy import load\nload(p)\n", {"np.load": 1}),
            ("import h5py\nh5py.File(p)\n", {"h5py.File": 1}),
            ("from h5py import File as F\nF(p)\n", {"h5py.File": 1}),
            ("import nibabel as nib\nnib.load(p)\n", {"nib.load": 1}),
            ("import pydicom\npydicom.dcmread(p)\n", {"pydicom.dcmread": 1}),
            ("import SimpleITK as sitk\nsitk.ReadImage(p)\n", {"sitk.ReadImage": 1}),
            ("import scipy.io\nscipy.io.loadmat(p)\n", {"scipy.io.loadmat": 1}),
            ("from PIL import Image\nImage.open(p)\n", {"PIL.Image.open": 1}),
            ("import torch\ntorch.load(p)\n", {"torch.load": 1}),
            ("import pickle\npickle.load(h)\n", {"pickle.load": 1}),
            ("import pydicom\npydicom.read_file(p)\n", {"pydicom.read_file": 1}),
            (
                "import nibabel as nib\nnib.freesurfer.read_morph_data(p)\n",
                {"nib.freesurfer.read_morph_data": 1},
            ),
            (
                "from nibabel import freesurfer as fs\nfs.read_geometry(p)\n",
                {"nib.freesurfer.read_geometry": 1},
            ),
            ("import nibabel as nib\nnib.Nifti1Image.from_bytes(b)\n", {"Nifti1Image.from_bytes": 1}),
            (
                "from nibabel import Nifti2Image as N\nN.from_filename(p)\n",
                {"Nifti2Image.from_filename": 1},
            ),
        ],
    )
    def test_every_opener_spelling_is_counted(self, src: str, expected: dict) -> None:
        assert dict(count_direct_opens(src)) == expected

    @pytest.mark.parametrize(
        "call", ['h5py.File(p, "w")', 'h5py.File(p, mode="a")', 'h5py.File(p, "r+")']
    )
    def test_a_write_mode_open_is_not_a_read(self, call: str) -> None:
        assert count_direct_opens(f"import h5py\n{call}\n") == {}

    @pytest.mark.parametrize("call", ['h5py.File(p, "r")', "h5py.File(p, mode)", "h5py.File(p)"])
    def test_a_read_or_unknown_mode_is_still_counted(self, call: str) -> None:
        assert count_direct_opens(f"import h5py\n{call}\n") == {"h5py.File": 1}

    def test_prose_and_references_are_not_counted(self) -> None:
        src = (
            '"""Never calls ``np.load`` or ``h5py.File`` here."""\n'
            "import numpy as np\n"
            "HAS = getattr(np.load, '__code__', None)\n"
        )
        assert count_direct_opens(src) == Counter()

    def test_a_shadowing_import_is_not_the_library(self) -> None:
        assert count_direct_opens("import json as np\nnp.load(p)\n") == Counter()

    def test_scan_counts_a_planted_open_and_exempts_the_facade(self, tmp_path) -> None:
        root = tmp_path / "src" / "spectramr" / "data"
        (root / "datasets").mkdir(parents=True)
        (root / "readers").mkdir(parents=True)
        (root / "datasets" / "planted.py").write_text(
            "import numpy as np\nnp.load(p)\nnp.load(q)\n"
        )
        (root / "readers" / "facade.py").write_text("import numpy as np\nnp.load(p)\n")
        found = _scan(root, tmp_path / "src")
        assert found == {"spectramr/data/datasets/planted.py": {"np.load": 2}}

    def test_a_planted_rise_is_reported(self) -> None:
        base = {"spectramr/data/x.py": {"np.load": 1}}
        rises, falls = _diff({"spectramr/data/x.py": {"np.load": 2}}, base)
        assert rises and not falls

    def test_a_planted_fall_is_reported(self) -> None:
        base = {"spectramr/data/x.py": {"np.load": 2}}
        rises, falls = _diff({"spectramr/data/x.py": {"np.load": 1}}, base)
        assert falls and not rises
