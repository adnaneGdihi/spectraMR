"""The data reads below are spectramr_io's; no library read call survives in the listed code."""

from __future__ import annotations

import ast
from collections.abc import Iterable

import pytest

from ._fitness_lib import SRC_ROOT, forbidden_shapes, parse_file, qualified_functions
from .test_data_io_funnel import DIRECT_OPENS

#: Every call that opens a file is named once, by ``test_data_io_funnel.DIRECT_OPENS``. Added here are
#: the module-wide families, where any reference reads or builds from a file.
_MODULE_WIDE_READS = frozenset({
    "nibabel.freesurfer.*", "nibabel.gifti.*", "nibabel.cifti2.*", "nibabel.Nifti1Image.*",
    "nibabel.Nifti2Image.*", "nibabel.nifti1.*", "nibabel.nifti2.*", "pydicom.filereader.*", "scipy.io.*",
})  # fmt: skip
_LIBRARY_READS = frozenset(f"{mod}.{attr}" for mod, attr in DIRECT_OPENS) | _MODULE_WIDE_READS

#: Helpers a listed function calls that still read through a library, with the reason.
EXEMPT_HELPERS: dict[str, dict[str, str]] = {
    "data/inspect/loader.py": {
        "_decode_dicom_member": "spectramr_io would apply RescaleSlope to an in-memory archive member",
        "_decode_png_member": "an in-memory PNG member has no path for spectramr_io to open",
    },
}

#: File -> the functions that must hold no library read; ``None`` is the whole file. What stays
#: out of a file's list still reads through the library: swmr and v7.3 ``.mat`` HDF5 reads,
#: DICOM, JPEG, ``.npz`` members by name, checkpoints.
OWNED: dict[str, frozenset[str] | None] = {
    "data/io_strategies.py": frozenset({
        "load_tensor_from_file", "load_h5_dataset_if_present", "NiftiStrategy.load_reference_volume",
        "NiftiStrategy.read_spacing_mm", "lazy_load_nifti",
    }),
    "data/plane/datasets/cine.py": None,
    "data/plane/datasets/quantitative.py": None,
    "data/plane/datasets/cortical_surface.py": None,
    "data/builders/eval_dataset_builder.py": frozenset({"_load_pt"}),
    "data/builders/lazy_encode.py": frozenset({"LazyEncodeWrapper._load_cached"}),
    "data/inspect/loader.py": frozenset({"_decode_member_image", "_h5_mid_slice"}),
    "data/hardware_warp_artifacts.py": None,
    "data/index/inference_manifest.py": None,
    "data/profiler.py": frozenset({"profile_nifti", "profile_dicom", "profile_ismrmrd"}),
    "data/readers/acquisition_metadata.py": frozenset({"_from_dicom_path"}),
    "data/ismrmrd_limits.py": None,
    "data/kspace_volume_stack.py": None,
    "data/index/fastmri_brain_groups.py": None,
    "data/m4raw/coil_maps.py": frozenset({"read_map_meta", "load_coil_maps"}),
    "data/m4raw/coil_map_quality.py": frozenset({"load_leading_eigenvalue"}),
    # LearnedPatternAccelerator.get_acceleration_mask is native_mask; spectramr_io reads pattern_path.
    "infrastructure/physics/sampling/native_spec.py": frozenset({"native_mask"}),
    "data/regions/mask_cache.py": None,
    "data/encodings.py": frozenset({"read_nifti", "read_nifti_geometry"}),
    "infrastructure/physics/integration.py": None,
    "infrastructure/calibration/vf_residual_score.py": None,
    "infrastructure/training/strategies/twin_dps_strategy.py": None,
}  # fmt: skip


def library_read_violations(
    source: str | ast.Module, functions: frozenset[str] | None = None, skip: Iterable[str] = ()
):
    """Each library read in ``source``, or only in the named functions and the helpers they call."""
    return forbidden_shapes(
        source, calls=_LIBRARY_READS, within=functions, follow_helpers=True, skip=skip
    )


def test_the_listed_code_reads_no_file_through_a_library() -> None:
    bad = {
        rel: v
        for rel, fns in OWNED.items()
        if (
            v := library_read_violations(
                parse_file(SRC_ROOT / rel), fns, EXEMPT_HELPERS.get(rel, ())
            )
        )
    }
    assert bad == {}


def test_every_listed_function_exists() -> None:
    for rel, fns in OWNED.items():
        defined = set(qualified_functions(parse_file(SRC_ROOT / rel)))
        assert (fns or set()) | set(EXEMPT_HELPERS.get(rel, ())) <= defined, rel


def test_every_exempt_helper_still_reads_through_a_library() -> None:
    """An exemption that no longer excuses a read is stale and goes."""
    for rel, helpers in EXEMPT_HELPERS.items():
        tree = parse_file(SRC_ROOT / rel)
        for name in helpers:
            assert library_read_violations(tree, frozenset({name})), (rel, name)


@pytest.mark.parametrize(
    "planted",
    [
        "import torch\ndef f(p):\n    return torch.load(p, weights_only=True)\n",
        "import numpy as np\ndef f(p):\n    return np.load(p)\n",
        "import numpy\ndef f(p):\n    return numpy.load(p)\n",
        "import nibabel as nib\ndef f(p):\n    return nib.load(p)\n",
        "import nibabel\ndef f(p):\n    return nibabel.load(p).affine\n",
        "import nibabel as nib\ndef f(p):\n    return nib.freesurfer.read_morph_data(p)\n",
        "import h5py\ndef f(p):\n    with h5py.File(p) as h:\n        return h\n",
        "import pickle\ndef f(h):\n    return pickle.load(h)\n",
        "from PIL import Image\ndef f(p):\n    return Image.open(p)\n",
        "import pydicom\ndef f(p):\n    return pydicom.dcmread(p)\n",
        "from pydicom import dcmread\ndef f(p):\n    return dcmread(p)\n",
        "import pydicom as dcm\ndef f(p):\n    return dcm.dcmread(p, stop_before_pixels=True, force=True)\n",
        "from pydicom import dcmread as rd\ndef f(p):\n    return rd(p, stop_before_pixels=True)\n",
        "import pydicom\ndef f(p):\n    return pydicom.read_file(p)\n",
        "import pydicom.filereader as fr\ndef f(p):\n    return fr.dcmread(p)\n",
        "from pydicom.filereader import dcmread\ndef f(p):\n    return dcmread(p)\n",
        "import SimpleITK as sitk\ndef f(p):\n    return sitk.ReadImage(p)\n",
        "import scipy.io\ndef f(p):\n    return scipy.io.loadmat(p)\n",
        "from scipy.io import loadmat\ndef f(p):\n    return loadmat(p)\n",
        "from numpy import load\ndef f(p):\n    return load(p)\n",
        "import numpy as xp\ndef f(p):\n    return xp.load(p)\n",
        "import torch as t\ndef f(p):\n    return t.load(p)\n",
        "from torch import load\ndef f(p):\n    return load(p)\n",
        "import nibabel.gifti as g\ndef f(p):\n    return g.read(p)\n",
        "from nibabel import gifti\ndef f(p):\n    return gifti.read(p)\n",
        "from nibabel.gifti import read\ndef f(p):\n    return read(p)\n",
        "import nibabel.cifti2 as c2\ndef f(p):\n    return c2.load(p)\n",
        "import nibabel as nib\ndef f(p):\n    return nib.cifti2.Cifti2Image.from_filename(p)\n",
        "from nibabel.cifti2 import Cifti2Image\ndef f(p):\n    return Cifti2Image.from_filename(p)\n",
        "import nibabel as nib\ndef f(b):\n    return nib.Nifti1Image.from_bytes(b)\n",
        "from nibabel import Nifti2Image as N\ndef f(b):\n    return N.from_bytes(b)\n",
        "from nibabel.nifti1 import Nifti1Image\ndef f(p):\n    return Nifti1Image.from_filename(p)\n",
        "import nibabel.nifti2 as n2\ndef f(b):\n    return n2.Nifti2Image.from_bytes(b)\n",
        "import nibabel.freesurfer as fs\ndef f(p):\n    return fs.read_morph_data(p)\n",
        "import h5py as h\ndef f(p):\n    return h.File(p)\n",
        "import numpy as np\nasync def f(p):\n    return np.load(p)\n",
        "import numpy\ndef f(p):\n    return __import__('numpy').load(p)\n",
        "import importlib\ndef f(p):\n    return importlib.import_module('nibabel').load(p)\n",
        "from importlib import import_module as im\ndef f(p):\n    return im('numpy').load(p)\n",
        "import numpy as np\ndef f(p):\n    return getattr(np, 'load')(p)\n",
        "def f(p):\n    return getattr(__import__('torch'), 'load')(p)\n",
        "import pickle\ndef f(h):\n    return pickle.load(h)\n",
        "import nibabel as nib\ndef f(b):\n    return nib.Nifti1Image.from_bytes(b)\n",
    ],
)
def test_a_planted_library_read_turns_the_detector_red(planted: str) -> None:
    assert library_read_violations(planted)
    assert library_read_violations(planted, frozenset({"f"}))


def test_a_read_outside_the_listed_function_is_not_this_gates_to_flag() -> None:
    src = "import numpy as np\ndef kept(p):\n    return np.load(p)\ndef owned(p):\n    return 1\n"
    assert library_read_violations(src, frozenset({"owned"})) == []
    assert library_read_violations(src, frozenset({"kept"}))


def test_a_routed_read_is_not_a_violation() -> None:
    src = "from spectramr.data.io_strategies import read_tensor_native\ndef f(p):\n    return read_tensor_native(p)\n"
    assert library_read_violations(src) == []


def test_a_helper_a_listed_function_calls_is_scanned() -> None:
    src = (
        "import numpy as np\n"
        "def owned(p):\n    return _decode(p)\n"
        "def _decode(p):\n    return np.load(p)\n"
    )
    assert library_read_violations(src, frozenset({"owned"}))
    assert library_read_violations(src, frozenset({"owned"}), skip=("_decode",)) == []


def test_a_method_helper_called_through_self_is_scanned() -> None:
    src = (
        "import numpy as np\n"
        "class C:\n    def owned(self, p):\n        return self._read(p)\n"
        "    def _read(self, p):\n        return np.load(p)\n"
    )
    assert library_read_violations(src, frozenset({"C.owned"}))


def test_a_method_is_not_reachable_by_its_bare_name() -> None:
    src = "import numpy as np\nclass C:\n    def read(self, p):\n        return np.load(p)\n"
    assert set(qualified_functions(ast.parse(src))) == {"C.read"}
    assert library_read_violations(src, frozenset({"read"})) == []
    assert library_read_violations(src, frozenset({"C.read"}))
