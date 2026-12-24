"""The reach ratchet: each shape that reaches an export counts, and each look-alike does not."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

_CI = Path(__file__).resolve().parents[3] / "scripts" / "ci"
_SPEC = importlib.util.spec_from_file_location("check_spectramr_io_reach", _CI / "check_spectramr_io_reach.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)
lib = sys.modules["_spectramr_io_reach_lib"]

SUBS = ["masks", "dispatch", "nex"]
EXT = "from spectramr.core.native_extension import extension_for\n"


def _reach(*sources: str) -> lib.Reach:
    return lib.Reach([ast.parse(s) for s in sources], SUBS)


def _unreached(source: str, export: str = "read_nifti") -> list[str]:
    return gate.unreached([export], [], _reach(source))


@pytest.mark.parametrize(
    "source",
    [
        "import spectramr_io\nspectramr_io.read_nifti(p)\n",  # direct
        "import spectramr_io as sio\nsio.read_nifti(p)\n",  # aliased import
        "from spectramr_io import read_nifti\n",  # from-import of the member
        "from spectramr_io import read_nifti as rn\n",  # aliased member
        "from spectramr_io import _native\n_native.read_nifti(p)\n",  # the native module
        "from spectramr_io import _native as n\nx = n\nx.read_nifti(p)\n",  # rebound alias
        "def f(p):\n    import spectramr_io\n    return spectramr_io.read_nifti(p)\n",  # local import
        "import spectramr_io\nys = [spectramr_io.read_nifti(p) for p in ps]\n",  # comprehension
        "import spectramr_io\nf = lambda p: spectramr_io.read_nifti(p)\n",  # lambda
        "import spectramr_io\ngetattr(spectramr_io, 'read_nifti')(p)\n",  # string-built, literal
        EXT + "ext = extension_for('u')\nfor n in ('read_nifti',):\n    getattr(ext, n)\n",  # loop
        EXT + "_S = ('read_nifti',)\next = extension_for('u')\nfs = [getattr(ext, n) for n in _S]\n",
        EXT + "ext = extension_for('u')\next.read_nifti(p)\n",  # accessor
        EXT + "extension_for('u')\\\n    .read_nifti(p)\n",  # continued line
        "from spectramr.core import native_extension\nnative_extension.spectramr_io.read_nifti(p)\n",
        "from spectramr.core.native_extension import spectramr_io as io\nio.read_nifti(p)\n",
        "import importlib\nm = importlib.import_module('spectramr_io')\nm.read_nifti(p)\n",
        "from spectramr.core import native_extension as ne\n"  # a src function returning a handle
        "def _io():\n    return ne.spectramr_io\n_io().read_nifti(p)\n",
        EXT + "class R:\n    def __init__(self):\n        self._x = extension_for('u')\n"
        "    def r(self, p):\n        return self._x.read_nifti(p)\n",  # attribute slot
        "require_symbols('E', 'v', ('read_nifti',))\n",  # symbol tuple
        EXT + "_SYMBOLS = ('read_nifti',)\nextension_for('u', _SYMBOLS)\n",  # symbol table
        EXT + "def syms():\n    return ('read_nifti',)\nextension_for('u', symbols=syms())\n",
        "import spectramr_io as s\ns.native_sub = 1\ns.masks.read_nifti(p)\n",  # via a submodule
        EXT + "def _crate():\n    return extension_for('u')\n_crate().read_nifti(p)\n",  # accessor function
        EXT + "def build(name, p):\n    return getattr(extension_for('u'), name)(p)\n"
        "build('read_nifti', p)\n",  # name passed to a getattr lookup
        EXT + "def build(p, *, name):\n    ext = extension_for('u')\n    return getattr(ext, name)(p)\n"
        "build(p, name='read_nifti')\n",  # ... by keyword
    ],
)
def test_each_reach_shape_counts(source: str) -> None:
    assert _unreached(source) == []


@pytest.mark.parametrize(
    ("source", "export"),
    [
        ("read_nifti(p)\n", "read_nifti"),  # bare name: the collision the old gate counted
        ("from mylib import read_nifti\nread_nifti(p)\n", "read_nifti"),  # another package's
        ("import torch\ntorch.load(p)\n", "load"),  # attribute on an unrelated module
        ("x.save(p)\n", "save"),  # attribute on an unknown object
        ("KEYS = {'read_nifti': 1}\n", "read_nifti"),  # string constant elsewhere
        ("import spectramr_io\nhasattr(spectramr_io, 'read_nifti')\n", "read_nifti"),  # probe
        ("import spectramr_io\ngetattr(spectramr_io, 'read_nifti', None)\n", "read_nifti"),
        (EXT + "ext = extension_for('u')\ngetattr(ext, name)\n", "read_nifti"),  # unresolved
        (EXT + "def build(name, p):\n    return getattr(extension_for('u'), name)(p)\n"
         "other('read_nifti', p)\n", "read_nifti"),  # the literal goes to another function
        (EXT + "def build(name, p):\n    return getattr(extension_for('u'), name)(p)\n"
         "build(n, p)\n", "read_nifti"),  # a call whose name is not a literal
        ("def build(name, p):\n    return getattr(thing, name)(p)\nbuild('read_nifti', p)\n",
         "read_nifti"),  # the lookup is not on the extension
        ("def fft2c(x):\n    return x\nfft2c(y)\n", "fft2c"),  # same-named local function
        ("from spectramr.infrastructure.physics.fft_ops import fft2c\nfft2c(x)\n", "fft2c"),
    ],
)
def test_look_alikes_stay_unreached(source: str, export: str) -> None:
    assert _unreached(source, export) == [export]


def test_tensor_op_reached_only_through_dispatch() -> None:
    for source in (
        "import spectramr_io\nspectramr_io.dispatch.op('reorient')(x)\n",
        "from spectramr_io.dispatch import op\nop('reorient')(x)\n",
        "from spectramr_io import dispatch as d\nd.op('reorient')(x)\n",
    ):
        assert gate.unreached([], ["reorient"], _reach(source)) == [], source
    for source in ("MODE = 'reorient'\n", "self.op('reorient')\n", "from x import op\nop('reorient')\n"):
        assert gate.unreached([], ["reorient"], _reach(source)) == ["op:reorient"], source


def test_the_native_extension_op_accessor_reaches_its_literal_ops() -> None:
    bound = "from spectramr.core import native_extension\n_op = native_extension.op('why')\n"
    assert gate.unreached([], ["reorient"], _reach(bound + "_op('reorient')(x)\n")) == []
    for source in (
        bound,  # the accessor alone reaches nothing
        bound + "_op(NAME)(x)\n",
        "_op = other.op('why')\n_op('reorient')(x)\n",
        "from spectramr.core import native_extension\nnative_extension.op('reorient')\n",
    ):
        assert gate.unreached([], ["reorient"], _reach(source)) == ["op:reorient"], source


def test_facade_namespace_counts_through_its_package() -> None:
    assert gate.unreached(["_masks"], [], _reach("import spectramr_io\nspectramr_io.masks.x\n")) == []
    assert gate.unreached(["_masks"], [], _reach("import spectramr_io\n")) == ["_masks"]


_CARRIER = "from spectramr.core.native_extension import extension_for\nnative = extension_for('u')\n"


def test_handles_and_tables_cross_modules() -> None:
    texts = {
        "pkg._native": _CARRIER,
        "pkg.user": "from pkg._native import native\nnative.read_nifti(p)\n",  # no seed token
        "pkg.sub.__init__": "from .._native import native\nnative.write_png(p)\n",  # relative
        "pkg.tables": "SYMS = ('read_gifti',)\n",
        "pkg.probe": EXT + "from pkg.tables import SYMS\nextension_for('u', SYMS)\n",
        "pkg.funcs": "def wanted():\n    return ('read_cifti',)\n",
        "pkg.probe2": EXT + "from pkg.funcs import wanted\nextension_for('u', wanted())\n",
        "pkg.unrelated": "def f():\n    return read_png(p)\n",
    }
    reach, parsed = lib.scan(texts, SUBS)
    assert {"read_nifti", "write_png", "read_gifti", "read_cifti"} <= reach.names
    assert "read_png" not in reach.names
    assert parsed == len(texts) - 1  # the unrelated module is never parsed
    full = lib.Reach([ast.parse(t) for t in texts.values()], SUBS, texts.keys())
    assert full.names == reach.names


def test_unparseable_src_raises_instead_of_skipping() -> None:
    with pytest.raises(SyntaxError):
        lib.scan({"m": "import spectramr_io\ndef (:\n"}, SUBS)


def test_findings_cover_parity_new_and_stale() -> None:
    reach = _reach("import spectramr_io\nspectramr_io.noise_power_ref(x)\nspectramr_io.read_nifti(p)\n")
    installed = ["read_nifti", "write_png", "noise_power_ref", "trajectory_bins"]
    parity = {"noise_power_ref", "trajectory_bins"}
    lines = gate.findings(installed, [], parity, reach, ["gone_export"])
    assert lines == [
        "PARITY-ONLY export reached by src (the production wheel lacks it): noise_power_ref",
        "UNREACHED export not in baseline: write_png",
        "STALE baseline row (reached or no longer exported; delete it): gone_export",
    ]
    clean = _reach("import spectramr_io\nspectramr_io.read_nifti(p)\n")
    assert gate.findings(installed, [], parity, clean, ["write_png"]) == []


def test_baseline_rows_may_carry_a_reason(tmp_path: Path) -> None:
    f = tmp_path / "b.txt"
    f.write_text("# header\nload  # new in the wheel\n\nsave\n")
    assert gate.read_list(f) == ["load", "save"]


def test_not_importable_is_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> None:
        raise ImportError("no wheel")

    monkeypatch.setattr(gate, "_load_exports", boom)
    assert gate.main([]) == 2


def test_parity_list_is_sorted_unique_and_disjoint_from_the_baseline() -> None:
    parity = gate.read_list(gate.PARITY_ONLY)
    assert parity == sorted(set(parity)) and parity
    assert not set(parity) & set(gate.read_list(gate.BASELINE))
