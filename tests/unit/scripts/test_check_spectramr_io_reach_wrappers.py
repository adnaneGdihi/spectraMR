"""The reach ratchet follows public wrappers into the wheel's Python, and nothing else.

Every case under ``REACHED`` read as unreached on the gate before it followed wrappers (red-first);
every case under ``STAYS_UNREACHED`` is a violation the gate must keep reporting.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

_CI = Path(__file__).resolve().parents[3] / "scripts" / "ci"
_SPEC = importlib.util.spec_from_file_location(
    "check_spectramr_io_reach", _CI / "check_spectramr_io_reach.py"
)
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)
lib = sys.modules["_spectramr_io_reach_lib"]
wg = sys.modules["_spectramr_io_wheel_graph"]

WHEEL = {
    "spectramr_io.__init__": "from spectramr_io import _native\nfrom spectramr_io._native import *\n",
    "spectramr_io.dispatch": (
        "def op(name, *t, **kw):\n    from spectramr_io import coverage\n"
        "    return coverage.TENSOR_OPS[name]\n"
        "_BACKENDS = {}\ndef _cuda(n):\n    from spectramr_io import _native\n"
        "    return _native.gpu_stage_run(n)\n_BACKENDS['cuda'] = _cuda\n"
        "def device_of(d):\n    return d in _BACKENDS and sorted(_BACKENDS)\n"
        "def apply(d):\n    return _BACKENDS[d](1)\n"
    ),
    "spectramr_io.coverage": (
        "from spectramr_io import selection\n"
        "TENSOR_OPS = {'select:topk': {'cpu': selection.topk_cpu}}\n"
        "def violations(ops=TENSOR_OPS):\n    return [o for o in TENSOR_OPS]\n"
    ),
    "spectramr_io.selection": (
        "from spectramr_io import _native\nTOPK = 'select:topk'\n"
        "def topk(x):\n    from spectramr_io import dispatch\n    return dispatch.op(TOPK, x)\n"
        "def topk_cpu(x):\n    return _native.topk_into(x)\n"
        "def unused_wrapper(x):\n    return _native.argsort_into(x)\n"
        "def probe():\n    return hasattr(_native, 'kth_value_into')\n"
        "def doc(x):\n    '''calls _native.minmax_into'''\n    # _native.zscore_into(x)\n    return x\n"
    ),
    "spectramr_io.hermitian": (
        "from spectramr_io._native import eigh_into as _e\nEIGH = 'linalg:eigh'\n"
        "def eigh(x):\n    from spectramr_io.dispatch import op\n    return op(EIGH, x)\n"
        "def eigh_cpu(x):\n    return _e(x)\n"
        "def eigh_cuda(x):\n    return _helper(x)\n"
        "def _helper(x):\n    return _helper2(x)\n"
        "def _helper2(x):\n    from spectramr_io import _native\n    return getattr(_native, 'gpu_eigh')(x)\n"
    ),
    "spectramr_io.coil_ops": (
        "from . import _native\nfrom .hermitian import EIGH\nMIX = 'coils:mix'\n"
        "def coil_mix(x):\n    from .dispatch import op\n    return op(MIX, x)\n"
        "def mix_cpu(x):\n    return _native.coil_mix_into(x)\n"
        "class Mixer:\n    def run(self, x):\n        return _native.gpu_coil_mix(x)\n"
        "def via_constant(x):\n    from spectramr_io import dispatch\n    return dispatch.op(EIGH, x)\n"
    ),
    "spectramr_io.cyc": (
        "def a():\n    return b()\n"
        "def b():\n    from spectramr_io import _native\n    _native.cycle_into()\n    return a()\n"
    ),
}
LAZY = {"eigh": "hermitian", "topk": "selection"}
OPS = {
    "select:topk": [("spectramr_io.selection", "topk_cpu")],
    "linalg:eigh": [
        ("spectramr_io.hermitian", "eigh_cpu"),
        ("spectramr_io.hermitian", "eigh_cuda"),
    ],
    "coils:mix": [("spectramr_io.coil_ops", "mix_cpu"), "percentile_numpy"],  # a root-name entry
    "norm:percentile": [("spectramr_io.norm", "p")],
}
NATIVE = [
    "topk_into",
    "argsort_into",
    "kth_value_into",
    "minmax_into",
    "zscore_into",
    "eigh_into",
    "gpu_eigh",
    "coil_mix_into",
    "gpu_coil_mix",
    "gpu_stage_run",
    "cycle_into",
    "percentile_numpy",
]
GRAPH = wg.WheelGraph(WHEEL, NATIVE, LAZY, OPS)
SUBS = ["selection", "hermitian", "coil_ops", "dispatch", "coverage", "cyc", "_native"]
EXT = "from spectramr.core.native_extension import extension_for, extension_submodule\n"
H = EXT + "_h = extension_submodule('u', 'hermitian')\n"


def _missing(source: str, wanted: list[str], graph: object = GRAPH) -> set[str]:
    reach = lib.Reach([ast.parse(source)], SUBS)
    names = [w for w in wanted if not w.startswith("op:")]
    ops = [w[3:] for w in wanted if w.startswith("op:")]
    return set(gate.unreached(names, ops, reach, graph))


EIGH = ["eigh_into", "gpu_eigh", "op:linalg:eigh"]
TOPK = ["topk_into", "op:select:topk"]
REACHED = {
    "lazy root name": ("import spectramr_io\nspectramr_io.eigh(x)\n", EIGH),
    "aliased root import": ("import spectramr_io as sio\nsio.eigh(x)\n", EIGH),
    "accessor submodule handle": (H + "_h.eigh(x)\n", EIGH),
    "bound attribute (rank_select shape)": (
        EXT + "_s = extension_submodule('u', 'selection', ('topk',))\ntopk = _s.topk\n",
        TOPK,
    ),
    "symbols probe on the submodule": (
        EXT + "extension_submodule('u', 'selection', ('topk',))\n",
        TOPK,
    ),
    "symbols keyword and name keyword": (
        EXT + "extension_submodule('u', name='selection', symbols=['topk'])\n",
        TOPK,
    ),
    "from-import of the wrapper": ("from spectramr_io.selection import topk\ntopk(x)\n", TOPK),
    "aliased from-import": ("from spectramr_io.selection import topk as tk\ntk(x)\n", TOPK),
    "aliased submodule import": (
        "from spectramr_io import coil_ops as co\nco.coil_mix(x)\n",
        ["coil_mix_into", "op:coils:mix", "percentile_numpy"],
    ),
    "user accessor taking the submodule name (degrade_seam shape)": (
        EXT + "def _sub(name, sym):\n    return extension_submodule('u', name, (sym,))\n"
        "_sub('hermitian', 'eigh').eigh(x)\n",
        EIGH,
    ),
    "inside a comprehension": (H + "ys = [_h.eigh(x) for x in xs]\n", EIGH),
    "inside a lambda": (H + "f = lambda x: _h.eigh(x)\n", EIGH),
    "string-built getattr in src": (H + "getattr(_h, 'eigh')(x)\n", EIGH),
    "function-local import": (
        "def f(x):\n    import spectramr_io\n    return spectramr_io.eigh(x)\n",
        EIGH,
    ),
    "attribute slot": (
        EXT
        + "class R:\n    def __init__(self):\n        self._h = extension_submodule('u', 'hermitian')\n"
        "    def r(self, x):\n        return self._h.eigh(x)\n",
        EIGH,
    ),
    "class method in the wheel": (
        "from spectramr_io import coil_ops\ncoil_ops.Mixer().run(x)\n",
        ["gpu_coil_mix"],
    ),
    "row constant imported from another wheel module": (
        "from spectramr_io import coil_ops\ncoil_ops.via_constant(x)\n",
        EIGH,
    ),
    "op row dispatched by src follows its entries": (
        "from spectramr_io.dispatch import op\nop('linalg:eigh', x)\n",
        ["eigh_into", "gpu_eigh"],
    ),
    "a table called through a subscript": (
        "from spectramr_io import dispatch\ndispatch.apply('cuda')\n",
        ["gpu_stage_run"],
    ),
    "a cycle terminates": ("from spectramr_io import cyc\ncyc.a()\n", ["cycle_into"]),
}


@pytest.mark.parametrize("case", sorted(REACHED))
def test_wrapper_reach_counts(case: str) -> None:
    source, wanted = REACHED[case]
    assert _missing(source, wanted) == set(), case


@pytest.mark.parametrize("case", sorted(REACHED))
def test_without_following_wrappers_each_reach_case_is_red(case: str) -> None:
    source, wanted = REACHED[case]
    assert _missing(source, wanted, graph=None), case  # the shape the old gate missed


STAYS_UNREACHED = {
    "an export only an uncalled wrapper calls": (
        "from spectramr_io import selection\nselection.topk(x)\n",
        ["argsort_into"],
    ),
    "a wrapper nobody calls (module imported, never read)": (
        "import spectramr_io.selection\n",
        ["topk_into", "argsort_into"],
    ),
    "an op row nobody dispatches": (
        "from spectramr_io import selection\nselection.topk(x)\n",
        ["op:norm:percentile", "op:linalg:eigh"],
    ),
    "reading the op table reaches no row": (
        "from spectramr_io import coverage\ncoverage.violations()\n",
        ["topk_into", "op:select:topk"],
    ),
    "a membership test on a table calls nothing": (
        "from spectramr_io import dispatch\ndispatch.device_of('cuda')\ndispatch.op\n",
        ["gpu_stage_run"],
    ),
    "a hasattr probe in the wheel": (
        "from spectramr_io import selection\nselection.probe()\n",
        ["kth_value_into"],
    ),
    "a docstring or comment in the wheel": (
        "from spectramr_io import selection\nselection.doc(x)\n",
        ["minmax_into", "zscore_into"],
    ),
    "a call inside a src string or comment": (
        "'spectramr_io.eigh(x)'\n# import spectramr_io; spectramr_io.eigh(x)\nx = 1\n",
        EIGH,
    ),
    "a non-literal submodule name": (
        EXT + "_h = extension_submodule('u', which)\n_h.eigh(x)\n",
        EIGH,
    ),
    "a same-named src function": ("def eigh(x):\n    return x\neigh(y)\n", EIGH),
    "another package's wrapper": ("from mylib.selection import topk\ntopk(x)\n", TOPK),
}


@pytest.mark.parametrize("case", sorted(STAYS_UNREACHED))
def test_violation_stays_unreached(case: str) -> None:
    source, wanted = STAYS_UNREACHED[case]
    assert _missing(source, wanted) == set(wanted), case


def test_a_call_only_in_a_test_file_is_not_read(tmp_path: Path) -> None:
    (tmp_path / "src" / "spectramr").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "spectramr" / "a.py").write_text("import spectramr_io\n")
    (tmp_path / "tests" / "test_a.py").write_text("import spectramr_io\nspectramr_io.eigh(x)\n")
    reach, _ = lib.scan(gate.read_src(tmp_path / "src" / "spectramr"), SUBS)
    assert set(gate.unreached(EIGH[:2], ["linalg:eigh"], reach, GRAPH)) == set(EIGH)


def test_findings_report_only_what_wrappers_do_not_reach() -> None:
    reach = lib.Reach([ast.parse("import spectramr_io\nspectramr_io.eigh(x)\n")], SUBS)
    lines = gate.findings(
        ["eigh_into", "gpu_eigh", "argsort_into"],
        ["linalg:eigh"],
        set(),
        reach,
        ["eigh_into"],
        GRAPH,
    )
    assert lines == [
        "UNREACHED export not in baseline: argsort_into",
        "STALE baseline row (reached or no longer exported; delete it): eigh_into",
    ]


def test_a_graph_deeper_than_the_limit_raises() -> None:
    n = wg.MAX_DEPTH + 2
    chain = (
        "".join(f"def f{i}():\n    return f{i + 1}()\n" for i in range(n))
        + f"def f{n}():\n    return 0\n"
    )
    graph = wg.WheelGraph({"spectramr_io.deep": chain}, [], {}, {})
    with pytest.raises(RuntimeError, match="deeper than"):
        graph.reach([("spectramr_io.deep", "f0")])


def test_write_baseline_only_shrinks(tmp_path: Path) -> None:
    f = tmp_path / "b.txt"
    f.write_text("# header\nkept  # reason\ngone\n")
    assert gate.write_baseline(["kept", "fresh"], f) == 1  # ``fresh`` is a finding, never a row
    assert f.read_text() == "# header\nkept  # reason\n"
    assert gate.write_baseline(["kept"], f) == 0


def test_the_installed_wheel_reaches_its_native_kernels_through_selection() -> None:
    pytest.importorskip("spectramr_io")
    _, _, _, graph = gate._load_exports()
    names, ops = graph.follow({("spectramr_io.selection", "topk")}, [])
    assert "topk_into" in names and "select:topk" in ops
    assert not graph.follow({("spectramr_io.coverage", "violations")}, [])[1]
