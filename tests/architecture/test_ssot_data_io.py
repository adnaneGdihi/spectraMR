"""
TASK III.2 – Data-IO SSOT fitness function.

Also covers the readers that take a path without going through ``torch``/``h5py``/
``nibabel``: ``np.load``, ``pydicom.dcmread`` and ``SimpleITK.ReadImage``.

Enforces CLAUDE.md pitfall #11:

    No ``torch.load``, ``h5py.File``, ``nib.load`` / ``nibabel.load``,
    ``pickle.load`` or safetensors ``load_file`` / ``safe_open`` outside
    ``spectramr/data/`` and the checkpoint codecs
    (``spectramr/infrastructure/checkpointing/codecs/``).

All file-to-tensor loading must go through the DataPipelineDirector and live
under src/spectramr/data/.  Higher layers consume datasets via the director;
they never open files directly.

Gate test (fast, always runs):
    Fail on any violation not in _known_violations.json["data_io"].

Cleanup tracker (slow, opt-in with -m slow):
    Fails until all known violations are fixed.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest

from ._fitness_lib import parse_file, src_files

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent
SRC_ROOT = REPO_ROOT / "src" / "spectramr"
VIOLATIONS_FILE = Path(__file__).parent / "_known_violations.json"

DATA_SSOT_PREFIX = "spectramr/data/"

#: The one sanctioned home of checkpoint IO (gate option (b)): every checkpoint file is
#: read and written by the codecs there, so this prefix is the whole exemption.
CHECKPOINT_IO_PREFIX = "spectramr/infrastructure/checkpointing/codecs/"

#: The one file that unpickles pre-1.0 checkpoints, for the one-shot converter only.
LEGACY_CHECKPOINT_READER = "spectramr/infrastructure/checkpointing/migration/load.py"

#: Inside ``data/`` the reader facade is the one home of file opens.
READERS_PREFIX = "spectramr/data/readers/"

#: ``(module, attribute) -> reported call name``. The key is the name **bound in
#: the scanned module**, so both ``import nibabel`` and ``import nibabel as nib``
#: resolve; the value is the stable string recorded in the baseline.
DOTTED_CALLS: dict[tuple[str, str], str] = {
    ("torch", "load"): "torch.load",
    ("h5py", "File"): "h5py.File",
    ("nib", "load"): "nib.load",
    ("nibabel", "load"): "nib.load",
    ("pickle", "load"): "pickle.load",
    ("safetensors", "safe_open"): "safetensors.safe_open",
    ("safetensors.torch", "load_file"): "safetensors.load_file",
    ("safetensors.numpy", "load_file"): "safetensors.load_file",
    ("numpy", "load"): "np.load",
    ("np", "load"): "np.load",
    ("pydicom", "dcmread"): "pydicom.dcmread",
    ("pydicom.filereader", "dcmread"): "pydicom.dcmread",
    ("SimpleITK", "ReadImage"): "sitk.ReadImage",
    ("sitk", "ReadImage"): "sitk.ReadImage",
}

#: ``from <module> import <name>`` bindings that mean the same call. The regex
#: oracle this replaced could not see these at all.
FROM_IMPORTS: dict[str, dict[str, str]] = {
    "torch": {"load": "torch.load"},
    "h5py": {"File": "h5py.File"},
    "nib": {"load": "nib.load"},
    "nibabel": {"load": "nib.load"},
    "pickle": {"load": "pickle.load"},
    "safetensors.torch": {"load_file": "safetensors.load_file"},
    "safetensors.numpy": {"load_file": "safetensors.load_file"},
    "safetensors": {"safe_open": "safetensors.safe_open"},
    "numpy": {"load": "np.load"},
    "pydicom": {"dcmread": "pydicom.dcmread"},
    "pydicom.filereader": {"dcmread": "pydicom.dcmread"},
    "SimpleITK": {"ReadImage": "sitk.ReadImage"},
}

#: Modules whose ``import <mod> as <alias>`` binding must be followed. Keyed on
#: the *real* module name; ``nib`` is listed because ``DOTTED_CALLS`` also
#: enumerates it as a head, so an ``import nib as x`` would otherwise escape.
ALIASABLE_MODULES = frozenset(
    {
        "torch", "h5py", "nib", "nibabel", "pickle",
        "safetensors", "safetensors.torch", "safetensors.numpy",
        "numpy", "np", "pydicom", "SimpleITK", "sitk",
        "pydicom.filereader",
    }
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _module_bindings(tree: ast.AST) -> dict[str, str]:
    """Every name an ``import`` statement binds -> the module it really names.

    Records *all* imports, not only the guarded ones, because the map has two
    jobs: resolving ``import torch as th`` to ``torch``, and **shadowing** —
    ``import json as torch`` rebinds the head, so ``torch.load(p)`` there is
    ``json.load`` and must not be reported. Recording only guarded modules made
    the shadowed case fall through to the literal head and fire; that was caught
    by the negative plant below, not by review.
    """
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    out[alias.asname] = alias.name
                else:
                    # ``import torch.utils.checkpoint`` binds the TOP package
                    # ``torch``, not the dotted name. Recording the dotted name
                    # made ``torch`` look shadowed by an unguarded module and
                    # silently dropped the real ``torch.load`` at
                    # ``training/builders/model_builder.py:141``. The corpus
                    # scan caught that, not the plants — hence the plant below.
                    top = alias.name.split(".")[0]
                    out[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module:
            # ``from safetensors import torch as st`` binds a guarded submodule.
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                if full in ALIASABLE_MODULES:
                    out[alias.asname or alias.name] = full
    return out


def _dotted_path(node: ast.AST) -> list[str] | None:
    """``torch.load`` -> ``["torch", "load"]``; ``None`` if not a plain dotted name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return list(reversed(parts))


def _aliased_names(tree: ast.AST) -> dict[str, str]:
    """Local names bound by ``from <forbidden> import <name>``."""
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in FROM_IMPORTS:
            table = FROM_IMPORTS[node.module]
            for alias in node.names:
                if alias.name in table:
                    bound[alias.asname or alias.name] = table[alias.name]
    return bound


def find_io_calls(source: str) -> set[str]:
    r"""Every forbidden raw-IO **call** in ``source``, as reported call names.

    AST, not text. The predecessor was ``re.compile(r"\btorch\.load\b")`` over
    the raw file, which cannot tell a call from prose — and it did not, twice:

    * ``pipelines/infer.py:539`` carries a docstring reading *"pipeline layer
      never calls ``h5py.File`` / ``nib.load`` / ``np.load``"*. The oracle read a
      sentence **asserting compliance** and recorded the file as breaking the
      rule, so two of that file's three baseline entries described nothing.
    * ``core/module_utils.py:199`` says *"payload: Whatever ``torch.load``
      returned."* — unbaselined, so it **failed the gate outright**.

    Five of the 44 text matches across ``src/spectramr/`` were of this kind.

    Module aliases are followed too (``import torch as th; th.load(p)``). That
    hole was free to close: the only nonstandard aliases of the four guarded
    modules anywhere in ``src/spectramr/`` are two ``import torch as _torch``
    (``meta_evaluation/figures.py:895``, ``mixins/metrics_mixin.py:101``), and
    neither reaches ``.load`` — so it adds 0 baseline entries today and shuts
    the door before the first one does.

    **Not detected, deliberately:** binding the function object and calling it
    later (``fn = torch.load; fn(p)``). That needs dataflow, and the one
    non-call reference in the tree today is a version probe
    (``getattr(torch.load, "__code__", None)`` in ``shared/utils/safe_io.py``)
    whose file is baselined for the real call beneath it. Flagging a symbol
    reference as file IO would teach the wrong rule; this gap is recorded here
    rather than left to be inferred from a green run.
    """
    return set(count_io_calls(source))


#: ``h5py.File`` modes that create or change a file; the reader facade only reads.
_WRITE_MODES = frozenset({"w", "w-", "x", "a", "r+"})


def _is_write_open(call_name: str, node: ast.Call) -> bool:
    """``h5py.File(p, "w")`` and kin: a write, which no reader can serve."""
    if call_name != "h5py.File":
        return False
    mode = node.args[1] if len(node.args) > 1 else None
    mode = next((k.value for k in node.keywords if k.arg == "mode"), mode)
    return isinstance(mode, ast.Constant) and mode.value in _WRITE_MODES


def count_io_calls(source: str, *, reads_only: bool = False) -> Counter[str]:
    """How many times each forbidden raw-IO call is made in ``source``.

    ``reads_only`` drops write-mode ``h5py.File`` opens: inside ``data/`` the question is
    which reads bypass the reader facade, and the facade does not write.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return Counter()
    return count_io_calls_in_tree(tree, reads_only=reads_only)


def find_io_calls_in_tree(tree: ast.Module) -> set[str]:
    """:func:`find_io_calls` on an already-parsed module."""
    return set(count_io_calls_in_tree(tree))


def count_io_calls_in_tree(tree: ast.Module, *, reads_only: bool = False) -> Counter[str]:
    """:func:`count_io_calls` on an already-parsed module."""
    aliased = _aliased_names(tree)
    bindings = _module_bindings(tree)
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _dotted_path(node.func)
        if dotted is not None and len(dotted) >= 2:
            head, *middle, attr = dotted
            if head in bindings:
                real = bindings[head]
                if real not in ALIASABLE_MODULES:
                    continue  # the head is shadowed by an unguarded module
            else:
                # Never imported in this module (re-export, injected name):
                # fall back to the literal head rather than miss the call.
                real = head
            # ``safetensors.torch.load_file`` names its module in the middle segments.
            module = ".".join([real, *middle])
            if (module, attr) in DOTTED_CALLS:
                name = DOTTED_CALLS[(module, attr)]
                if not (reads_only and _is_write_open(name, node)):
                    found[name] += 1
        elif isinstance(node.func, ast.Name) and node.func.id in aliased:
            name = aliased[node.func.id]
            if not (reads_only and _is_write_open(name, node)):
                found[name] += 1
    return found


def _scan_violations() -> list[dict[str, str]]:
    """Return files outside spectramr/data/ that make raw IO calls."""
    violations: list[dict[str, str]] = []
    for py_file in src_files(SRC_ROOT):
        rel = str(py_file.relative_to(REPO_ROOT / "src"))
        if rel.startswith((DATA_SSOT_PREFIX, CHECKPOINT_IO_PREFIX)) or rel == LEGACY_CHECKPOINT_READER:
            continue  # data/, the checkpoint codecs and the pre-1.0 reader are the IO homes
        try:
            tree = parse_file(py_file)
        except (OSError, SyntaxError):
            continue
        for call_name in sorted(find_io_calls_in_tree(tree)):
            violations.append({"file": rel, "call": call_name})
    return violations


def _load_known() -> list[dict[str, str]]:
    if not VIOLATIONS_FILE.exists():
        return []
    data = json.loads(VIOLATIONS_FILE.read_text())
    return data.get("data_io", [])


def _vkey(v: dict) -> tuple[str, str]:
    return (v["file"], v["call"])


def _new_only(found: list[dict], known: list[dict]) -> list[dict]:
    known_keys = {_vkey(k) for k in known}
    return [v for v in found if _vkey(v) not in known_keys]


def _scan_data_layer() -> Counter[tuple[str, str]]:
    """``(file, call) -> count`` of the reads under ``data/`` that bypass the reader facade."""
    found: Counter[tuple[str, str]] = Counter()
    for py_file in sorted((SRC_ROOT / "data").rglob("*.py")):
        if "__pycache__" in str(py_file):
            continue
        rel = str(py_file.relative_to(REPO_ROOT / "src"))
        if rel.startswith(READERS_PREFIX):
            continue
        try:
            source = py_file.read_text(encoding="utf-8")
        except OSError:
            continue
        for call_name, n in count_io_calls(source, reads_only=True).items():
            found[(rel, call_name)] = n
    return found


def _load_data_layer_known() -> dict[tuple[str, str], int]:
    if not VIOLATIONS_FILE.exists():
        return {}
    rows = json.loads(VIOLATIONS_FILE.read_text()).get("data_layer_io", [])
    return {(r["file"], r["call"]): int(r["count"]) for r in rows}


def _ratchet(found: Counter, known: dict) -> tuple[list[str], list[str]]:
    """``(grown, lowered)``: rows above their baseline count, and rows below it (or gone)."""
    grown = [f"  {f}  {c}  {n} > {known.get((f, c), 0)}" for (f, c), n in sorted(found.items())
             if n > known.get((f, c), 0)]
    lowered = [f"  {f}  {c}  {found.get((f, c), 0)} < {n}" for (f, c), n in sorted(known.items())
               if found.get((f, c), 0) < n]
    return grown, lowered


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_no_new_data_io_outside_data_layer() -> None:
    """Gate: fail if any NEW raw IO call appears outside spectramr/data/.

    Pre-existing violations are tracked in
    ``tests/architecture/_known_violations.json["data_io"]``.  New code
    that needs to open a file must either:
      (a) add a Dataset class under ``spectramr/data/datasets/`` and route
          through DataPipelineDirector, or
      (b) if it is truly infrastructure-level IO (checkpoints, adapters),
          add it to the allowlist with a justification comment.
    """
    found = _scan_violations()
    known = _load_known()
    new = _new_only(found, known)
    if new:
        msg = (
            "NEW raw IO calls outside spectramr/data/ "
            '(not in _known_violations.json["data_io"]):\n'
            + "\n".join(f"  {v['file']}  uses  {v['call']}" for v in new)
            + "\n\nRoute file loading through DataPipelineDirector "
            "(spectramr.infrastructure.builders.directors.data_pipeline_director)."
        )
        pytest.fail(msg)


@pytest.mark.architecture
def test_data_io_allowlist_has_no_stale_entries() -> None:
    """Hard gate: every recorded exemption must still describe a real IO call.

    A stale entry (deleted file, IO routed through the director since) makes the
    allowlist lie about the codebase and silently re-exempts the path if raw IO
    reappears there. Actionable today, so unlike the debt report below this stays
    a hard failure (#629).
    """
    found = {_vkey(v) for v in _scan_violations()}
    stale = [v for v in _load_known() if _vkey(v) not in found]
    assert not stale, (
        f"{len(stale)} stale data_io entries in _known_violations.json "
        "(call no longer present — remove them):\n"
        + "\n".join(f"  {v['file']}  {v['call']}" for v in stale)
    )


@pytest.mark.architecture
@pytest.mark.slow
@pytest.mark.debt_tracker
@pytest.mark.xfail(
    strict=False,
    reason="Debt report: red until every recorded data-IO violation is routed "
    "through DataPipelineDirector. XPASS means the debt is paid — delete this marker.",
)
def test_no_known_data_io_violations_remain() -> None:
    """Debt report: how many recorded raw-IO violations are left.

    Run ``pytest -m debt_tracker -rx`` to read them.
    """
    found = _scan_violations()
    known = _load_known()
    still_present = [v for v in known if any(_vkey(v) == _vkey(f) for f in found)]
    if still_present:
        msg = (
            f"{len(still_present)} known data-IO violations still present "
            "(remove from _known_violations.json once fixed):\n"
            + "\n".join(f"  {v['file']}  {v['call']}" for v in still_present)
        )
        pytest.fail(msg)


@pytest.mark.architecture
def test_data_layer_reads_go_through_the_reader_facade() -> None:
    """Ratchet: inside ``data/`` a direct read is only allowed where it is baselined, by count.

    The reader facade (``data/readers/``) is the one home of file reads. The rows of
    ``_known_violations.json["data_layer_io"]`` are the reads it cannot serve yet; their
    ``note`` names the missing capability. A count may only fall: lower it by hand when a
    site is routed, and never regenerate the list to make this pass.
    """
    grown, lowered = _ratchet(_scan_data_layer(), _load_data_layer_known())
    assert not grown, (
        "direct reads under data/ beyond the baseline; read through spectramr.data.readers.read:\n"
        + "\n".join(grown)
    )
    assert not lowered, (
        "baselined data/ reads that are gone; lower their count by hand:\n" + "\n".join(lowered)
    )


# ---------------------------------------------------------------------------
# Planted violations — the detector is only a gate for shapes it has failed on
# ---------------------------------------------------------------------------


@pytest.mark.architecture
class TestDetectorIsNotVacuous:
    """One plant per shape ``find_io_calls`` claims, per non-negotiable 15.

    The oracle this replaced was a single ``\\b``-anchored regex per call name, so
    it scored green on the two shapes below that matter most: it fired on prose
    (5 of its 44 findings were docstrings) and it could not see a call reached
    through ``from torch import load`` at all. Neither gap was visible from a
    green run — which is the whole reason these plants are committed rather than
    exercised once by hand.
    """

    def test_plant_dotted_call(self) -> None:
        src = "import torch\n\ndef f(p):\n    return torch.load(p)\n"
        assert find_io_calls(src) == {"torch.load"}

    def test_plant_aliased_module_call(self) -> None:
        """``import nibabel as nib`` — the alias is the *reported* name."""
        src = "import nibabel as nib\n\ndef f(p):\n    return nib.load(p)\n"
        assert find_io_calls(src) == {"nib.load"}

    def test_plant_unaliased_module_call(self) -> None:
        """``nibabel.load`` maps to the same reported name as ``nib.load``."""
        src = "import nibabel\n\ndef f(p):\n    return nibabel.load(p)\n"
        assert find_io_calls(src) == {"nib.load"}

    def test_plant_bare_name_call_via_from_import(self) -> None:
        """The shape the regex oracle was structurally blind to."""
        src = "from torch import load\n\ndef f(p):\n    return load(p)\n"
        assert find_io_calls(src) == {"torch.load"}

    def test_plant_renamed_bare_name_call(self) -> None:
        src = "from h5py import File as _F\n\ndef f(p):\n    return _F(p, 'r')\n"
        assert find_io_calls(src) == {"h5py.File"}

    def test_plant_function_local_import(self) -> None:
        """Function-local, the shape ``^``-anchored greps miss (#1183)."""
        src = "def f(p):\n    import pickle\n\n    return pickle.load(p)\n"
        assert find_io_calls(src) == {"pickle.load"}

    def test_plant_every_call_name_fires(self) -> None:
        """No entry of the table is dead."""
        for stmt, expected in [
            ("import torch\ntorch.load(p)\n", "torch.load"),
            ("import h5py\nh5py.File(p)\n", "h5py.File"),
            ("import nibabel as nib\nnib.load(p)\n", "nib.load"),
            ("import pickle\npickle.load(p)\n", "pickle.load"),
        ]:
            assert expected in find_io_calls(stmt), f"{expected} never fires"

    def test_plant_numpy_load(self) -> None:
        src = "import numpy as np\n\ndef f(p):\n    return np.load(p)\n"
        assert find_io_calls(src) == {"np.load"}

    def test_plant_numpy_load_from_import(self) -> None:
        src = "from numpy import load\n\ndef f(p):\n    return load(p)\n"
        assert find_io_calls(src) == {"np.load"}

    def test_plant_pydicom_dcmread(self) -> None:
        src = "import pydicom\n\ndef f(p):\n    return pydicom.dcmread(p)\n"
        assert find_io_calls(src) == {"pydicom.dcmread"}

    def test_plant_pydicom_dcmread_bare_name(self) -> None:
        src = "from pydicom import dcmread\n\ndef f(p):\n    return dcmread(p)\n"
        assert find_io_calls(src) == {"pydicom.dcmread"}

    def test_plant_simpleitk_readimage(self) -> None:
        src = "import SimpleITK as sitk\n\ndef f(p):\n    return sitk.ReadImage(p)\n"
        assert find_io_calls(src) == {"sitk.ReadImage"}

    def test_plant_numpy_savez_and_loadtxt_are_not_loads(self) -> None:
        """Writers and text loaders are not the gated binary reads."""
        src = (
            "import numpy as np\n\ndef f(p, a):\n"
            "    np.savez(p, a=a)\n    return np.loadtxt(p)\n"
        )
        assert find_io_calls(src) == set()

    def test_plant_safetensors_load_file(self) -> None:
        src = "from safetensors.torch import load_file\n\ndef f(p):\n    return load_file(p)\n"
        assert find_io_calls(src) == {"safetensors.load_file"}

    def test_plant_safetensors_safe_open(self) -> None:
        src = "from safetensors import safe_open\n\ndef f(p):\n    return safe_open(p, 'pt')\n"
        assert find_io_calls(src) == {"safetensors.safe_open"}

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("import safetensors\nsafetensors.safe_open(p, 'pt')\n", "safetensors.safe_open"),
            ("import safetensors.torch as st\nst.load_file(p)\n", "safetensors.load_file"),
            ("import safetensors.torch\nsafetensors.torch.load_file(p)\n", "safetensors.load_file"),
            ("from safetensors import torch as st\nst.load_file(p)\n", "safetensors.load_file"),
            ("from safetensors.numpy import load_file\nload_file(p)\n", "safetensors.load_file"),
        ],
        ids=["module-safe_open", "aliased-submodule", "three-part-dotted", "from-submodule", "numpy-flavour"],
    )
    def test_plant_every_safetensors_spelling(self, src: str, expected: str) -> None:
        assert find_io_calls(src) == {expected}

    def test_safetensors_save_file_is_not_a_load(self) -> None:
        src = "from safetensors.torch import save_file\n\ndef f(t, p):\n    save_file(t, p)\n"
        assert find_io_calls(src) == set()

    # -- negative plants: these must NOT turn the gate red -------------------

    def test_prose_mentioning_a_call_does_not_fire(self) -> None:
        """The exact defect: ``pipelines/infer.py`` documenting its compliance.

        Its docstring says the pipeline layer never calls ``h5py.File`` or
        ``nib.load``; the regex recorded both as violations of the rule the
        sentence asserts. Two of that file's three baseline entries described
        nothing at all.
        """
        src = (
            'def f():\n'
            '    """This layer never calls ``h5py.File`` or ``nib.load``.\n\n'
            '    Returns whatever ``torch.load`` returned.\n'
            '    """\n'
            '    return None\n'
        )
        assert find_io_calls(src) == set()

    def test_attribute_reference_without_a_call_does_not_fire(self) -> None:
        """``getattr(torch.load, "__code__")`` is a version probe, not file IO."""
        src = "import torch\n\nHAS = getattr(torch.load, '__code__', None) is not None\n"
        assert find_io_calls(src) == set()

    def test_unrelated_same_named_call_does_not_fire(self) -> None:
        """``self.load`` / ``json.load`` are not the guarded symbols."""
        src = "import json\n\nclass C:\n    def f(self, p):\n        self.load(p)\n        json.load(p)\n"
        assert find_io_calls(src) == set()

    def test_syntax_error_yields_no_findings_not_a_crash(self) -> None:
        assert find_io_calls("def f(:\n") == set()


@pytest.mark.architecture
class TestScanWalksAndExcludesDataLayer:
    """The walk itself: a plant outside ``data/`` is seen, one inside is not."""

    @staticmethod
    def _plant(tmp_path, monkeypatch) -> list[dict[str, str]]:
        src = tmp_path / "src" / "spectramr"
        (src / "pipelines").mkdir(parents=True)
        (src / "data" / "datasets").mkdir(parents=True)
        (src / "pipelines" / "planted.py").write_text("import torch\ntorch.load('x')\n")
        (src / "data" / "datasets" / "planted.py").write_text("import torch\ntorch.load('x')\n")
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.REPO_ROOT", tmp_path)
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.SRC_ROOT", src)
        return _scan_violations()

    def test_plant_outside_data_layer_is_reported(self, tmp_path, monkeypatch) -> None:
        found = self._plant(tmp_path, monkeypatch)
        assert {"file": "spectramr/pipelines/planted.py", "call": "torch.load"} in found

    def test_plant_inside_data_layer_is_exempt(self, tmp_path, monkeypatch) -> None:
        found = self._plant(tmp_path, monkeypatch)
        assert not [v for v in found if v["file"].startswith(DATA_SSOT_PREFIX)]

    def test_plant_inside_codecs_is_exempt_and_beside_it_is_not(self, tmp_path, monkeypatch) -> None:
        src = tmp_path / "src" / "spectramr"
        codecs_dir = src / "infrastructure" / "checkpointing" / "codecs"
        codecs_dir.mkdir(parents=True)
        (codecs_dir / "planted.py").write_text("import torch\ntorch.load('x')\n")
        (codecs_dir.parent / "planted.py").write_text("import torch\ntorch.load('x')\n")
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.REPO_ROOT", tmp_path)
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.SRC_ROOT", src)
        found = {v["file"] for v in _scan_violations()}
        assert "spectramr/infrastructure/checkpointing/planted.py" in found
        assert not [f for f in found if f.startswith(CHECKPOINT_IO_PREFIX)]

    def test_plant_legacy_reader_is_exempt_and_its_siblings_are_not(
        self, tmp_path, monkeypatch
    ) -> None:
        src = tmp_path / "src" / "spectramr"
        migration = src / "infrastructure" / "checkpointing" / "migration"
        migration.mkdir(parents=True)
        for name in ("load.py", "plan.py"):
            (migration / name).write_text("import torch\ntorch.load('x')\n")
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.REPO_ROOT", tmp_path)
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.SRC_ROOT", src)
        found = {v["file"] for v in _scan_violations()}
        assert found == {"spectramr/infrastructure/checkpointing/migration/plan.py"}


@pytest.mark.architecture
class TestModuleAliasResolution:
    """``import <guarded> as <alias>`` — measured free to close (0 findings)."""

    def test_plant_module_alias_call(self) -> None:
        src = "import torch as th\n\ndef f(p):\n    return th.load(p)\n"
        assert find_io_calls(src) == {"torch.load"}

    def test_plant_module_alias_function_local(self) -> None:
        src = "def f(p):\n    import pickle as _pk\n\n    return _pk.load(p)\n"
        assert find_io_calls(src) == {"pickle.load"}

    def test_real_torch_alias_in_tree_is_not_a_load(self) -> None:
        """The two ``import torch as _torch`` sites use it for dtype probes."""
        src = "import torch as _torch\n\ndef f(t):\n    return _torch.is_complex(t)\n"
        assert find_io_calls(src) == set()

    def test_alias_of_an_unguarded_module_is_not_followed(self) -> None:
        """``import json as torch`` must not make ``torch.load`` a finding."""
        src = "import json as torch\n\ndef f(p):\n    return torch.load(p)\n"
        assert find_io_calls(src) == set()

    def test_plant_submodule_import_does_not_shadow_the_package(self) -> None:
        """The real shape at ``training/builders/model_builder.py:9-11,141``."""
        src = (
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.utils.checkpoint\n\n"
            "def f(p):\n"
            "    return torch.load(p)\n"
        )
        assert find_io_calls(src) == {"torch.load"}

    def test_plant_submodule_alias_is_not_the_package(self) -> None:
        """``nn`` is bound to ``torch.nn``; ``nn.load`` is not ``torch.load``."""
        src = "import torch.nn as nn\n\ndef f(p):\n    return nn.load(p)\n"
        assert find_io_calls(src) == set()


@pytest.mark.architecture
class TestNewlyPolicedReads:
    """Plants for the reads the gate polices since 2026-12-03, one per spelling (rule 15)."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("import numpy as np\nnp.load(p)\n", "np.load"),
            ("import numpy\nnumpy.load(p)\n", "np.load"),
            ("from numpy import load\nload(p)\n", "np.load"),
            ("np.load(p)\n", "np.load"),
            ("import pydicom\npydicom.dcmread(p)\n", "pydicom.dcmread"),
            ("import pydicom as dcm\ndcm.dcmread(p)\n", "pydicom.dcmread"),
            ("from pydicom import dcmread\ndcmread(p)\n", "pydicom.dcmread"),
            ("import SimpleITK as sitk\nsitk.ReadImage(p)\n", "sitk.ReadImage"),
            ("import SimpleITK\nSimpleITK.ReadImage(p)\n", "sitk.ReadImage"),
            ("from SimpleITK import ReadImage as RI\nRI(p)\n", "sitk.ReadImage"),
            ("sitk.ReadImage(p)\n", "sitk.ReadImage"),
        ],
    )
    def test_plant_fires(self, src: str, expected: str) -> None:
        assert find_io_calls(src) == {expected}

    @pytest.mark.parametrize(
        "src",
        [
            "import numpy as np\nnp.loadtxt(p)\nnp.save(p, x)\n",
            "import pydicom\npydicom.dcmwrite(p, ds)\n",
            "import SimpleITK as sitk\nsitk.WriteImage(img, p)\n",
            "import json as np\nnp.load(p)\n",
        ],
        ids=["np-loadtxt-save", "dcmwrite", "sitk-write", "shadowed-np"],
    )
    def test_not_a_read_does_not_fire(self, src: str) -> None:
        assert find_io_calls(src) == set()

    def test_each_call_is_counted(self) -> None:
        src = "import numpy as np\nnp.load(a)\nnp.load(b)\nimport h5py\nh5py.File(c, 'r')\n"
        assert count_io_calls(src) == {"np.load": 2, "h5py.File": 1}

    @pytest.mark.parametrize(
        "call, counted",
        [
            ("h5py.File(p)", True),
            ("h5py.File(p, 'r')", True),
            ("h5py.File(p, mode)", True),
            ("h5py.File(p, 'w')", False),
            ("h5py.File(p, mode='a')", False),
            ("h5py.File(p, 'r+')", False),
        ],
    )
    def test_reads_only_drops_write_opens_and_nothing_else(self, call: str, counted: bool) -> None:
        src = f"import h5py\n{call}\n"
        assert bool(count_io_calls(src, reads_only=True)) is counted
        assert count_io_calls(src) == {"h5py.File": 1}


@pytest.mark.architecture
class TestDataLayerScan:
    """Inside ``data/``: a plant is counted, one in the facade is not."""

    @staticmethod
    def _plant(tmp_path, monkeypatch) -> Counter:
        src = tmp_path / "src" / "spectramr"
        for rel in ("data/datasets/planted.py", "data/readers/planted.py"):
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text("import h5py\nh5py.File('x')\nh5py.File('y', 'w')\n")
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.REPO_ROOT", tmp_path)
        monkeypatch.setattr("tests.architecture.test_ssot_data_io.SRC_ROOT", src)
        return _scan_data_layer()

    def test_only_the_read_outside_the_facade_is_counted(self, tmp_path, monkeypatch) -> None:
        found = self._plant(tmp_path, monkeypatch)
        assert found == Counter({("spectramr/data/datasets/planted.py", "h5py.File"): 1})

    def test_ratchet_reports_growth_and_an_unlowered_count(self) -> None:
        row = ("spectramr/data/x.py", "np.load")
        assert _ratchet(Counter({row: 2}), {row: 1})[0] and not _ratchet(Counter({row: 2}), {row: 1})[1]
        assert _ratchet(Counter({row: 1}), {row: 2})[1] and not _ratchet(Counter({row: 1}), {row: 2})[0]
        assert _ratchet(Counter({row: 1}), {})[0]
        assert _ratchet(Counter(), {row: 1})[1]
        assert _ratchet(Counter({row: 1}), {row: 1}) == ([], [])
