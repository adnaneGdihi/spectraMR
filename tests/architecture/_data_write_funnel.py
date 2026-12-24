"""AST scanner for the write funnel (``test_data_write_funnel.py``).

Counts, per file under ``src/spectramr``, the calls that put an array, image or volume on disk
without ``WriterService``; no module is exempt, the service's encoders being native. Calls are attributed through the file's imports (``import_bindings`` of the
read funnel), so aliases, from-imports, dotted chains and function-local imports all count, and
prose does not. PIL writes are a ``.save`` whose receiver is rooted in a ``PIL.Image`` call,
directly (``Image.fromarray(a).save(p)``) or through a name bound from one. ``h5py.File`` counts
only when opened for writing.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from tests.architecture._fitness_lib import dotted_parts, import_bindings

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "spectramr"

#: Resolved callee -> reported name.
DIRECT_WRITES: dict[str, str] = {
    "nibabel.save": "nib.save",
    "nibabel.loadsave.save": "nib.save",
    "SimpleITK.WriteImage": "sitk.WriteImage",
    "torchvision.utils.save_image": "torchvision.save_image",
    "matplotlib.image.imsave": "imsave",
    "matplotlib.pyplot.imsave": "imsave",
    "imageio.imwrite": "imageio.imwrite",
    "imageio.v2.imwrite": "imageio.imwrite",
    "imageio.v3.imwrite": "imageio.imwrite",
    "numpy.save": "np.save",
    "numpy.savez": "np.savez",
    "numpy.savez_compressed": "np.savez_compressed",
}
_H5_READ_MODES = frozenset({"r"})


def _resolve(node: ast.AST, bound: dict[str, str]) -> str | None:
    parts = dotted_parts(node)
    if not parts:
        return None
    head, *rest = parts
    if not rest:
        return bound.get(head)
    return ".".join([bound.get(head, head), *rest])


def _pil_rooted(node: ast.AST, bound: dict[str, str], tracked: set[str]) -> bool:
    """Whether ``node`` is a PIL image: a ``PIL.Image.*`` call, a method chain on one, or a name."""
    while isinstance(node, ast.Call):
        if (_resolve(node.func, bound) or "").startswith("PIL.Image."):
            return True
        if not isinstance(node.func, ast.Attribute):
            return False
        node = node.func.value
    return isinstance(node, ast.Name) and node.id in tracked


def _pil_names(tree: ast.AST, bound: dict[str, str]) -> set[str]:
    """Names bound (anywhere in the module) to a PIL image, to a fixpoint."""
    pairs: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            pairs += [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            pairs.append((node.target.id, node.value))
        elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
            pairs.append((node.optional_vars.id, node.context_expr))
    tracked: set[str] = set()
    grew = True
    while grew:
        new = {name for name, value in pairs if _pil_rooted(value, bound, tracked)}
        grew = not new <= tracked
        tracked |= new
    return tracked


def _h5_writes(call: ast.Call) -> bool:
    mode = call.args[1] if len(call.args) > 1 else None
    for kw in call.keywords:
        if kw.arg == "mode":
            mode = kw.value
    if mode is None:
        return False  # h5py >= 3 opens read-only by default
    return not (isinstance(mode, ast.Constant) and mode.value in _H5_READ_MODES)


def count_direct_writes(source: str) -> Counter[str]:
    """Direct writes in ``source``, by reported name."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return Counter()
    bound = import_bindings(tree)
    pil = _pil_names(tree, bound)
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = _resolve(node.func, bound)
        if callee in DIRECT_WRITES:
            found[DIRECT_WRITES[callee]] += 1
        elif callee == "h5py.File" and _h5_writes(node):
            found["h5py.File(write)"] += 1
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "to_filename":
            found["to_filename"] += 1
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "save"
            and _pil_rooted(node.func.value, bound, pil)
        ):
            found["PIL.Image.save"] += 1
    return found


def scan(root: Path = SRC_ROOT, rel_to: Path = REPO_ROOT / "src") -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(rel_to).as_posix()
        found = count_direct_writes(path.read_text(encoding="utf-8"))
        if found:
            counts[rel] = dict(sorted(found.items()))
    return counts


def diff(actual: dict[str, dict[str, int]], base: dict[str, dict[str, int]]):
    """``(rises, falls)``: each a list of ``file  call: base -> actual`` lines."""
    rises, falls = [], []
    for file in sorted(set(actual) | set(base)):
        for call in sorted(set(actual.get(file, {})) | set(base.get(file, {}))):
            a, b = actual.get(file, {}).get(call, 0), base.get(file, {}).get(call, 0)
            if a != b:
                (rises if a > b else falls).append(f"  {file}  {call}: {b} -> {a}")
    return rises, falls
