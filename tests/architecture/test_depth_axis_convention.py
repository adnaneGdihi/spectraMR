"""Fitness function: a 5-D volume is ``[B, C, H, W, D]``, depth last, as collation delivers it.

``spectramr.core.volume_layout.fold_depth_into_batch`` is the one owner that reads it that way.
A fold written as ``x.permute(0, 2, 1, 3, 4)`` assumes the other layout, ``[B, C, D, H, W]``; on a
depth-last batch it silently scores ``(W, D)`` planes instead of the acquired slices, and only a
volumetric batch (depth above 1) reaches it, since a depth-1 batch is squeezed to 4-D first. The
sites that predate the gate are baselined per file with a count that may only fall.
"""

from __future__ import annotations

import ast

import pytest

from ._fitness_lib import _parse, grown_measurements, iter_src_files, load_baseline, ratchet, rel

pytestmark = pytest.mark.architecture

BASELINE = "depth_second_folds.txt"
HEADER = "permute(0, 2, 1, 3, 4) sites that assume [B, C, D, H, W]; counts may only fall"
_DEPTH_SECOND = (0, 2, 1, 3, 4)


def _ints(args: list[ast.expr]) -> tuple[int, ...] | None:
    values = []
    for a in args:
        if not (isinstance(a, ast.Constant) and isinstance(a.value, int)):
            return None
        values.append(a.value)
    return tuple(values)


def _permute_dims(node: ast.Call) -> list[ast.expr] | None:
    """The dims of a ``permute`` call: method, ``torch.permute`` or ``dims=`` spelling."""
    args = list(node.args)
    if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch" and args:
        args = args[1:]  # torch.permute(input, dims)
    if not args:
        args = [kw.value for kw in node.keywords if kw.arg == "dims"]
    if len(args) == 1 and isinstance(args[0], ast.Starred):
        args = [args[0].value]
    if len(args) == 1 and isinstance(args[0], ast.Tuple):
        args = list(args[0].elts)
    return args


def depth_second_folds(tree: ast.Module) -> int:
    """Calls of ``.permute(0, 2, 1, 3, 4)`` in ``tree``, in any of its spellings."""
    n = 0
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "permute"
        ):
            continue
        if _ints(_permute_dims(node) or []) == _DEPTH_SECOND:
            n += 1
    return n


def scan_depth_second_folds() -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files():
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{rel(path)} does not parse; the depth gate cannot read it")
        if n := depth_second_folds(tree):
            offenders.add(f"{rel(path)} ({n} sites)")
    return offenders


def test_no_new_depth_second_fold() -> None:
    current = scan_depth_second_folds()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Fold depth through spectramr.core.volume_layout.fold_depth_into_batch: a 5-D batch is "
        "[B, C, H, W, D], depth last.\n"
        f"new: {sorted(new)}\ngrown: {grown}"
    )


_RED = {
    "positional": "y = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)",
    "single_tuple": "y = x.permute((0, 2, 1, 3, 4))",
    "chained_after_view": "y = z.view(B, D, C, H, W).permute(0, 2, 1, 3, 4)",
    "torch_function_tuple": "y = torch.permute(x, (0, 2, 1, 3, 4))",
    "torch_function_varargs": "y = torch.permute(x, 0, 2, 1, 3, 4)",
    "dims_keyword": "y = x.permute(dims=(0, 2, 1, 3, 4))",
    "starred_constant": "y = x.permute(*(0, 2, 1, 3, 4))",
}
_GREEN = {
    "torch_function_depth_last": "y = torch.permute(x, (0, 4, 1, 2, 3))",
    "depth_last_fold": "y = x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)",
    "other_five_axis_order": "y = x.permute(0, 1, 4, 2, 3)",
    "four_axis_permute": "y = x.permute(0, 2, 1, 3)",
    "non_constant_order": "y = x.permute(*order)",
    "not_a_permute_call": "y = torch.einsum('bcdhw->bdchw', x)",
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_violation_is_counted(shape: str) -> None:
    assert depth_second_folds(ast.parse(_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_compliant_code_is_not_counted(shape: str) -> None:
    assert depth_second_folds(ast.parse(_GREEN[shape])) == 0


# Depth-second reads: the depth extent taken from axis 2 of a tensor named as a 5-D batch.
# Names are the volume batches the strategies and losses declare; a read on any other name
# is not claimed by this gate. shape[-3] is deliberately not counted: it is the depth of a
# depth-second batch but H of a depth-last one, so the read alone cannot tell which it is.
VOLUME_NAMES = frozenset(
    {
        "volume",
        "input_batch",
        "target_batch",
        "x_hi",
        "x_lo",
        "hf_volume",
        "ulf_volume",
        "hf_target",
    }
)
DEPTH_TARGETS = frozenset({"D", "D_hi", "D_lo", "depth"})
READS_BASELINE = "depth_second_reads.txt"
READS_HEADER = (
    "depth-second reads of a 5-D batch (shape[2], size(2), dim=2, or D from a 5-tuple shape); "
    "counts may only fall"
)


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _scope_nodes(scope: ast.AST):
    """The nodes of ``scope``, not descending into the functions nested in it."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _is_to_depth_second(value: ast.expr | None) -> bool:
    func = value.func if isinstance(value, ast.Call) else None
    return (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) == "to_depth_second"


def _only_to_depth_second(nodes: list[ast.AST]) -> set[str]:
    """Names whose every binding in the scope is ``name = to_depth_second(...)``."""
    exempt: set[int] = set()
    bound: dict[str, bool] = {}

    def _bind(name: str, ok: bool) -> None:
        bound[name] = bound.get(name, True) and ok

    for node in nodes:
        if isinstance(node, ast.Assign | ast.AnnAssign) and _is_to_depth_second(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            exempt.update(id(t) for t in targets if isinstance(t, ast.Name))
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            _bind(node.id, id(node) in exempt)
        elif isinstance(node, ast.arg):
            _bind(node.arg, False)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            _bind(node.name, False)
        elif isinstance(node, ast.alias):
            _bind((node.asname or node.name).split(".")[0], False)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _bind(node.name, False)
        elif isinstance(node, ast.Global | ast.Nonlocal):
            for name in node.names:
                _bind(name, False)
        elif isinstance(node, ast.MatchAs | ast.MatchStar) and node.name:
            _bind(node.name, False)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _bind(node.rest, False)
    return {name for name, ok in bound.items() if ok}


def _is_const(node: ast.expr, value: int) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def depth_second_reads(tree: ast.Module) -> int:
    """Reads that take the depth extent from axis 2 of a volume-named tensor in ``tree``.

    A read is not counted when every binding of its name in the same scope is
    ``name = to_depth_second(...)``: that tensor is depth-second by design. Any other binding
    (parameter, loop, with, walrus, unpack, except, import, global, augmented) keeps it counted.
    """
    scopes = [tree, *(node for node in ast.walk(tree) if isinstance(node, _SCOPES))]
    return sum(_scope_reads(list(_scope_nodes(scope))) for scope in scopes)


def _scope_reads(nodes: list[ast.AST]) -> int:
    exempt_names = _only_to_depth_second(nodes)

    def _volume_name(node: ast.expr | None) -> str | None:
        if not (isinstance(node, ast.Name) and node.id in VOLUME_NAMES):
            return None
        return None if node.id in exempt_names else node.id

    n = 0
    for node in nodes:
        if isinstance(node, ast.Subscript):
            value = node.value
            if (
                isinstance(value, ast.Attribute)
                and value.attr == "shape"
                and _volume_name(value.value)
                and _is_const(node.slice, 2)
            ):
                n += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = _volume_name(node.func.value) or (
                _volume_name(node.args[0]) if node.args else None
            )
            if receiver is None:
                continue
            size_read = (
                node.func.attr == "size" and len(node.args) == 1 and _is_const(node.args[0], 2)
            )
            dim_read = any(kw.arg == "dim" and _is_const(kw.value, 2) for kw in node.keywords)
            n += int(size_read or dim_read)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            elts = node.targets[0].elts
            value = node.value
            if (
                len(elts) == 5
                and isinstance(value, ast.Attribute)
                and value.attr == "shape"
                and _volume_name(value.value)
                and isinstance(elts[2], ast.Name)
                and elts[2].id in DEPTH_TARGETS
            ):
                n += 1
    return n


def scan_depth_second_reads() -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files():
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{rel(path)} does not parse; the depth gate cannot read it")
        if n := depth_second_reads(tree):
            offenders.add(f"{rel(path)} ({n} sites)")
    return offenders


def test_no_new_depth_second_read() -> None:
    current = scan_depth_second_reads()
    new = ratchet(READS_BASELINE, current, header=READS_HEADER)
    grown = grown_measurements(load_baseline(READS_BASELINE), current)
    assert not new and not grown, (
        "A 5-D batch is [B, C, H, W, D], depth last: take the depth extent from shape[-1] "
        "(or size(-1)/dim=-1), or convert at the boundary with spectramr.core.volume_layout.\n"
        f"new: {sorted(new)}\ngrown: {grown}"
    )


_READ_RED = {
    "shape_index": "D = volume.shape[2]",
    "size_call": "D = x_hi.size(2)",
    "dim_keyword": "y = volume.mean(dim=2)",
    "dim_keyword_on_function": "y = torch.diff(volume, dim=2)",
    "five_tuple_depth_second": "B, C, D, H, W = input_batch.shape",
}
_READ_GREEN = {
    "shape_last_axis": "D = volume.shape[-1]",
    "five_tuple_depth_last": "B, C, H, W, D = volume.shape",
    "other_receiver": "n = mask.shape[2]",
    "dim_zero": "y = volume.mean(dim=0)",
    "channel_axis": "C = volume.shape[1]",
    "size_last": "D = x_hi.size(-1)",
    "rebound_to_depth_second": "def f(x):\n    volume = to_depth_second(x)\n    return volume.shape[2]",
    "rebound_through_module": "volume = vl.to_depth_second(x)\nD = volume.size(2)",
}
_READ_RED_SCOPED = {
    "read_before_the_rebind": (
        "def f(volume):\n    D = volume.shape[2]\n    volume = to_depth_second(volume)\n    return D"
    ),
    "rebound_back_to_depth_last": (
        "def f(x):\n    volume = to_depth_second(x)\n    volume = from_depth_second(volume)\n"
        "    return volume.shape[2]"
    ),
    "rebound_in_another_function": (
        "def f(x):\n    volume = to_depth_second(x)\n    return volume\n"
        "def g(volume):\n    return volume.shape[2]"
    ),
    "nested_function_does_not_inherit": (
        "def f(x):\n    volume = to_depth_second(x)\n"
        "    def g(volume):\n        return volume.shape[2]\n    return g"
    ),
    "comprehension_target": (
        "volume = to_depth_second(x)\nn = [volume.shape[2] for volume in vols]"
    ),
    "for_target": "volume = to_depth_second(x)\nfor volume in vols:\n    n = volume.shape[2]",
    "with_target": (
        "volume = to_depth_second(x)\nwith load() as volume:\n    n = volume.shape[2]"
    ),
    "walrus_target": "volume = to_depth_second(x)\n(volume := load())\nn = volume.shape[2]",
    "tuple_unpack": "volume = to_depth_second(x)\nvolume, aff = load(p)\nn = volume.shape[2]",
    "starred_unpack": "volume = to_depth_second(x)\n*volume, aff = load(p)\nn = volume.shape[2]",
    "branch_other_binding": (
        "if c:\n    volume = x\nelse:\n    volume = to_depth_second(x)\nn = volume.shape[2]"
    ),
    "loop_back_edge": (
        "volume = to_depth_second(x)\nwhile c:\n    D = volume.shape[2]\n"
        "    volume = from_depth_second(volume)"
    ),
    "augmented_assignment": "volume = to_depth_second(x)\nvolume += 1\nn = volume.shape[2]",
    "except_target": (
        "volume = to_depth_second(x)\ntry:\n    pass\nexcept E as volume:\n    n = volume.shape[2]"
    ),
    "import_binding": "volume = to_depth_second(x)\nimport volume\nn = volume.shape[2]",
    "global_declared": (
        "def f(x):\n    global volume\n    volume = to_depth_second(x)\n    return volume.shape[2]"
    ),
}


@pytest.mark.parametrize("shape", sorted(_READ_RED))
def test_planted_depth_second_read_is_counted(shape: str) -> None:
    assert depth_second_reads(ast.parse(_READ_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_READ_GREEN))
def test_depth_last_read_is_not_counted(shape: str) -> None:
    assert depth_second_reads(ast.parse(_READ_GREEN[shape])) == 0


@pytest.mark.parametrize("shape", sorted(_READ_RED_SCOPED))
def test_the_to_depth_second_exemption_stays_in_its_scope(shape: str) -> None:
    assert depth_second_reads(ast.parse(_READ_RED_SCOPED[shape])) == 1
