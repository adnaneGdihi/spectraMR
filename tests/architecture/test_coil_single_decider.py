"""Fitness function: coil handling is decided in two modules and read from them (rule 17).

``physics.coil_processing`` is the single source of coil handling; the sync bridge in
``config/schemas/loader.py`` derives ``data.coils.processing_mode`` from it. Two modules read
the knob and the block:

* ``config/schemas/loader.py`` -- the bridges, the axes-to-mode lookup, and ``served_coil_mode``,
  the accessor config-time validators use (they run while settings load, before a plan can
  exist, and ``config/`` cannot import ``data/``);
* ``data/plane_spec/coil_plan.py`` -- ``CoilPlan``, which everything in ``data/`` and
  ``infrastructure/`` asks.

Counted anywhere else, with no baseline:

* the mode: ``.processing_mode`` on a ``coils`` receiver; a string-keyed read of
  ``processing_mode`` beside ``coils``, of ``coils.processing_mode`` or of the flat
  ``coil_processing_mode``; outside ``config/``, ``.coil_processing_mode`` not on ``self`` (the
  chain config's plan input). Inside ``config/`` that attribute is a field of a pure decision's
  facts, filled from ``served_coil_mode``;
* the block: ``.coil_processing`` not on ``self`` or the string key ``coil_processing``, unless
  the read only reaches ``estimation`` (sensitivity estimation is not coil handling);
* its axes: ``compression.method``, ``combine.method``, ``output.domain``, ``output.channels``;
* the lookups: ``_MODE_TO_AXES``, ``legacy_mode_of_axes``, ``block_axes``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from ._fitness_lib import _parse, iter_src_files, rel

pytestmark = pytest.mark.architecture

OWNERS = frozenset(
    {
        "src/spectramr/config/schemas/loader.py",
        "src/spectramr/data/plane_spec/coil_plan.py",
    }
)
CONFIG_PREFIX = "src/spectramr/config/"
#: ``<sub-block>.<axis>`` reads of the block.
AXES = {"compression": {"method"}, "combine": {"method"}, "output": {"domain", "channels"}}
LOOKUPS = frozenset({"legacy_mode_of_axes", "block_axes"})


def _ends_in_coils(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "coils"
    if isinstance(node, ast.Attribute):
        return node.attr == "coils"
    if isinstance(node, ast.Call):
        return "coils" in _strings(node)
    return isinstance(node, ast.Constant) and node.value == "coils"


def _is_self(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _strings(node: ast.Call) -> list[str]:
    return [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]


def _call_reads_mode(node: ast.Call) -> bool:
    strings = _strings(node)
    if "coil_processing_mode" in strings or "coils.processing_mode" in strings:
        return True
    if "processing_mode" not in strings:
        return False
    receivers = [*node.args]
    if isinstance(node.func, ast.Attribute):
        receivers.append(node.func.value)
    return any(_ends_in_coils(r) for r in receivers)


def _is_block_read(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        return node.attr == "coil_processing" and not _is_self(node.value)
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "coil_processing"
    if isinstance(node, ast.Call):
        strings = _strings(node)
        return "coil_processing" in strings and "estimation" not in strings
    return False


def _is_mode_read(node: ast.AST, in_config: bool) -> bool:
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        if node.attr == "processing_mode":
            return _ends_in_coils(node.value)
        return node.attr == "coil_processing_mode" and not in_config and not _is_self(node.value)
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        return key == "coil_processing_mode" or (
            key == "processing_mode" and _ends_in_coils(node.value)
        )
    return isinstance(node, ast.Call) and _call_reads_mode(node)


def _is_axis_read(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)):
        return False
    return node.attr in AXES.get(node.value.attr, ())


def _is_lookup(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "_MODE_TO_AXES"
    if isinstance(node, ast.Call):
        func = node.func
        return (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) in LOOKUPS
    return False


def _reaches_estimation_only(name: str, scope: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Every load of ``name`` in ``scope`` reads ``.estimation``, hands it to an
    ``"estimation"`` accessor, or tests it; at least one load reaches ``estimation``."""
    reached = False
    for use in ast.walk(scope):
        if not (isinstance(use, ast.Name) and use.id == name and isinstance(use.ctx, ast.Load)):
            continue
        parent = parents.get(id(use))
        if (isinstance(parent, ast.Attribute) and parent.attr == "estimation") or (
            isinstance(parent, ast.Call) and "estimation" in _strings(parent)
        ):
            reached = True
            continue
        if isinstance(parent, ast.Compare | ast.If | ast.BoolOp | ast.UnaryOp):
            continue
        if isinstance(parent, ast.IfExp) and parent.test is use:
            continue
        return False
    return reached


def _estimation_exempt(tree: ast.Module, parents: dict[int, ast.AST]) -> set[int]:
    exempt: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "estimation":
            exempt.add(id(node.value))
        if isinstance(node, ast.Call) and "estimation" in _strings(node):
            exempt.update(id(a) for a in node.args if _is_block_read(a))
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        value = node.value.body if isinstance(node.value, ast.IfExp) else node.value
        if not (isinstance(target, ast.Name) and _is_block_read(value)):
            continue
        scope: ast.AST = node
        while scope is not tree and not isinstance(scope, ast.FunctionDef):
            scope = parents.get(id(scope), tree)
        if _reaches_estimation_only(target.id, scope, parents):
            exempt.add(id(value))
    return exempt


def count_deciding_sites(tree: ast.Module, in_config: bool = False) -> int:
    """Mode, block and axis reads plus lookup uses in ``tree``."""
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    exempt = _estimation_exempt(tree, parents)
    return sum(
        1
        for node in ast.walk(tree)
        if id(node) not in exempt
        and (
            _is_mode_read(node, in_config)
            or _is_block_read(node)
            or _is_axis_read(node)
            or _is_lookup(node)
        )
    )


def scan_deciders(
    paths: Iterable[Path] | None = None, name_of: Callable[[Path], str] = rel
) -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files() if paths is None else paths:
        name = name_of(path)
        if name in OWNERS:
            continue
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{name} does not parse; the coil gate cannot read it")
        n = count_deciding_sites(tree, in_config=name.startswith(CONFIG_PREFIX))
        if n:
            offenders.add(f"{name} ({n} sites)")
    return offenders


def test_no_coil_decider_outside_the_owners() -> None:
    offenders = scan_deciders()
    assert not offenders, (
        "Ask the arm's CoilPlan (coil_plan_of, TransformChainConfig.coil_plan) or, in a "
        "config-time validator, served_coil_mode, instead of reading the coil knob or block "
        f"(rule 17): {sorted(offenders)}"
    )


def test_the_owners_exist_and_would_otherwise_offend() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in OWNERS:
        tree = _parse(root / name)
        assert tree is not None and count_deciding_sites(tree) > 0, f"{name} needs no exemption"


# One plant per shape the gate claims; each must count exactly once. The green ones must not.
_RED = {
    "mode_attribute": "mode = config.data.coils.processing_mode",
    "mode_on_a_coils_name": "mode = coils.processing_mode",
    "legacy_flat_getter": 'mode = _get_config_value(data, "coil_processing_mode", "")',
    "getattr_string": 'mode = getattr(coils, "processing_mode", "none")',
    "getattr_on_data_coils": 'mode = getattr(data.coils, "processing_mode", None)',
    "dict_get": 'mode = coils.get("processing_mode")',
    "getattr_of_getattr_coils": 'm = getattr(getattr(data, "coils", None), "processing_mode")',
    "dotted_path": 'mode = _safe_get(data, "coils.processing_mode")',
    "accessor_helper": 'm = _data_leaf(d, "coils", "processing_mode", "")',
    "flat_subscript": 'm = data["coil_processing_mode"]',
    "chain_config_input": "if cfg.coil_processing_mode == 'rss_image':\n    pass",
    "block_attribute": "cp = config.physics.coil_processing",
    "block_subscript": 'block = physics["coil_processing"]',
    "block_getattr": 'cp = getattr(physics, "coil_processing", None)',
    "combine_axis": "kind = block.combine.method",
    "output_axis": "layout = cp.output.channels",
    "block_to_mode_lookup": "mode = legacy_mode_of_axes(*axes)",
    "mode_table": "axes = _MODE_TO_AXES",
    "block_variable_read_for_its_axes": (
        "def f(p):\n"
        '    cp = getattr(p, "coil_processing", None)\n'
        '    return getattr(cp, "estimation", None), getattr(cp, "combine", None)'
    ),
}
_GREEN = {
    "own_mode_executed": "if self.coil_processing_mode == 'flatten':\n    pass",
    "plan_read": "mode = config.coil_plan.loader_mode('kspace')",
    "knob_assigned": "coils.processing_mode = 'none'",
    "other_method": "m = estimation.method",
    "unrelated_processing_mode": 'proc = self.config.get("processing_mode", "slice_aware")',
    "facts_field_named_processing_mode": "mode = block.processing_mode",
    "estimation_attribute": "e = cfg.physics.coil_processing.estimation",
    "estimation_path": '_get(config, "physics", "coil_processing", "estimation", "method")',
    "estimation_through_a_variable": (
        "def f(physics):\n"
        '    cp = _read(physics, "coil_processing") if physics is not None else None\n'
        '    return _read(cp, "estimation") if cp is not None else None'
    ),
    "message_mentioning_the_knob": 'log("set data.coils.processing_mode")',
    "estimation_accessor_on_the_block": (
        'e = getattr(getattr(physics, "coil_processing", None), "estimation", None)'
    ),
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_each_planted_shape_is_counted_once(shape) -> None:
    assert count_deciding_sites(ast.parse(_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_what_is_not_a_decision_is_not_counted(shape) -> None:
    assert count_deciding_sites(ast.parse(_GREEN[shape])) == 0


def test_a_facts_field_counts_only_outside_config() -> None:
    tree = ast.parse("if f.coil_processing_mode not in ('none', 'flatten'):\n    pass")
    assert count_deciding_sites(tree, in_config=True) == 0
    assert count_deciding_sites(tree, in_config=False) == 1


@pytest.mark.parametrize(
    ("where", "source"),
    [
        ("data/datasets", "def serve(x, cfg):\n    return cfg.coils.processing_mode\n"),
        ("config/schemas", "def check(data):\n    return data.coils.processing_mode == 'svd'\n"),
    ],
)
def test_a_planted_decider_turns_the_scan_red(tmp_path, where, source) -> None:
    planted = tmp_path / "src" / "spectramr" / where / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(source)
    found = scan_deciders([planted], name_of=lambda p: str(p.relative_to(tmp_path)))
    assert found == {f"src/spectramr/{where}/planted.py (1 sites)"}
