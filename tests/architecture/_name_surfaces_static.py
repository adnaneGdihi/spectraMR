"""Source-text half of the one-name-per-class gate: alias tables and name-folding resolvers.

Two scans, one pass over the files each needs, no import of ``spectramr``:

* :func:`scan_alias_tables` -- every dict bound to a name containing ``alias`` (module,
  class or function scope) is an alias *surface*; each literal key whose value is not
  itself is an alias *spelling*. Blind to a table whose name does not say ``alias``
  (``flag_map``-style names) and to tables filled at runtime -- the live half of the
  gate (``_name_surfaces_live``) owns the decorator-populated registries.
* :func:`scan_name_folds` -- inside each resolver in :data:`RESOLVERS`, every call that
  case-folds or rewrites a string (``x.lower()``, ``str(x).strip().lower()``,
  ``str.lower(x)``, ``f = str.lower; f(x)``). A resolver that folds makes ``Foo``,
  ``foo`` and ``FOO`` three names for one class. The list is explicit: a resolver
  outside it is invisible, and a listed one that cannot be found fails the gate.

Not a test module (underscore-prefixed).
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from pathlib import Path

from tests.architecture._fitness_lib import parse_file, read_source, src_files

FOLD_METHODS = frozenset(
    {"lower", "upper", "casefold", "title", "strip", "lstrip", "rstrip", "replace", "translate"}
)

# (path under src/spectramr, function qualname): every function that turns a declared
# component name into a registry entry. Listed whether or not it folds today, so a fold
# added to a currently-clean resolver is caught too.
RESOLVERS: tuple[tuple[str, str], ...] = (
    ("models/losses/registry.py", "LossRegistry.create"),
    ("models/losses/registry.py", "LossRegistry.canonical_name"),
    ("models/losses/registry.py", "LossRegistry.get_loss_capabilities"),
    ("models/losses/registry.py", "compatible_domains"),
    ("core/metrics/registry.py", "MetricsRegistry.get"),
    ("core/metrics/registry.py", "MetricsRegistry.is_registered"),
    ("core/metrics/registry.py", "MetricsRegistry._canonical"),
    ("core/metrics/flag_map.py", "metric_for_flag"),
    ("models/diffusion/samplers/registry.py", "SamplerRegistry.get"),
    ("models/diffusion/samplers/registry.py", "SamplerRegistry.get_class"),
    ("models/diffusion/samplers/registry.py", "SamplerRegistry.is_registered"),
    ("infrastructure/training/optimizer_registry.py", "OptimizerRegistry.accepted_kwargs"),
    ("infrastructure/training/optimizer_registry.py", "OptimizerRegistry.create"),
    ("infrastructure/training/optimizer_registry.py", "OptimizerRegistry.get"),
    ("infrastructure/training/scheduler_resolution.py", "_canonical_name"),
    ("infrastructure/training/scheduler_resolution.py", "resolve_scheduler_spec"),
    ("infrastructure/physics/sampling_registry.py", "SamplingPatternRegistry.resolve"),
    ("infrastructure/physics/degradations/registry.py", "apply_degradation"),
    ("infrastructure/training/strategy_factory.py", "TrainingStrategyFactory.get_strategy_class"),
    ("infrastructure/training/strategy_factory.py", "TrainingStrategyFactory._load_strategy_class"),
    ("config/schemas/data/identity_rules.py", "fold_dataset_type"),
    ("data/builders/dataset_routes.py", "get_dataset_creator"),
    ("data/chain/registry.py", "get_transform"),
    ("models/blocks/block_registry.py", "create_block"),
    ("models/registry.py", "get_model_class"),
    ("models/factories/model_factory.py", "ModelRegistry.get_generator_class"),
    ("models/factories/model_factory.py", "ModelRegistry.get_discriminator_class"),
    ("models/factories/model_factory.py", "ModelCreator.create_generator"),
    ("models/factories/model_factory.py", "ModelCreator.create_discriminator"),
    ("models/factories/model_factory.py", "ModelFactory._create_diffusion_model_internal"),
    # Readers of the literal alias tables the alias scan baselines.
    ("config/schemas/optimization.py", "OptimizerConfigSchema._canonical_optimizer_type"),
    ("config/schemas/training/base.py", "TrainingStrategyConfigSchema._tag_diffusion_paradigm"),
    ("config/schemas/data/sources.py", "DatasetSourceSchema.validate_variant"),
    ("infrastructure/domain_validation.py", "_normalize_loss_name"),
    ("models/losses/weights.py", "canonical_loss_name"),
    ("pipelines/fit.py", "_resolve_fit_config"),
    (
        "infrastructure/training/strategies/graph_cold_diffusion_strategy.py",
        "GraphColdDiffusionStrategy._resolve_degradation_pattern",
    ),
    ("models/generators/disentangled_mri.py", "DisentangledMRI.__init__"),
    ("models/losses/computers/unified_vae.py", "UnifiedVAELossComputer._kl_beta"),
    ("models/losses/gan_loss_library.py", "CompositeLoss.compute_generator_loss"),
    ("infrastructure/reporting/cases/loader.py", "_apply_plotter_aliases"),
)

# Receivers inside a listed resolver that are not the declared name. Each is stated, not
# inferred: ``ann_str`` is the text of a constructor parameter's type annotation, which
# ``create_generator`` inspects to coerce kwargs after the class has been resolved.
FOLD_EXEMPT: dict[tuple[str, str], frozenset[str]] = {
    ("models/factories/model_factory.py", "ModelCreator.create_generator"): frozenset({"ann_str"}),
}


def iter_functions(node: ast.AST, prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Every function under ``node`` with its dotted qualname."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield from iter_functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}{child.name}", child
            yield from iter_functions(child, f"{prefix}{child.name}.")


def _scopes(tree: ast.Module) -> Iterator[tuple[str, ast.AST]]:
    """The module, every class and every function, each with the qualname prefix it owns."""
    stack: list[tuple[str, ast.AST]] = [("", tree)]
    while stack:
        prefix, node = stack.pop()
        yield prefix, node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.append((f"{prefix}{child.name}.", child))


def _own_statements(scope: ast.AST) -> Iterator[ast.AST]:
    """Statements of ``scope`` that do not belong to a nested class or function."""
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        yield node
        todo.extend(ast.iter_child_nodes(node))


def _alias_bindings(scope: ast.AST) -> Iterator[tuple[str, ast.expr]]:
    for node in _own_statements(scope):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and "alias" in target.id.lower():
                yield target.id, value


def _is_table(value: ast.expr) -> bool:
    if isinstance(value, (ast.Dict, ast.DictComp)):
        return True
    return isinstance(value, ast.Call) and getattr(
        value.func, "id", getattr(value.func, "attr", "")
    ) in {
        "dict",
        "MappingProxyType",
    }


def alias_table_entries(tree: ast.Module, rel_path: str) -> set[str]:
    """Surface and spelling entries for every alias table in one parsed module."""
    out: set[str] = set()
    for prefix, scope in _scopes(tree):
        for name, value in _alias_bindings(scope):
            if not _is_table(value):
                continue
            table = f"{rel_path}::{prefix}{name}"
            out.add(f"alias_table {table}")
            if not isinstance(value, ast.Dict):
                continue
            for key, val in zip(value.keys, value.values, strict=True):
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                    continue
                if isinstance(val, ast.Constant) and val.value == key.value:
                    continue  # a self-map names one class once
                out.add(f"alias {table}[{key.value}] -> {ast.unparse(val)}")
    return out


def parse_or_raise(path: Path) -> ast.Module:
    """A file the gate cannot parse is reported, never skipped."""
    try:
        return parse_file(path)
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"one-name gate cannot parse {path}: {exc}") from exc


def scan_alias_tables(src_root: Path, repo_root: Path) -> set[str]:
    """Alias entries across ``src_root``; files without the substring ``alias`` are not parsed."""
    out: set[str] = set()
    for path in src_files(src_root):
        text = read_source(path)
        if "alias" not in text.lower():
            continue
        out |= alias_table_entries(parse_or_raise(path), str(path.relative_to(repo_root)))
    return out


def _str_method_aliases(tree: ast.AST) -> set[str]:
    """Names bound to an unbound fold method: ``lower = str.lower``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "str"
            and node.value.attr in FOLD_METHODS
        ):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def fold_calls(
    fn: ast.AST, bound_folds: Iterable[str] = (), exempt: frozenset[str] = frozenset()
) -> set[str]:
    """Unparsed fold calls inside ``fn``.

    A fold on a string literal is not a name fold, nor is one whose receiver reads only
    ``exempt`` variables (see :data:`FOLD_EXEMPT`).
    """
    bound = set(bound_folds) | _str_method_aliases(fn)
    out: set[str] = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in FOLD_METHODS:
            if isinstance(func.value, ast.Constant):
                continue
            read = {n.id for n in ast.walk(func.value) if isinstance(n, ast.Name)} - {"str"}
            if read and read <= exempt:
                continue
            out.add(ast.unparse(node))
        elif isinstance(func, ast.Name) and func.id in bound:
            out.add(ast.unparse(node))
    return out


def scan_name_folds(src_root: Path, resolvers: Iterable[tuple[str, str]] = RESOLVERS) -> set[str]:
    """``fold <path>::<qualname>: <call>`` for every fold inside a listed resolver."""
    by_file: dict[str, set[str]] = {}
    for rel_path, qualname in resolvers:
        by_file.setdefault(rel_path, set()).add(qualname)
    out: set[str] = set()
    for rel_path, wanted in sorted(by_file.items()):
        tree = parse_or_raise(src_root / rel_path)
        module_bound = {
            t.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            for t in node.targets
            if isinstance(t, ast.Name) and t.id in _str_method_aliases(node)
        }
        found = dict(iter_functions(tree))
        missing = sorted(wanted - set(found))
        if missing:
            raise LookupError(
                f"one-name gate: resolver(s) {missing} not found in {rel_path}; a moved "
                "resolver must be re-listed in RESOLVERS, not dropped"
            )
        for qualname in sorted(wanted):
            exempt = FOLD_EXEMPT.get((rel_path, qualname), frozenset())
            for call in fold_calls(found[qualname], module_bound, exempt):
                out.add(f"fold {rel_path}::{qualname}: {call}")
    return out
