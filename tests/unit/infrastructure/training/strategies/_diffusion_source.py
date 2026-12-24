"""Source and patch helpers for tests that read or patch the ``strategies.diffusion`` package.

Before the split these tests read one module; the code now spans several, so a read of
``strategy.py`` alone would silently miss a moved body (and a negative assert would pass
vacuously).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
from pathlib import Path
from types import ModuleType
from typing import Any

PACKAGE = "spectramr.infrastructure.training.strategies.diffusion"


def _modules() -> list[ModuleType]:
    package = importlib.import_module(PACKAGE)
    # iter_modules imports nothing; import_module lets an import error propagate.
    names = sorted(m.name for m in pkgutil.iter_modules(package.__path__))
    return [importlib.import_module(f"{PACKAGE}.{name}") for name in names]


def sources(*modules: str) -> str:
    """Concatenated source of the named package modules, in the order given."""
    return "\n".join(inspect.getsource(importlib.import_module(f"{PACKAGE}.{m}")) for m in modules)


def package_source() -> str:
    """Concatenated source of every module under ``diffusion/``."""
    return "\n".join(inspect.getsource(m) for m in _modules())


def package_trees() -> list[ast.Module]:
    """The parsed tree of each module under ``diffusion/``."""
    return [ast.parse(inspect.getsource(m)) for m in _modules()]


def patch_everywhere(monkeypatch: Any, name: str, value: Any) -> list[str]:
    """Set ``name`` on every package module that binds it; return those module names."""
    patched = []
    for module in _modules():
        if name in vars(module):
            monkeypatch.setattr(module, name, value)
            patched.append(module.__name__.rsplit(".", 1)[-1])
    return patched


def package_files() -> list[str]:
    """Repo-relative path of every ``.py`` under ``diffusion/``, for tests that pin source paths."""
    root = Path(__file__).resolve().parents[5]
    base = root / "src/spectramr/infrastructure/training/strategies/diffusion"
    return sorted(str(p.relative_to(root)) for p in base.glob("*.py"))


_NOISE_SIGMA_USERS = {
    "config_reads",
    "generator_call",
    "metrics_passes",
    "residual_calibration",
    "residual_scoring",
}


def patch_noise_sigma_source(monkeypatch: Any, value: Any) -> list[str]:
    """Patch ``noise_sigma_source`` in every module that reads it, and say which."""
    patched = patch_everywhere(monkeypatch, "noise_sigma_source", value)
    assert set(patched) >= _NOISE_SIGMA_USERS, patched
    return patched


# Execution order of the stage bodies; the orchestrator holds the prelude and the tail, so it goes last.
METRICS_STAGES = (
    "metrics_scale",
    "metrics_basis",
    "metrics_loss",
    "metrics_image",
    "metrics_passes",
    "metrics_merge_stage",
    "metrics_pass",
)


def metrics_source() -> str:
    """Source of the validation metric pass: the orchestrator and its six stages."""
    return sources(*METRICS_STAGES)


def _is_context_sync(node: ast.stmt) -> bool:
    """``x = ctx.x``, ``ctx.x = x`` and ``ctx = Context()``: the stage plumbing, not original statements."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
        return False
    target, value = node.targets[0], node.value
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "ctx"
    ):
        return isinstance(value, ast.Name) and value.id == target.attr
    if (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and value.value.id == "ctx"
    ):
        return isinstance(target, ast.Name) and target.id == value.attr
    return isinstance(target, ast.Name) and target.id == "ctx" and isinstance(value, ast.Call)


class _DropContextSync(ast.NodeTransformer):
    def generic_visit(self, node: ast.AST) -> ast.AST:
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list):
                kept = [s for s in stmts if not _is_context_sync(s)]
                setattr(node, field, kept or [ast.Pass()])
        return super().generic_visit(node)


def merged_function_tree(*modules: str) -> ast.FunctionDef:
    """One synthetic function whose body is every top-level function body of ``modules``, in order."""
    body: list[ast.stmt] = []
    offset = 0
    for name in modules:
        text = inspect.getsource(importlib.import_module(f"{PACKAGE}.{name}"))
        tree = ast.parse(text)
        ast.increment_lineno(tree, offset)  # line order then follows the module order given
        offset += text.count("\n") + 1
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                body.extend(node.body)
    merged = ast.FunctionDef(
        name="merged",
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body,
        decorator_list=[],
    )
    return ast.fix_missing_locations(_DropContextSync().visit(merged))


PREDICTION_STAGES = (
    "prediction_cold_inputs",
    "prediction_maps",
    "prediction_cold",
    "prediction_latent",
    "prediction_pass",
)

# A class method whose body now lives in stage modules; ``method_source`` reads those instead of the delegate.
VALIDATION_STAGES = (
    "validation_pass",
    "validation_setup",
    "validation_rung_timestep",
    "validation_rung",
    "validation_epilogue",
)

INPUT_STAGES = (
    "inputs_pass",
    "inputs_normalize",
    "inputs_shape",
    "inputs_forward",
    "inputs_smaps",
    "inputs_declare",
)

LOSS_STAGES = ("losses_pass", "losses_forward", "losses_terms", "losses_report")

_DELEGATED = {
    "_compute_losses_impl": LOSS_STAGES,
    "_prepare_diffusion_inputs": INPUT_STAGES,
    "validation_step": VALIDATION_STAGES,
    "_compute_validation_metrics": METRICS_STAGES,
    "_generate_validation_prediction": PREDICTION_STAGES,
    "_log_validation_images_to_tensorboard": ("tb_images", "tb_render", "tb_panels"),
}


def method_source(method: Any) -> str:
    """Source of a strategy method's body, following a delegate into the stages that hold it."""
    owned = getattr(method, "__qualname__", "").startswith("DiffusionTrainingStrategy.")
    stages = _DELEGATED.get(method.__name__) if owned else None
    return sources(*stages) if stages else inspect.getsource(method)


def prediction_source() -> str:
    return sources(*PREDICTION_STAGES)


def validation_source() -> str:
    """Source of the validation step: the orchestrator first (prelude), then the stages in order."""
    return sources(*VALIDATION_STAGES)


#: Modules that held module-level helpers before the split; they were never part of the class source.
_NOT_CLASS = ("strategy", "validation_keys", "metric_merge", "config_reads", "twin", "stage_skip")


def class_source() -> str:
    """What ``inspect.getsource(DiffusionTrainingStrategy)`` covered before the split: the class
    body plus the modules whose functions are bound into it (not the XDiffusion modules)."""
    strategy = importlib.import_module(f"{PACKAGE}.strategy")
    own = inspect.getsource(strategy.DiffusionTrainingStrategy)
    rest = [
        inspect.getsource(m)
        for m in _modules()
        if (name := m.__name__.rsplit(".", 1)[-1]) not in _NOT_CLASS
        and not name.startswith("x_diffusion")
    ]
    return "\n".join([own, *rest])
