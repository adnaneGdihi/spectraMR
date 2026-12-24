"""The diffusion loss stage computes its terms inside one shared image-bridge scope."""

from __future__ import annotations

import ast
import inspect

from spectramr.infrastructure.training.strategies.diffusion import losses_terms


def test_loss_computer_runs_inside_shared_kspace_images() -> None:
    tree = ast.parse(inspect.getsource(losses_terms))
    scoped = []
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None) == "shared_kspace_images"
            for item in node.items
        ):
            scoped.extend(ast.walk(node))
    calls = [
        n
        for n in scoped
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "compute"
        and getattr(n.func.value, "attr", None) == "loss_computer"
    ]
    assert len(calls) == 1
