"""Splice a statement into the real training loop by AST position, never by line offset."""

from __future__ import annotations

import ast


def plant_first_in_loop(src: str, stmt: str, loop_var: str = "iteration") -> str:
    """``src`` with ``stmt`` as the first statement of the one ``for <loop_var> in ...`` body."""
    loops = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == loop_var
    ]
    assert len(loops) == 1, f"expected one `for {loop_var}` loop, found {len(loops)}; update plant"
    first = loops[0].body[0]
    lines = src.splitlines(keepends=True)
    lines.insert(first.lineno - 1, " " * first.col_offset + stmt + "\n")
    planted = "".join(lines)
    ast.parse(planted)  # a plant that does not parse would go red for the wrong reason
    return planted
