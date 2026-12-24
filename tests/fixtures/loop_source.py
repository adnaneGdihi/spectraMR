"""The source of ``_execute_training_loop`` as one function, wherever its stages live.

The loop body is cut into stage functions that read and write a ``LoopContext``. Tests that pin a
literal, a call order or a gate in the loop read the text through :func:`getsource`, which puts each
stage back in place of its call, drops the context plumbing (``x = ctx.x`` / ``ctx.x = x``), reads
any other ``ctx.x`` as ``x`` and
turns ``return StepOutcome.STOP`` back into ``break``. A ``try``/``finally`` around the iteration loop
is unwrapped and dedented, so the loop body sits at its own level. The result is the function as it was before
the cut, so a positive literal that moved still fails loudly and a negative one keeps its meaning.
"""

from __future__ import annotations

import ast
import inspect
import io
import re
import tokenize
from pathlib import Path
from types import ModuleType
from typing import Any

import spectramr

_PIPELINES = Path(spectramr.__file__).resolve().parent / "pipelines"
LOOP_FUNCTION = "_execute_training_loop"
_STAGE_INDENT = 4
_CTX_READ = re.compile(r"\bctx\.(?=\w)")


def _loop_files() -> list[Path]:
    files: list[Path] = []
    package = _PIPELINES / "training" / "loop"
    if package.is_dir():
        files += sorted(package.glob("*.py"))
    return [p for p in files if p.is_file()]


def _is_ctx_sync(node: ast.stmt) -> bool:
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
        return False
    target, value = node.targets[0], node.value
    if isinstance(target, ast.Name) and isinstance(value, ast.Attribute):
        return (
            isinstance(value.value, ast.Name)
            and value.value.id == "ctx"
            and value.attr == target.id
        )
    if isinstance(target, ast.Attribute) and isinstance(value, ast.Name):
        return (
            isinstance(target.value, ast.Name)
            and target.value.id == "ctx"
            and target.attr == value.id
        )
    return False


def _is_return_of(node: ast.stmt, attr: str) -> bool:
    return (
        isinstance(node, ast.Return)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == attr
    )


def _wraps_the_iteration_loop(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Try)
        and not node.handlers
        and not node.orelse
        and isinstance(node.body[0], ast.For)
    )


def _is_loop_context_build(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "LoopContext"
    )


def _string_continuation_lines(text: str) -> set[int]:
    out: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)):
            out.update(range(tok.start[0] + 1, tok.end[0] + 1))
    return out


def _calls_stage(node: ast.stmt, stages: dict[str, Any]) -> str | None:
    """The stage a statement invokes: ``stage(ctx...)``, ``return stage(ctx...)`` or the STOP form."""
    call: ast.expr | None = None
    if isinstance(node, (ast.Expr, ast.Return)):
        call = node.value
    elif (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.comparators[0], ast.Attribute)
        and node.test.comparators[0].attr == "STOP"
    ):
        call = node.test.left
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in stages
        and call.args
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == "ctx"
    ):
        return call.func.id
    return None


class _Source:
    def __init__(self) -> None:
        self.lines: dict[Path, list[str]] = {}
        self.cont: dict[Path, set[int]] = {}
        self.funcs: dict[str, tuple[Path, ast.FunctionDef]] = {}
        for path in _loop_files():
            text = path.read_text(encoding="utf-8")
            self.lines[path] = text.splitlines()
            self.cont[path] = _string_continuation_lines(text)
            for node in ast.parse(text).body:
                if isinstance(node, ast.FunctionDef):
                    self.funcs[node.name] = (path, node)

    def _drop(self, path: Path, node: ast.FunctionDef) -> tuple[set[int], dict[int, str]]:
        """Lines to delete from a stage body and lines to rewrite (``return STOP`` -> ``break``)."""
        drop: set[int] = set()
        rewrite: dict[int, str] = {}
        for sub in ast.walk(node):
            if not isinstance(sub, ast.stmt) or sub is node:
                continue
            if _is_ctx_sync(sub):
                drop.update(range(sub.lineno, sub.end_lineno + 1))
            elif _is_return_of(sub, "STOP"):
                text = self.lines[path][sub.lineno - 1]
                rewrite[sub.lineno] = text[: len(text) - len(text.lstrip())] + "break"
        if node.body and _is_return_of(node.body[-1], "CONTINUE"):
            drop.add(node.body[-1].lineno)
        return drop, rewrite

    def stage_text(self, name: str, indent: int) -> list[str]:
        path, node = self.funcs[name]
        drop, rewrite = self._drop(path, node)
        first = node.body[0].lineno
        for stmt in node.body:
            if not _is_ctx_sync(stmt):
                break
            first = stmt.end_lineno + 1
        shift = indent - _STAGE_INDENT
        out: list[str] = []
        for ln in range(first, node.end_lineno + 1):
            if ln in drop:
                continue
            text = rewrite.get(ln, self.lines[path][ln - 1])
            if ln in self.cont[path] or not text.strip():
                out.append(text)
            else:
                text = _CTX_READ.sub("", text)
                out.append(" " * shift + text if shift >= 0 else text[-shift:])
        return out

    def loop(self) -> str:
        path, fn = self.funcs[LOOP_FUNCTION]
        skip: dict[int, tuple[int, str, int]] = {}
        dedent: set[int] = set()
        for node in fn.body:
            if _wraps_the_iteration_loop(node):
                first, last = node.body[0].lineno, node.finalbody[0].lineno
                skip.update({ln: (ln, "", 0) for ln in range(node.lineno, first)})
                end = node.body[-1].end_lineno
                skip.update({ln: (ln, "", 0) for ln in range(end + 1, last)})
                dedent.update(range(first, node.end_lineno + 1))
        for node in ast.walk(fn):
            if not isinstance(node, ast.stmt) or node is fn:
                continue
            stage = _calls_stage(node, {k: v for k, v in self.funcs.items() if k != LOOP_FUNCTION})
            if stage:
                skip[node.lineno] = (node.end_lineno, stage, node.col_offset)
            elif _is_ctx_sync(node) or _is_loop_context_build(node):
                skip[node.lineno] = (node.end_lineno, "", 0)
        out: list[str] = []
        ln = fn.lineno
        while ln <= fn.end_lineno:
            if ln in skip:
                end, stage, col = skip[ln]
                if stage:
                    shift = _STAGE_INDENT if ln in dedent else 0
                    out.extend(self.stage_text(stage, col - shift))
                ln = end + 1
                continue
            text = self.lines[path][ln - 1]
            out.append(text[_STAGE_INDENT:] if ln in dedent and ln not in self.cont[path] else text)
            ln += 1
        return "\n".join(out) + "\n"


def loop_source() -> str:
    """``_execute_training_loop`` with every stage inlined at its call site."""
    return _Source().loop()


def family_source() -> str:
    """``pipelines/training_loop.py`` plus the files of ``training/loop/`` as one module text."""
    texts = [p.read_text(encoding="utf-8") for p in _loop_files()]
    return "\n".join(t.replace("from __future__ import annotations\n", "") for t in texts)


def getsource(obj: Any) -> str:
    """``inspect.getsource``, except that the loop function and its module come back whole."""
    if getattr(obj, "__name__", None) == LOOP_FUNCTION and callable(obj):
        return loop_source()
    if isinstance(obj, ModuleType) and obj.__name__ == "spectramr.pipelines.training.loop.runner":
        return family_source()
    return inspect.getsource(obj)
