"""Shared pieces of the ``project+`` goldens: building a plane subject, running a stage on it (plain,
under a draw scope, or with given draws), and a path-free view of the result for the digest.

The golden modules never import the parity files they replace; the subject builder is the one
``_digest_project`` already uses (``project/_parity.build``), so both sections share one."""

from __future__ import annotations

import numpy as np

import spectramr.data.plane as T
from spectramr.data.plane._native import native
from tests.unit.data.plane.project._parity import build


def subject(entries: dict, tio=T):
    return build(tio, entries)


def view(v, root: str | None = None):
    """``v`` with each image as (class, data, affine), each subject as its items, history and draw
    counters, and ``root`` (a temporary directory) cut out of every string."""
    if isinstance(v, T.Subject):
        items = [(k, view(x, root)) for k, x in v.items()]
        return ["S", items, view(list(v.applied_transforms), root), f"draws{v._plane_draws}"]
    if isinstance(v, T.Image):
        return ["I", type(v).__name__, v.data, np.asarray(v.affine)]
    if isinstance(v, str):
        return v.replace(root, "<tmp>") if root else v
    if isinstance(v, dict):
        return {k: view(x, root) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return type(v)(view(x, root) for x in v)
    return v


def error(fn) -> str:
    """The error ``fn()`` raises, as ``Type: text`` (the text is part of the contract)."""
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    raise AssertionError("expected an error")


def attempt(fn) -> list:
    """``fn()``, or the error text when it raises (a stage refused at construction)."""
    try:
        return fn()
    except Exception as e:  # the error is part of the contract
        return [f"{type(e).__name__}: {e}"]


def apply(stage, entries: dict, *, given=None, scope=None, root=None, build_with=None) -> list:
    """The stage's output and its input after the call, or the error text.

    ``given``: the draws, as ``plane_stage_apply``'s replay dict; ``scope``: ``(name, pass, seed)``
    of a draw scope for native draws; neither: a plain call."""
    s = (build_with or subject)(entries)
    try:
        if given is not None:
            out = native.plane_stage_apply(stage, s, None, given)
        elif scope is not None:
            with T.draw_scope(scope[0], pass_index=scope[1], seed=scope[2]):
                out = stage(s)
        else:
            out = stage(s)
    except Exception as e:  # the error is part of the contract
        return [view(f"{type(e).__name__}: {e}", root)]
    return [view(out, root), view(s, root)]


def native_draws(make, entries_of, root=None) -> list:
    """Native draws over three samples and two passes: fixed per sample, different across samples."""
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        outs += apply(make(), entries_of(fid), scope=(fid, p, 13), root=root)
    return outs
