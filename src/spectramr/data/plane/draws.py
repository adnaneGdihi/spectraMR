"""Parameter draws of the plane's random operations: named Philox streams, never a global RNG.

Every draw reads its own stream of the seed handler's ``data_sample`` stream, keyed by the token
``plane|<pass>|<sample>|<operation>|<k>``: pass and sample come from the active
:func:`draw_scope`, ``k`` counts the draws already made on the subject (it travels with copies and
pickles), so a chain's draws are a function of (seed, pass, sample, position) only. The root is
the scope's explicit ``seed`` when given, else the installed :class:`~spectramr.core.seeding.SeedPlan`.

A loader built for a role (``train`` or ``val``) roots its samples' scopes at
``derive_seed(root, "data_sample", ["plane|role|<role>"])`` (:func:`loader_seed`), so the two
roles draw from separate streams, as ``plan.generator(DATA_LOADER, role)`` keys them. The
Rust stages read that root from the scope, so they key by role with no token of their own.
Per-sample degradation draws are rooted at their transform's run seed, not the scope, and keep
their shape (run seed, transform, file id, slice).

With no active scope, or a scope without a seed and no plan, a random operation raises: the plane
has no unseeded source to fall back to. The draws are therefore not torch's: a run seeded with
``torch.manual_seed`` gets different (equally distributed) parameters than torchio.
"""

from __future__ import annotations

import contextvars
import itertools
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import active_plan
from spectramr.data.plane._native import native


@dataclass
class DrawScope:
    sample: str
    pass_index: int = 0
    seed: int | None = None
    _count: Iterator[int] = field(default_factory=itertools.count, repr=False)
    #: The loader role whose root ``seed`` already is (None: no loader role folded in).
    role: str | None = None


#: The loader roles with a stream of their own.
ROLES = ("train", "val")

_SCOPE: contextvars.ContextVar[DrawScope | None] = contextvars.ContextVar(
    "spectramr_plane_draw_scope", default=None
)


@contextmanager
def draw_scope(
    sample: object, *, pass_index: int = 0, seed: int | None = None, role: str | None = None
) -> Iterator[DrawScope]:
    """Make random operations in the block draw for ``sample`` in pass ``pass_index``."""
    scope = DrawScope(str(sample), int(pass_index), None if seed is None else int(seed))
    scope.role = check_role(role)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


@contextmanager
def reenter(scope: DrawScope) -> Iterator[DrawScope]:
    """Make ``scope`` (one already opened, with its counter) active again for the block."""
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def _scope(operation: str) -> DrawScope:
    scope = _SCOPE.get()
    if scope is None:
        raise RuntimeError(
            f"{operation} draws random parameters and no spectramr.data.plane.draw_scope is "
            "active; the plane never draws from an unseeded or global generator. Open "
            "draw_scope(sample, pass_index=..., seed=...) around the call (the loader opens one "
            "per sample)."
        )
    return scope


def scope_seed() -> int | None:
    """The explicit seed of the active scope (None: none, or the plan's); a worker thread reopens it."""
    scope = _SCOPE.get()
    return None if scope is None else scope.seed


def check_role(role: str | None) -> str | None:
    """``role`` when it is a loader role or None; any other value raises."""
    if role is not None and role not in ROLES:
        raise ValueError(f"plane draw role {role!r}; valid: {ROLES} or None")
    return role


def loader_seed(role: str | None) -> int | None:
    """The root a loader of ``role`` gives its samples' scopes: the active scope's seed (else the
    plan's root) with the role folded in once; None when there is no root. Without a role, the
    active scope's seed as it is."""
    scope = _SCOPE.get()
    if check_role(role) is None:
        return None if scope is None else scope.seed
    if scope is not None and scope.role is not None:
        if scope.role != role:
            raise RuntimeError(f"a {role} loader iterated inside a {scope.role} draw scope")
        return scope.seed
    root = scope.seed if scope is not None and scope.seed is not None else plan_root()
    if root is None:
        return None
    return native.plane_role_seed(root, role)


def stage_key() -> tuple[int | None, int, str] | None:
    """``(root, pass, sample)`` of the active scope for the Rust stages (root None: no seed and
    no plan); None when no scope is open. The stages key each draw as :func:`stream_seed` does."""
    scope = _SCOPE.get()
    if scope is None:
        return None
    root = scope.seed if scope.seed is not None else plan_root()
    return root, scope.pass_index, scope.sample


def plan_root() -> int | None:
    """The installed plan's root of the per-sample stream, None without a plan."""
    plan = active_plan()
    return None if plan is None else plan._root(SeedStream.DATA_SAMPLE)


def stream_seed(operation: str, subject: object = None) -> int:
    """The seed of the next draw of ``operation`` on ``subject`` (or on the scope)."""
    scope = _scope(operation)
    counter = getattr(subject, "_plane_next_draw", None)
    k = str(counter()) if counter is not None else f"s{next(scope._count)}"
    root = scope.seed if scope.seed is not None else plan_root()
    if root is None:
        raise RuntimeError(
            f"{operation} draws random parameters, the draw scope gives no seed and no SeedPlan "
            "is installed (seed_and_check_health installs one per run)"
        )
    return native.plane_draw_seed(root, scope.pass_index, scope.sample, operation, k)


def uniform(
    operation: str, subject: object, n: int, low: float = 0.0, high: float = 1.0
) -> list[float]:
    """``n`` draws uniform in ``[low, high)`` from one stream."""
    return native.plane_uniform(stream_seed(operation, subject), n, float(low), float(high))


def choose(operation: str, subject: object, weights) -> int:
    """One index drawn with probability proportional to ``weights``."""
    return native.plane_choose(stream_seed(operation, subject), [float(w) for w in weights])


def below(operation: str, subject: object, bound: int, n: int) -> list[int]:
    """``n`` integers uniform in ``[0, bound)`` from one stream."""
    return list(native.plane_below(stream_seed(operation, subject), int(bound), n))


def permutation(operation: str, subject: object, n: int) -> list[int]:
    """A permutation of ``range(n)`` from one stream."""
    return list(native.plane_permutation(stream_seed(operation, subject), int(n)))
