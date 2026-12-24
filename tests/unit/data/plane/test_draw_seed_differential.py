"""The plane's Python draw keys against the exported Rust derivation, byte for byte.

``draws.stream_seed`` and ``draws.loader_seed`` spell the token grammars in Python and the Rust
stages spell them again; every call shape here must give the seed the Rust derivation gives for the
same literal token, so the two spellings cannot drift apart unseen.
"""

from __future__ import annotations

import pytest

from spectramr.core.seeding import SeedPlan, active_plan, install_plan
from spectramr.data.plane import draws
from spectramr.data.plane._native import native

ROOTS = (0, 7, -3, 2**70, -(2**64))
SAMPLES = ("s", "17", "a|b", "")
OPS = ("RandomFlip", "Queue.shuffle_patches")


def _want(root: int, token: str) -> int:
    return native.derive_seed(root, "data_sample", [token])


class _Counted:
    def __init__(self, k: int) -> None:
        self.k = k

    def _plane_next_draw(self) -> int:
        return self.k


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("op", OPS)
def test_a_scope_draw_has_the_exported_seed(root, sample, op):
    with draws.draw_scope(sample, pass_index=3, seed=root):
        assert draws.stream_seed(op, _Counted(4)) == _want(root, f"plane|3|{sample}|{op}|4")
        assert draws.stream_seed(op) == _want(root, f"plane|3|{sample}|{op}|s0")
        assert draws.stream_seed(op) == _want(root, f"plane|3|{sample}|{op}|s1")


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("role", draws.ROLES)
def test_a_loader_role_has_the_exported_seed(root, role):
    with draws.draw_scope("x", seed=root):
        assert draws.loader_seed(role) == _want(root, f"plane|role|{role}")
        assert draws.loader_seed(None) == root


def test_a_planned_draw_has_the_exported_seed():
    previous = active_plan()
    install_plan(SeedPlan(11))
    try:
        root = draws.plan_root()
        with draws.draw_scope("p", pass_index=2):
            assert draws.stream_seed("op", _Counted(1)) == _want(root, "plane|2|p|op|1")
        assert draws.loader_seed("val") == _want(root, "plane|role|val")
    finally:
        if previous is not None:
            install_plan(previous)
