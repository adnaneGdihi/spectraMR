"""Unknown degradation options raise at dispatch instead of being ignored by ``**kw`` kernels."""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch

from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY, apply_degradation
from spectramr.infrastructure.physics.degradations.options import (
    OPEN_KERNEL_OPTIONS,
    UNREAD_OPTIONS,
)
from spectramr.infrastructure.physics.degradations.spec import SliceKernel
from spectramr.infrastructure.physics.scanner_presets import resolve_profile


def _x() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.complex(
        torch.randn(1, 1, 32, 32, generator=g), torch.randn(1, 1, 32, 32, generator=g)
    )


# op, a correct option and value, a misspelling of it
_CASES = [
    ("b0", {"strength": 3.0}, "strengthh"),
    ("b0_geometric_distortion", {"dwell_time": 4e-4}, "dwell_tim"),
    ("magic_angle", {"tissue_class": "msk", "collagen_fraction": 0.9}, "collagen_fraciton"),
]


@pytest.mark.parametrize(("name", "good", "typo"), _CASES)
def test_a_correct_option_changes_the_output(name, good, typo):
    x = _x()
    default = apply_degradation(name, x, 0.5, seed=3)
    tuned = apply_degradation(name, x, 0.5, seed=3, **good)
    assert not torch.equal(default, tuned)


@pytest.mark.parametrize(("name", "good", "typo"), _CASES)
def test_a_misspelt_option_on_these_named_kernels_is_a_type_error(name, good, typo):
    with pytest.raises(TypeError, match=typo):
        apply_degradation(name, _x(), 0.5, seed=3, **{typo: 1.0})


def test_a_misspelt_option_on_an_open_kernel_raises_naming_the_legal_ones():
    with pytest.raises(ValueError, match="truncation_fractio") as exc:
        apply_degradation("gibbs", _x(), 0.5, seed=3, truncation_fractio=1.0)
    assert "gibbs" in str(exc.value) and "truncation_fraction" in str(exc.value)


def test_chemical_shift_names_its_options_so_a_misspelling_is_a_type_error():
    x = _x()
    assert not torch.equal(
        apply_degradation("chemical_shift", x, 0.5, seed=3),
        apply_degradation("chemical_shift", x, 0.5, seed=3, shift_pixels=4.0),
    )
    with pytest.raises(TypeError):
        apply_degradation("chemical_shift", x, 0.5, seed=3, shift_pixel=1.0)


def test_spike_names_its_options_so_a_misspelling_is_a_type_error():
    x = _x()
    assert not torch.equal(
        apply_degradation("spike", x, 0.5, seed=3),
        apply_degradation("spike", x, 0.5, seed=3, probability=0.2),
    )
    with pytest.raises(TypeError):
        apply_degradation("spike", x, 0.5, seed=3, prob=0.2)


@pytest.mark.parametrize("name", ["b0", "gibbs", "bias"])
def test_external_b0_field_raises_with_its_reason(name):
    with pytest.raises(ValueError, match="external_b0_field") as exc:
        apply_degradation(name, _x(), 0.5, seed=3, external_b0_field=torch.zeros(32, 32))
    assert "digital twin" in str(exc.value)


def test_a_misspelt_option_on_a_named_kernel_still_raises():
    with pytest.raises(TypeError):
        apply_degradation("bias", _x(), 0.5, seed=3, max_log_bb=1.0)


@pytest.mark.parametrize(("name", "theta"), [("eddy", 0.4), ("spike", 0.3)])
def test_a_chain_link_call_shape_passes(name, theta):
    assert apply_degradation(name, _x(), theta, seed=5).shape == (1, 1, 32, 32)


def test_profile_conditioned_caller_shape_passes():
    profile = resolve_profile("m4raw_0.3T")
    for name in ("b0", "b0_geometric_distortion", "chemical_shift"):
        out = apply_degradation(name, _x(), 0.5, seed=2, profile=profile)
        assert out.shape == (1, 1, 32, 32)


def test_endpoint_kwarg_caller_shape_passes():
    out = apply_degradation("b0", _x(), 0.5, seed=2, max_strength=2.0)
    assert out.shape == (1, 1, 32, 32)


def _key_nodes(n: ast.AST, kw: str) -> list[ast.AST]:
    is_kw = lambda v: isinstance(v, ast.Name) and v.id == kw  # noqa: E731
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_kw(n.func.value):
        return n.args[:1]
    if isinstance(n, ast.Subscript) and is_kw(n.value):
        return [n.slice]
    if isinstance(n, ast.Compare) and any(is_kw(c) for c in n.comparators):
        return [n.left]
    return []


def test_declared_options_cover_every_name_the_kernel_reads():
    for name, declared in OPEN_KERNEL_OPTIONS.items():
        kernel = DEGRADATION_REGISTRY[name].implementations
        impl = next(i for i in kernel.values() if isinstance(i, SliceKernel))
        fn = impl.kernel
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        assert isinstance(tree, ast.FunctionDef), name
        if tree.args.kwarg is None:  # named slice options; the entry guards the volume **kw
            assert declared <= {a.arg for a in tree.args.args}, name
            continue
        kw = tree.args.kwarg.arg
        read = {
            c.value
            for n in ast.walk(tree)
            for c in _key_nodes(n, kw)
            if isinstance(c, ast.Constant)
        }
        assert read <= declared, f"{name}: kernel reads {sorted(read - declared)} undeclared"


def test_declared_names_are_registered_and_unread_options_are_not_declared():
    assert set(OPEN_KERNEL_OPTIONS) <= set(DEGRADATION_REGISTRY)
    assert not set(UNREAD_OPTIONS) & set().union(*OPEN_KERNEL_OPTIONS.values())
