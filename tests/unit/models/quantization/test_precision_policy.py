"""SPEC-LIFECYCLE-001 Q4: the precision pin; ``is_physics_module`` is its only predicate."""

import ast
import inspect
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn

from spectramr.models.quantization import precision_policy as pp
from spectramr.models.quantization.types import PinnedPrecisionError, PinnedScopeQuantError

SRC = Path(pp.__file__).parent


class _Net(nn.Module):
    """A container with a forward (``ModuleDict`` has none, so the plant could not run it)."""

    def __init__(self) -> None:
        super().__init__()
        self.dc = _Dc()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dc(x)


class _Dc(nn.Module):
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def test_pinned_modules_takes_no_predicate_parameter() -> None:
    assert list(inspect.signature(pp.pinned_modules).parameters) == ["model"]


def test_the_only_physics_predicate_is_the_one_in_physics_modules() -> None:
    from spectramr.models.physics_modules import is_physics_module

    assert pp.is_physics_module is is_physics_module
    for path in SRC.glob("*.py"):
        tree = ast.parse(path.read_text())
        defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert not {d for d in defs if "physics" in d and d.startswith(("is_", "_is_"))}, path


def test_pinned_precision_stores_its_dtype() -> None:
    assert pp.PinnedPrecision(nn.Identity(), "fp16").dtype == "fp16"
    assert pp.DTYPES["fp32"] is torch.float32 and pp.DTYPES["fp16"] is torch.float16


def test_pinned_modules_finds_marked_modules_by_dotted_name() -> None:
    model = nn.ModuleDict({"dc": _Dc(), "body": nn.Linear(2, 2)})
    assert set(pp.pinned_modules(model)) == {"dc"}


def test_pinned_precision_keeps_fp32_under_autocast() -> None:
    wrapped = pp.PinnedPrecision(nn.Linear(2, 2), "fp32")
    with torch.autocast("cpu", dtype=torch.float16):
        assert wrapped(torch.randn(1, 2)).dtype == torch.float32


def test_a_pinned_module_under_fp16_autocast_when_fp32_is_declared_fails() -> None:
    model = _Net()  # not wrapped: autocast turns its output fp16
    with torch.autocast("cpu", dtype=torch.float16), pytest.raises(PinnedPrecisionError):
        pp.assert_pinned_dtypes(model, "fp32", torch.randn(1, 2))


def test_a_qdq_node_feeding_a_pinned_scope_is_refused() -> None:
    # importorskip skips when onnx is absent; with onnx present the stub's NotImplementedError is
    # the expected failure, so installing the export extra never turns the suite red.
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s"], ["q"], name="head/q"),
        helper.make_node("DequantizeLinear", ["q", "s"], ["dq"], name="head/dq"),
        helper.make_node("Relu", ["dq"], ["y"], name="dc1/relu"),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor("s", TensorProto.FLOAT, [], [0.1])],
    )  # fmt: skip
    model = helper.make_model(graph)
    onnx.checker.check_model(model)
    with pytest.raises(PinnedScopeQuantError):
        pp.assert_no_qdq_on_pinned(model, ["dc1"])
    pp.assert_no_qdq_on_pinned(model, ["other"])


def test_pin_physics_modules_makes_the_unwrapped_failure_pass_and_is_idempotent() -> None:
    model, scopes = pp.pin_physics_modules(_Net())
    assert scopes == ("dc",) and isinstance(model.dc, pp.PinnedPrecision)
    again, scopes2 = pp.pin_physics_modules(model)
    assert scopes2 == ("dc",) and isinstance(again.dc.inner, _Dc)
    with torch.autocast("cpu", dtype=torch.float16):
        pp.assert_pinned_dtypes(model, "fp32", torch.randn(1, 2))


def test_pinned_precision_rejects_an_unknown_dtype() -> None:
    with pytest.raises(ValueError, match="pinned dtype"):
        pp.PinnedPrecision(nn.Identity(), "bf16")  # type: ignore[arg-type]


def test_pin_physics_modules_is_the_wiring_the_export_cli_calls() -> None:
    src = (SRC.parents[1] / "cli" / "commands" / "export.py").read_text()
    assert "pin_physics_modules(model" in src and "pinned_scopes=pinned_scopes" in src


def test_qdq_in_a_graph_without_scoped_node_names_cannot_be_verified() -> None:
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s"], ["q"], name="node_q"),
        helper.make_node("DequantizeLinear", ["q", "s"], ["y"], name="node_dq"),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor("s", TensorProto.FLOAT, [], [0.1])],
    )  # fmt: skip
    with pytest.raises(PinnedScopeQuantError, match="cannot verify"):
        pp.assert_no_qdq_on_pinned(helper.make_model(graph), ["dc1"])
