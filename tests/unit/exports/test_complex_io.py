"""Q5 complex-tensor export: declarations (green), prototype behaviour (strict xfail)."""

import dataclasses
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn

from spectramr.exports import _optional
from spectramr.exports.complex_io import (
    ComplexPackedModule,
    ExportIOContract,
    TensorSpec,
    unpack,
)
from spectramr.exports.onnx.onnx_exporter import ONNXExporter
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.unit

_B, _C, _H, _W = 2, 4, 32, 32
_CONTRACT = ExportIOContract(
    inputs=(TensorSpec("kspace", "complex64", (_B, _C, _H, _W)),),
    outputs=(TensorSpec("image", "complex64", (_B, 1, _H, _W)),),
)
_ROUNDTRIP = ExportIOContract(
    inputs=(TensorSpec("x", "complex64", (_B, 1, _H, _W)),),
    outputs=(TensorSpec("y", "complex64", (_B, 1, _H, _W)),),
)


class _ToyRecon(nn.Module):
    """ifft2c, conjugate-smap coil combination, then a Conv2d on (real, imag) channels."""

    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer(
            "smaps", torch.randn(1, _C, _H, _W, dtype=torch.complex64, generator=g)
        )
        self.conv = nn.Conv2d(2, 2, 3, padding=1)
        torch.manual_seed(1)
        self.conv.reset_parameters()

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        img = (ifft2c(k) * self.smaps.conj()).sum(dim=1, keepdim=True)
        ri = self.conv(torch.view_as_real(img).permute(0, 4, 2, 3, 1)[..., 0])
        # unsqueeze before view_as_complex: the ONNX exporter has no lowering for a complex unsqueeze
        return torch.view_as_complex(ri.permute(0, 2, 3, 1).unsqueeze(1).contiguous())


class _RoundTrip(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ifft2c(fft2c(x))


def _kspace() -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    return torch.randn(_B, _C, _H, _W, dtype=torch.complex64, generator=g)


def _pack(k: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(k)


# ---- green: declarations and characterization ----------------------------------------------


def test_tensor_spec_and_contract_are_frozen_declarations() -> None:
    spec = _CONTRACT.inputs[0]
    assert (spec.name, spec.dtype, spec.shape) == ("kspace", "complex64", (_B, _C, _H, _W))
    assert _CONTRACT.outputs[0].name == "image"
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.name = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        _CONTRACT.inputs = ()  # type: ignore[misc]


def test_complex_io_is_not_reachable_from_the_exports_package() -> None:
    code = "import sys, spectramr.exports; print('spectramr.exports.complex_io' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_onnx_exporter_currently_rejects_a_complex_input(tmp_path) -> None:
    out_path = tmp_path / "m.onnx"
    with (
        patch("torch.onnx.export") as mock_export,
        pytest.raises(ValueError, match="complex-dtype"),
    ):
        ONNXExporter().export(_ToyRecon(), out_path, input_sample=_kspace())
    mock_export.assert_not_called()


# ---- red: prototype behaviour ---------------------------------------------------------------


def test_wrapper_is_identity_at_the_torch_level() -> None:
    model, k = _ToyRecon().eval(), _kspace()
    (out,) = unpack(ComplexPackedModule(model, _CONTRACT)(_pack(k)), _CONTRACT)
    torch.testing.assert_close(out, model(k), rtol=1e-4, atol=1e-5)


def test_planted_real_imag_swap_is_detected() -> None:
    model, k = _ToyRecon().eval(), _kspace()
    swapped = _pack(k).flip(-1)
    (out,) = unpack(ComplexPackedModule(model, _CONTRACT)(swapped), _CONTRACT)
    assert not torch.allclose(out, model(k), rtol=1e-4, atol=1e-5)


def test_planted_real_only_unpack_is_detected() -> None:
    model, k = _ToyRecon().eval(), _kspace()
    packed_out = ComplexPackedModule(model, _CONTRACT)(_pack(k))
    real_only = torch.view_as_complex(
        torch.stack([packed_out[..., 0], torch.zeros_like(packed_out[..., 0])], -1)
    )
    assert not torch.allclose(real_only, model(k), rtol=1e-4, atol=1e-5)


def test_complex_input_without_the_wrapper_names_complex_packed_module(tmp_path) -> None:
    with patch("torch.onnx.export"), pytest.raises(ValueError, match="ComplexPackedModule"):
        ONNXExporter().export(_ToyRecon(), tmp_path / "m.onnx", input_sample=_kspace())


# ---- export packages required (skipped, never xfailed, when absent) -------------------------


def _export_and_run(model: nn.Module, contract: ExportIOContract, k: torch.Tensor, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    wrapped = ComplexPackedModule(model.eval(), contract)
    wrapped(_pack(k))  # the Q5 wrapper runs first: export wraps any failure in TorchExportError
    path = ONNXExporter(opset_version=17).export(
        wrapped, tmp_path / "m.onnx", input_sample=_pack(k), dynamo=True
    )
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    (res,) = sess.run(None, {sess.get_inputs()[0].name: _pack(k).numpy()})
    return unpack(torch.from_numpy(res), contract)[0]


def test_exported_graph_equals_pytorch(tmp_path) -> None:
    model, k = _ToyRecon(), _kspace()
    out = _export_and_run(model, _CONTRACT, k, tmp_path)
    torch.testing.assert_close(out, model.eval()(k), rtol=1e-4, atol=1e-5)


def test_fft_round_trip_through_the_exported_graph(tmp_path) -> None:
    x = _kspace()[:, :1]
    out = _export_and_run(_RoundTrip(), _ROUNDTRIP, x, tmp_path)
    torch.testing.assert_close(out, x, rtol=0, atol=1e-5)


def test_export_extra_is_installed_when_required() -> None:
    if os.environ.get("SPECTRAMR_REQUIRE_EXPORT_EXTRA") != "1":
        pytest.skip("SPECTRAMR_REQUIRE_EXPORT_EXTRA is not 1")
    missing = [
        name
        for name, have in (
            ("onnx", _optional.HAVE_ONNX),
            ("onnxscript", _optional.HAVE_ONNXSCRIPT),
            ("onnxruntime", _optional.HAVE_ORT),
        )
        if not have
    ]
    assert not missing, f"export extra required but missing: {missing}"


def test_fft_round_trip_exports_to_dft_and_matches_torch_without_onnxruntime(tmp_path) -> None:
    pytest.importorskip("onnxscript")
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator

    x = _kspace()[:, :1]
    wrapped = ComplexPackedModule(_RoundTrip().eval(), _ROUNDTRIP)
    path = ONNXExporter(opset_version=17).export(
        wrapped, tmp_path / "rt.onnx", input_sample=_pack(x), dynamo=True
    )
    model = onnx.load(path.as_posix())
    assert "DFT" in {n.op_type for n in model.graph.node}
    (res,) = ReferenceEvaluator(model).run(None, {model.graph.input[0].name: _pack(x).numpy()})
    torch.testing.assert_close(unpack(torch.from_numpy(res), _ROUNDTRIP)[0], x, rtol=0, atol=1e-5)


def test_packing_rejects_an_unsupported_complex_dtype_and_a_bad_pack() -> None:
    bad = ExportIOContract(inputs=(TensorSpec("x", "complex128", (1,)),), outputs=())
    with pytest.raises(ValueError, match="only complex64"):
        ComplexPackedModule(nn.Identity(), bad)(torch.zeros(1, 2))
    with pytest.raises(ValueError, match="last dim 2"):
        ComplexPackedModule(nn.Identity(), _ROUNDTRIP)(torch.zeros(1, 1, 4, 4, 3))
