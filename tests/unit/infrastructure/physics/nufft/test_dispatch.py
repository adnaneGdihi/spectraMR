"""``data.nufft_backend`` end to end: the schema, the dispatch, and the ``nufft`` registry operator."""

from __future__ import annotations

import math
import typing

import pytest
import torch
from pydantic import ValidationError

from tests.utils.tkbn_oracle import tkbn_adjoint, tkbn_forward

pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")

from spectramr.config.schemas.data.root_fields_core import _DataCoreFields
from spectramr.infrastructure.physics.implementations.nufft_operator import NUFFTOperator
from spectramr.infrastructure.physics.integration import create_physics_operator
from spectramr.infrastructure.physics.nufft import dispatch
from spectramr.infrastructure.physics.nufft_ops import nufft2, nufft2_adjoint

HW = (16, 12)
M = 200
TKBN_TOL = 2e-3  # of the peak: torchkbnufft's own error against the exact sum is up to 1.2e-3


def _traj(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return ((torch.rand(2, M, generator=g) * 2 - 1) * math.pi).to(torch.float32)


def _cplx(*shape: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.to(torch.complex128), b.to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


def test_the_schema_admits_exactly_the_dispatch_names() -> None:
    field = _DataCoreFields.model_fields["nufft_backend"]
    assert set(typing.get_args(field.annotation)) == set(dispatch.backend_names())
    assert field.default == dispatch.DEFAULT == "native"


def test_an_unknown_backend_fails_at_load() -> None:
    with pytest.raises(ValidationError, match="nufft_backend"):
        _DataCoreFields.model_validate({"nufft_backend": "cufinufft"})


def test_an_unknown_backend_fails_in_the_dispatch_and_the_operator() -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        dispatch.adjoint("cufinufft", _cplx(1, 1, M), _traj(), HW)
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        NUFFTOperator(_traj(), im_size=HW, backend="cufinufft")
    with pytest.raises(RuntimeError, match="nufft_backend must be one of"):
        create_physics_operator("nufft", traj=_traj(), im_size=HW, backend="cufinufft")


def test_cuda_on_cpu_data_raises_instead_of_moving_it() -> None:
    with pytest.raises(NotImplementedError, match="no cpu back end"):
        dispatch.adjoint("cuda", _cplx(1, 1, M), _traj(), HW)


def test_native_dispatch_is_the_owner_after_narrowing() -> None:
    y, k = _cplx(2, 3, M), _traj()
    got = dispatch.adjoint("native", y.to(torch.complex128), k.double(), HW)
    assert torch.equal(got, nufft2_adjoint(y, k, HW, norm="none"))
    x = _cplx(2, 3, *HW)
    assert torch.equal(dispatch.forward("native", x, k), nufft2(x, k, norm="none"))


def test_the_registry_operator_routes_through_the_owner() -> None:
    k, x, y = _traj(), _cplx(2, 1, *HW), _cplx(2, 1, M)
    op = create_physics_operator("nufft", traj=k, im_size=HW, backend="native")
    assert isinstance(op, NUFFTOperator) and not hasattr(op, "nufft_obj")
    assert torch.equal(op.forward(x), nufft2(x, k, norm="none"))
    assert torch.equal(op.adjoint(y), nufft2_adjoint(y, k, HW, norm="none"))


@pytest.mark.differential
def test_native_agrees_with_torchkbnufft() -> None:
    y, k = _cplx(1, 2, M), _traj()
    assert _rel(dispatch.adjoint("native", y, k, HW), tkbn_adjoint(y, k, HW)) < TKBN_TOL


@pytest.mark.parametrize("backend", ["native"])
def test_an_unknown_norm_raises(backend: str) -> None:
    with pytest.raises(ValueError, match="norm must be"):
        dispatch.forward(backend, _cplx(1, 1, *HW), _traj(), norm="backward")
    with pytest.raises(ValueError, match="norm must be"):
        dispatch.adjoint(backend, _cplx(1, 1, M), _traj(), HW, norm="forward")


@pytest.mark.differential
def test_ortho_scale_is_the_owners_not_torchkbnuffts() -> None:
    # The named m4_operator drift: torchkbnufft's ortho is 1/sqrt(4HW), the owner's 1/sqrt(HW).
    x, y, k = _cplx(1, 1, *HW), _cplx(1, 1, M), _traj()
    ref_f, ref_a = tkbn_forward(x, k, "ortho"), tkbn_adjoint(y, k, HW, "ortho")
    assert _rel(dispatch.forward("native", x, k, norm="ortho"), 2 * ref_f) < TKBN_TOL
    assert _rel(dispatch.adjoint("native", y, k, HW, norm="ortho"), 2 * ref_a) < TKBN_TOL


def test_the_retired_table_hook_drops_only_the_named_objects() -> None:
    hook = dispatch.drop_retired_tables("nufft", "adj")
    state = {"m.nufft.table_0": 1, "m.adj.im_size": 2, "m.nufftx.w": 3, "m.w": 4, "nufft.t": 5}
    hook(state, "m.", {}, True, [], [], [])
    assert set(state) == {"m.nufftx.w", "m.w", "nufft.t"}


def test_the_retired_name_is_refused() -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        dispatch.check("torchkbnufft")
    with pytest.raises(ValidationError, match="nufft_backend"):
        _DataCoreFields.model_validate({"nufft_backend": "torchkbnufft"})


def test_describe_names_the_declared_and_applied_backend() -> None:
    assert dispatch.describe("native") == {"declared": "native", "backend": "native"}
    assert dispatch.describe("native", torch.device("cpu")) == {"declared": "native", "backend": "native"}
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        dispatch.describe("auto")


def test_native_on_a_cuda_tensor_resolves_to_the_cuda_backend() -> None:
    assert dispatch._resolve("native", torch.device("cuda")) == "cuda"
    assert dispatch._resolve("native", torch.device("cpu")) == "native"
    assert dispatch._resolve("cuda", torch.device("cuda")) == "cuda"
    assert dispatch._resolve("native", torch.device("mps")) == "native"


def test_prefix_dcf_is_zero_past_each_length_and_normalised_per_row() -> None:
    g = torch.Generator().manual_seed(0)
    k = ((torch.rand(2, 300, generator=g) * 2 - 1) * math.pi).to(torch.float32)
    kept = torch.tensor([300, 120, 7])
    w = dispatch.prefix_dcf("native", k, (16, 16), kept, iterations=10)
    assert w.shape == (3, 300) and w.dtype == torch.float32
    for t, n in enumerate(kept.tolist()):
        assert not bool(w[t, n:].any()) and abs(float(w[t, :n].mean()) - 1.0) < 1e-5
    raw = dispatch.prefix_dcf("native", k, (16, 16), kept, iterations=10, normalise=False)
    assert float(raw[0].mean()) != pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    ("lengths", "match"),
    [
        (torch.tensor([0, 5]), "must lie in"),
        (torch.tensor([301]), "must lie in"),
        (torch.tensor([5.0]), "1-D integer"),
        (torch.tensor([[5]]), "1-D integer"),
    ],
)
def test_prefix_dcf_refuses_a_bad_length(lengths, match) -> None:
    with pytest.raises(ValueError, match=match):
        dispatch.prefix_dcf("native", torch.zeros(2, 300), (16, 16), lengths)


def test_prefix_dcf_on_a_device_with_no_back_end_is_not_moved_to_the_host() -> None:
    with pytest.raises(NotImplementedError, match="no meta back end"):
        dispatch.prefix_dcf("native", torch.zeros(2, 30, device="meta"), (16, 16), torch.tensor([5]))
