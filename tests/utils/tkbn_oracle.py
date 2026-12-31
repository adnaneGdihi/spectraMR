"""The one place the tests reach torchkbnufft: the transition oracle the native NUFFT is compared with."""

from unittest import mock

import pytest
import torch

_REASON = (
    "torchkbnufft is not importable here; the tests that compare with it as the oracle need it"
)


def _is_known_torchscript_break(err: RuntimeError) -> bool:
    """torchkbnufft fails at TorchScript compile in some torch builds; that, and only that, is skippable."""
    text = str(err)
    return "torch.jit" in text or "_script_impl" in text


def _import_tkbn():
    """The module, or None when absent or broken in the one known way; any other failure propagates."""
    try:
        # It compiles itself on import, and the index_select torch_geometric installs does not compile.
        own = torch._C._VariableFunctions.index_select
        with mock.patch.object(torch, "index_select", own):
            import torchkbnufft
    except ImportError:
        return None
    except RuntimeError as err:
        if _is_known_torchscript_break(err):
            return None
        raise
    return torchkbnufft


def require_tkbn():
    """The torchkbnufft module, or a skip when it is absent or hits the known TorchScript incompatibility."""
    module = _import_tkbn()
    if module is None:
        pytest.skip(_REASON, allow_module_level=True)
    return module


def have_tkbn() -> bool:
    """Whether the oracle imports, for skipif markers."""
    return _import_tkbn() is not None


def needs_tkbn(obj):
    """Mark a test or class as differential and skip it where torchkbnufft is unavailable."""
    return pytest.mark.differential(pytest.mark.skipif(not have_tkbn(), reason=_REASON)(obj))


class _LazyTkbn:
    """Resolves torchkbnufft on first attribute access, so only the tests that use it skip."""

    def __getattr__(self, name):
        return getattr(require_tkbn(), name)


tkbn = _LazyTkbn()


def tkbn_forward(image, traj, norm=None):
    """``KbNufft`` samples of ``image`` at ``traj``; the reference the native forward is checked against."""
    return require_tkbn().KbNufft(im_size=tuple(image.shape[-2:]))(image, traj, norm=norm)


def tkbn_adjoint(kspace, traj, im_size, norm=None):
    """``KbNufftAdjoint`` image of ``kspace``; the reference the native adjoint is checked against."""
    return require_tkbn().KbNufftAdjoint(im_size=tuple(im_size))(kspace, traj, norm=norm)


def tkbn_dcf(traj, im_size, iterations=10):
    """Pipe density compensation ``(M,)``, complex as torchkbnufft returns it."""
    mod = require_tkbn()
    return mod.calc_density_compensation_function(
        ktraj=traj, im_size=tuple(im_size), num_iterations=iterations
    ).reshape(-1)


ORACLE = "torchkbnufft"


@pytest.fixture
def tkbn_backend(monkeypatch):
    """Let the dispatch accept ``"torchkbnufft"`` as a test-local reference backend (retired from src/).

    The reference is torchkbnufft's own ``KbNufft``/``KbNufftAdjoint``/DCF, so a test can run a module
    with ``nufft_backend="torchkbnufft"`` and compare it with the native one.
    """
    from functools import cache

    from spectramr.infrastructure.physics.nufft import dispatch

    mod = require_tkbn()
    real_fwd, real_adj, real_dcf, real_names = (
        dispatch.forward, dispatch.adjoint, dispatch.dcf, dispatch.backend_names,
    )  # fmt: skip

    @cache
    def _op(adjoint, hw, device):
        cls = mod.KbNufftAdjoint if adjoint else mod.KbNufft
        return cls(im_size=hw, device=device)

    def _norm(norm):
        if norm not in ("none", "ortho"):
            raise ValueError(f"norm must be 'none' or 'ortho', got {norm!r}")
        return None if norm == "none" else "ortho"

    def forward(backend, image, traj, *, norm="none"):
        if backend != ORACLE:
            return real_fwd(backend, image, traj, norm=norm)
        hw = (image.shape[-2], image.shape[-1])
        return _op(False, hw, image.device)(image, traj, norm=_norm(norm))

    def adjoint(backend, kspace, traj, im_size, *, norm="none"):
        if backend != ORACLE:
            return real_adj(backend, kspace, traj, im_size, norm=norm)
        hw = (int(im_size[0]), int(im_size[1]))
        return _op(True, hw, kspace.device)(kspace, traj, norm=_norm(norm))

    def dcf(backend, traj, im_size, *, iterations=10):
        if backend != ORACLE:
            return real_dcf(backend, traj, im_size, iterations=iterations)
        return tkbn_dcf(traj, im_size, iterations)

    monkeypatch.setattr(dispatch, "backend_names", lambda: (ORACLE, *real_names()))
    monkeypatch.setattr(dispatch, "forward", forward)
    monkeypatch.setattr(dispatch, "adjoint", adjoint)
    monkeypatch.setattr(dispatch, "dcf", dcf)
    monkeypatch.setattr(dispatch, "TRANSITION", ORACLE, raising=False)
    yield ORACLE
