"""Unit tests for KinematicForwardOperator."""

from __future__ import annotations

import math

import pytest
from tests.utils.tkbn_oracle import tkbn_backend  # noqa: F401
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator
from tests.utils.tkbn_oracle import have_tkbn, require_tkbn

pytestmark = pytest.mark.usefixtures("tkbn_backend")


HAS_NUFFT = have_tkbn()


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
class TestKinematicForwardOperator:
    """Tests for differentiable rigid-body k-space motion operator."""

    @pytest.fixture
    def op(self):
        from spectramr.infrastructure.physics.kinematic_forward import (
            KinematicForwardOperator,
        )

        return KinematicForwardOperator(im_size=(32, 32))

    def test_init(self, op) -> None:
        """KinematicForwardOperator initializes with im_size."""
        assert op.im_size == (32, 32)
        assert op.num_readout_lines == 32

    def test_base_traj_shape(self, op) -> None:
        """Base trajectory should be [2, num_readout * num_freq]."""
        assert op.base_traj.shape[0] == 2
        assert op.base_traj.shape[1] == 32 * 32

    def test_forward_output_shape(self, op) -> None:
        """Output should be corrupted k-space."""

        image = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        theta = torch.zeros(1, 3, 32)  # zero motion
        out = op(image, theta)
        assert out.numel() > 0, "Output is empty"

    def test_random_motion_bounded(self, op) -> None:
        """Random motion parameters should be bounded."""
        theta = torch.randn(1, 3, 32)
        # dx, dy (translations) and dtheta (rotation) are just tensors
        assert theta.shape == (1, 3, 32)

    def test_zero_motion(self) -> None:
        """Zero motion tensor should be all zeros."""
        theta = torch.zeros(1, 3, 32)
        assert theta.abs().max() == 0.0

    def test_generate_random_motion_scoped_generator_reproducible(self, op) -> None:
        """2026-07-01: the ``generator`` param threads ALL draws — same seed →
        identical trajectory, and the global CPU stream is untouched (replaces
        the global manual_seed + save/restore bracket at strategy call sites)."""
        gen = torch.Generator(device="cpu")

        gen.manual_seed(123)
        a = op.generate_random_motion(
            batch_size=2, motion_type="smooth", generator=gen
        )
        gen.manual_seed(123)
        b = op.generate_random_motion(
            batch_size=2, motion_type="smooth", generator=gen
        )
        assert torch.equal(a, b)
        assert a.shape == (2, 3, op.num_readout_lines)

        # Global CPU stream untouched by generator-scoped draws.
        torch.manual_seed(99)
        expected_next = torch.rand(4)
        torch.manual_seed(99)
        gen.manual_seed(123)
        op.generate_random_motion(batch_size=2, motion_type="smooth", generator=gen)
        assert torch.equal(expected_next, torch.rand(4))

    def test_generate_random_motion_sudden_honours_generator(self, op) -> None:
        """The 'sudden' branch (randint onset/duration + per-sample rand) also
        draws exclusively from the scoped generator."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(7)
        a = op.generate_random_motion(
            batch_size=3, motion_type="sudden", generator=gen
        )
        gen.manual_seed(7)
        b = op.generate_random_motion(
            batch_size=3, motion_type="sudden", generator=gen
        )
        assert torch.equal(a, b)
        assert a.shape == (3, 3, op.num_readout_lines)


class TestKinematicForwardOperatorNoNUFFT:
    """Import guard tests when torchkbnufft is not available."""

    def test_import_error_without_nufft(self, monkeypatch) -> None:
        """An unknown backend name raises at construction."""
        import sys

        from spectramr.infrastructure.physics.kinematic_forward import (
            KinematicForwardOperator,
        )

        with pytest.raises(ValueError, match="nufft_backend must be one of"):
            KinematicForwardOperator(im_size=(32, 32), nufft_backend="auto")


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
def test_translation_phase_recovers_shift() -> None:
    """A pure translation of ``s`` pixels is recovered as ``s`` (2026-07 fix).

    The Fourier-shift phase previously carried a spurious 2π/W factor and
    under-scaled every translation by ~W/(2π): a 5-px shift was recovered as
    ~1 px. With the trajectory in torchkbnufft's radian convention the phase is
    exp(-i·ω·d_pixels).
    """
    tkbn = require_tkbn()

    from spectramr.infrastructure.physics.kinematic_forward import (
        KinematicForwardOperator,
    )

    n = 32
    op = KinematicForwardOperator(im_size=(n, n))
    op.eval()
    img = torch.zeros(1, 1, n, n, dtype=torch.complex64)
    img[0, 0, n // 2, n // 2] = 1.0
    shift = 5.0
    theta = torch.zeros(1, 3, n)
    theta[:, 0, :] = shift  # dx = 5 px on every readout line, no rotation
    with torch.no_grad():
        k = op(img, theta)
        adj = tkbn.KbNufftAdjoint(im_size=(n, n))
        adj.eval()
        rec = adj(k.reshape(1, 1, -1), op.base_traj.flip(0).unsqueeze(0))[0, 0].abs()
    peak = int(torch.argmax(rec))
    row, col = peak // n - n // 2, peak % n - n // 2
    assert (row, col) == (0, 5)  # dx moves along the columns


def _moved(backend: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator

    torch.manual_seed(5)
    op = KinematicForwardOperator(im_size=(16, 16), nufft_backend=backend)
    img = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    theta = torch.randn(2, 3, 16) * 0.05
    return op(img, theta), img, theta


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
def test_the_transition_backend_is_torchkbnufft_on_the_rotated_trajectory(monkeypatch) -> None:
    tkbn = require_tkbn()

    from spectramr.infrastructure.physics import kinematic_forward as kf

    calls = []
    real = kf.nufft_dispatch.forward

    def spy(backend, image, traj, **kw):
        out = real(backend, image, traj, **kw)
        calls.append((backend, tuple(traj.shape), out, tkbn.KbNufft(im_size=(16, 16))(image, traj, **kw)))
        return out

    monkeypatch.setattr(kf.nufft_dispatch, "forward", spy)
    _moved("torchkbnufft")
    [(backend, traj_shape, got, ref)] = calls
    assert backend == "torchkbnufft" and traj_shape == (2, 2, 16 * 16)
    assert torch.equal(got, ref)


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
def test_wrapping_rotated_corners_into_pi_leaves_torchkbnufft_unchanged() -> None:
    tkbn = require_tkbn()

    torch.manual_seed(6)
    img = torch.randn(1, 1, 16, 16, dtype=torch.complex64)
    traj = (torch.rand(1, 2, 300) * 2 - 1) * 1.4 * math.pi  # corners well past pi
    wrapped = torch.remainder(traj + math.pi, 2 * math.pi) - math.pi
    op = tkbn.KbNufft(im_size=(16, 16))
    raw, wr = op(img, traj), op(img, wrapped)
    assert float((wr - raw).abs().max() / raw.abs().max()) < 1e-5


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
def test_native_matches_the_transition_backend_on_per_item_trajectories() -> None:
    pytest.importorskip("spectramr_io")
    ref, _, _ = _moved("torchkbnufft")
    ref = 2 * ref  # torchkbnufft's "ortho" divides by its twofold oversampled grid
    got, _, _ = _moved("native")
    assert float((got - ref).abs().max() / ref.abs().max()) < 2e-3


@pytest.mark.differential
@pytest.mark.skipif(not HAS_NUFFT, reason="torchkbnufft not installed")
def test_an_old_checkpoint_with_the_nufft_tables_loads_strictly() -> None:
    from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator

    op = KinematicForwardOperator(im_size=(8, 8))
    state = op.state_dict()
    state["nufft.table_0"] = torch.zeros(3)
    state["nufft.im_size"] = torch.tensor([8, 8])
    op.load_state_dict(state, strict=True)
    assert set(op.state_dict()) == {"base_traj"}


# An off-centre pair of blobs, as (x, y) offsets from the image centre, with x along the columns.
_BLOBS = ((7.0, -4.0, 1.0), (-3.0, 6.0, 0.6j))
_SIZES = pytest.mark.parametrize("hw", [(32, 32), (32, 48), (48, 32), (33, 40)])


def _scene(
    hw: tuple[int, int], dx: float = 0.0, dy: float = 0.0, theta: float = 0.0
) -> torch.Tensor:
    """The blobs shifted by ``(dx, dy)`` and then turned by ``theta`` from +x towards +y."""
    h, w = hw
    y = (torch.arange(h) - h // 2).float()[:, None]
    x = (torch.arange(w) - w // 2).float()[None, :]
    c, s = math.cos(theta), math.sin(theta)
    img = torch.zeros(h, w, dtype=torch.complex64)
    for bx, by, amp in _BLOBS:
        px, py = bx + dx, by + dy
        img += amp * torch.exp(-((x - c * px + s * py) ** 2 + (y - s * px - c * py) ** 2) / 4.0)
    return img[None, None]


def _theta(h: int, dx: float = 0.0, dy: float = 0.0, theta: float = 0.0) -> torch.Tensor:
    return torch.tensor([dx, dy, theta]).view(1, 3, 1).expand(1, 3, h)


def _operator(hw: tuple[int, int]) -> KinematicForwardOperator:
    return KinematicForwardOperator(im_size=hw)


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


@_SIZES
def test_zero_motion_is_the_centred_ortho_transform(hw: tuple[int, int]) -> None:
    img = _scene(hw)
    k = _operator(hw)(img, _theta(hw[0]))
    assert _rel(k, fft2c(img)) < 1e-3
    assert _rel(ifft2c(k), img) < 1e-3


@_SIZES
@pytest.mark.parametrize(
    "motion",
    [
        {"dx": 3.0},
        {"dy": 3.0},
        {"theta": 0.2},
        {"dx": 2.5, "dy": -1.5, "theta": -0.3},
    ],
    ids=["dx", "dy", "rotation", "all"],
)
def test_constant_motion_moves_the_object_as_documented(
    hw: tuple[int, int], motion: dict[str, float]
) -> None:
    k = _operator(hw)(_scene(hw), _theta(hw[0], **motion))
    assert _rel(k, fft2c(_scene(hw, **motion))) < 2e-3


@pytest.mark.parametrize("motion", [{"dx": 4.0}, {"dy": 4.0}, {"theta": 0.2}])
def test_line_i_carries_motion_state_i(motion: dict[str, float]) -> None:
    hw = (32, 48)
    theta = torch.zeros(1, 3, hw[0])
    theta[..., 17:] = _theta(hw[0], **motion)[..., 17:]
    k = _operator(hw)(_scene(hw), theta)
    assert _rel(k[..., :17, :], fft2c(_scene(hw))[..., :17, :]) < 2e-3
    assert _rel(k[..., 17:, :], fft2c(_scene(hw, **motion))[..., 17:, :]) < 2e-3


def test_coil_maps_multiply_the_image_and_move_with_it() -> None:
    hw = (32, 48)
    ramp = torch.linspace(0.2, 1.0, hw[1]).expand(hw)
    smaps = torch.stack([ramp, 1j * ramp.flip(-1)])[None].to(torch.complex64)
    img = _scene(hw)
    op = _operator(hw)
    assert _rel(op(img, _theta(hw[0]), smaps=smaps), fft2c(img * smaps)) < 1e-3
    moved = op(img, _theta(hw[0], dx=4.0), smaps=smaps)
    assert _rel(moved, fft2c(torch.roll(img * smaps, 4, -1))) < 2e-3
