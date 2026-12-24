"""Shen et al. on the cohort's line masks, through the authors' unmodified ``KspaceDiffusion``.

The checks are the source review's (``check_line_mask.py``): the forward process ends at
the measurement, its intermediate masks are nested line masks, the sampler starting at T
reproduces the measurement and recovers the truth under an oracle, and skipping the
network on inert steps changes nothing but the call count. The authors' ``Unet`` is
replaced by stubs; ``.cuda()`` is the identity so the sampler runs on CPU.
"""

from __future__ import annotations

import inspect
import sys

import pytest
import torch
from spectramr_baselines.shen2024 import _SHEN_DIR, Shen2024Baseline

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from tests.unit.plugins.baselines._upstream_deps import needs_fastmri

pytestmark = pytest.mark.skipif(
    not (_SHEN_DIR / "diffusion" / "kspace_diffusion.py").exists(),
    reason="Shen 2024 vendored upstream absent",
)

_SIZE, _T = 32, 40


class _Stub(torch.nn.Module):
    """``identity``, ``oracle`` (returns ``truth``) or ``shrink`` (nonlinear, t-dependent)."""

    def __init__(self, mode: str = "identity", truth: torch.Tensor | None = None) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.mode, self.truth = mode, truth

    def forward(self, x, t):
        if self.mode == "oracle":
            return self.truth.expand_as(x).clone()
        if self.mode == "shrink":
            gain = 0.5 + 0.3 * torch.cos(t.float().view(-1, 1, 1, 1) * 0.37)
            return torch.tanh(x) * gain + 0.1 * x.roll(1, -1)
        return x


def _lines(*kept: int, seed: int = 0) -> torch.Tensor:
    """Nested ``[len(kept), 1, H, W]`` phase-encode line masks, centre lines first."""
    g = torch.Generator().manual_seed(seed)
    centre = sorted(range(_SIZE), key=lambda i: abs(i - _SIZE // 2))[: min(kept)]
    rank = centre + [i for i in torch.randperm(_SIZE, generator=g).tolist() if i not in centre]
    masks = torch.zeros(len(kept), 1, _SIZE, _SIZE)
    for row, k in enumerate(kept):
        masks[row, ..., rank[:k]] = 1.0
    return masks


@pytest.fixture
def adapter(monkeypatch) -> Shen2024Baseline:
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    built = Shen2024Baseline(
        image_size=_SIZE, timesteps=_T, base_channels=8, dim_mults=(1, 2), validation_seed=3
    )
    monkeypatch.setattr(built, "sample", built._reverse)
    return built


def _image(seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 2, _SIZE, _SIZE, generator=g)


def _k(x: torch.Tensor) -> torch.Tensor:
    return fft2c(torch.complex(x[:, :1], x[:, 1:]))


def _zero_filled(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    z = ifft2c(_k(x) * m)
    return torch.cat([z.real, z.imag], dim=1)


@needs_fastmri
@pytest.mark.parametrize("kept", [16, 4, 2])
def test_the_forward_process_runs_from_the_image_to_the_measurement(adapter, kept) -> None:
    process = adapter._process()
    kmod = sys.modules[type(process).__module__]
    m = _lines(kept)
    x = _image()
    k = torch.view_as_real(_k(x)).contiguous()
    fold = m[:, :, :1, :]
    seqs = kmod.mask_sequence_sample(fold)

    def at(t: int) -> torch.Tensor:
        return torch.full((1,), t, dtype=torch.long)

    img0, _ = process.q_sample(k, seqs, m, fold, at(0))
    img_t, _ = process.q_sample(k, seqs, m, fold, at(_T))
    clean = torch.complex(x[:, :1], x[:, 1:])
    assert float((torch.view_as_complex(img0.contiguous()) - clean).abs().max()) < 1e-5
    zf = ifft2c(_k(x) * m)
    assert float((torch.view_as_complex(img_t.contiguous()) - zf).abs().max()) < 1e-6
    ones = torch.ones_like(k)
    masks = [process.q_sample(ones, seqs, m, fold, at(t))[1][0, 0, :, :, 0] for t in range(_T + 1)]
    assert all(bool((mt == mt[:1]).all()) for mt in masks), "intermediate masks are lines"
    assert all(bool((mt >= m[0, 0]).all()) for mt in masks), "every rung keeps the measurement"
    assert all(bool((masks[t] >= masks[t + 1]).all()) for t in range(_T)), "monotone"


@needs_fastmri
@pytest.mark.parametrize("kept", [16, 4, 2])
def test_an_oracle_network_returns_the_truth(adapter, kept) -> None:
    x = _image()
    m = _lines(kept)
    scale = 1.0 / torch.complex(*_zero_filled(x, m).unbind(1)).abs().max()
    adapter._denoiser.network = _Stub("oracle", truth=x * scale)
    out = adapter.validation_sample(x, x, mask=m, acceleration=_SIZE / kept, slice_keys=["s:0"])
    assert float((out - x).abs().max()) < 1e-5 * float(x.abs().max())


@needs_fastmri
def test_an_identity_network_returns_the_zero_filled_image(adapter) -> None:
    adapter._denoiser.network = _Stub("identity")
    x = _image()
    m = _lines(4)
    out = adapter.validation_sample(x, x, mask=m, acceleration=8, slice_keys=["s:0"])
    torch.testing.assert_close(out, _zero_filled(x, m), atol=1e-5, rtol=0)
    assert float(((_k(out) - _k(x)) * m).abs().max()) < 1e-5 * float(_k(x).abs().max())


@needs_fastmri
def test_a_complex_object_keeps_its_imaginary_part(adapter) -> None:
    adapter._denoiser.network = _Stub("identity")
    z = torch.complex(torch.randn(1, 1, _SIZE, _SIZE), torch.randn(1, 1, _SIZE, _SIZE))
    out = adapter.validation_sample(z, z, mask=_lines(16), acceleration=2, slice_keys=["s:0"])
    assert torch.is_complex(out)
    assert float(out.imag.abs().max()) > 0.1


@needs_fastmri
def test_the_cell_order_is_seeded_per_run_level_and_slice(adapter) -> None:
    adapter._denoiser.network = _Stub("shrink")
    x = _image()
    m = _lines(4)
    state = torch.random.get_rng_state()
    first = adapter.validation_sample(x, x, mask=m, acceleration=8, slice_keys=["s:0"])
    assert torch.equal(state, torch.random.get_rng_state()), "the training RNG was touched"
    assert torch.equal(
        first, adapter.validation_sample(x, x, mask=m, acceleration=8, slice_keys=["s:0"])
    )
    adapter.validation_seed = 4
    assert not torch.equal(
        first, adapter.validation_sample(x, x, mask=m, acceleration=8, slice_keys=["s:0"])
    )


@needs_fastmri
def test_a_slice_is_reconstructed_alike_whatever_its_batch(adapter) -> None:
    """The cell order is keyed on the slice's identity, not on its position in the batch."""
    adapter._denoiser.network = _Stub("shrink")
    a, b = _image(1), _image(2)
    m = _lines(4)
    alone = adapter.validation_sample(a, a, mask=m, acceleration=8, slice_keys=["file:3"])
    pair = torch.cat([b, a])
    paired = adapter.validation_sample(
        pair, pair, mask=m.expand(2, 1, -1, -1), acceleration=8, slice_keys=["file:4", "file:3"]
    )
    assert torch.equal(alone, paired[1:])
    other = adapter.validation_sample(a, a, mask=m, acceleration=8, slice_keys=["file:5"])
    assert not torch.equal(alone, other)


def test_the_inert_step_skip_refuses_more_than_one_slice(adapter) -> None:
    adapter._denoiser.network = _Stub("identity")
    adapter._denoiser.reveal_step = 0.5
    with pytest.raises(ValueError, match="one slice per call; got a batch of 2"):
        adapter._denoiser(torch.randn(2, 2, _SIZE, _SIZE), torch.full((2,), 3))
    adapter._denoiser.reveal_step = None
    assert adapter._denoiser(torch.randn(2, 2, _SIZE, _SIZE), torch.full((2,), 3)).shape[0] == 2


@needs_fastmri
@pytest.mark.parametrize("kept", [16, 4, 2])
def test_skipping_inert_steps_matches_the_unmodified_sampler(adapter, kept) -> None:
    """Parity against the authors' ``sample`` with every step evaluated, and the call count."""
    adapter._denoiser.network = _Stub("shrink")
    process = adapter._process()
    x = _image()
    m = _lines(kept)
    fold = m[:, :, :1, :]
    k = torch.view_as_real(_k(x) * m).contiguous()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        _, _, full = process.sample(k, m, fold, _T)
    full_calls, adapter._denoiser.calls = adapter._denoiser.calls, 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        skipped = adapter._reverse(k, m, fold)
    hidden = _SIZE - kept
    revealing = len({int(torch.tensor(t) * (hidden / _T)) for t in range(_T + 1)}) - 1
    assert full_calls == _T
    assert adapter._denoiser.calls == revealing < _T
    assert float((full - skipped).abs().max()) < 1e-5


@needs_fastmri
def test_a_mixed_rate_training_batch_has_a_finite_loss_and_gradient(adapter) -> None:
    x = torch.randn(3, 2, _SIZE, _SIZE)
    loss = adapter.training_loss(x, mask=_lines(16, 4, 2))
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in adapter.upstream.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_a_non_line_mask_is_refused(adapter) -> None:
    point = torch.zeros(1, 1, _SIZE, _SIZE)
    point[..., ::2, ::2] = 1
    x = _image()
    with pytest.raises(ValueError, match="line masks"):
        adapter.validation_sample(x, x, mask=point, acceleration=4, slice_keys=["s:0"])


def test_the_private_mask_path_is_gone(adapter) -> None:
    with pytest.raises(ValueError, match="no private mask"):
        adapter.training_loss(_image())
    source = inspect.getsource(sys.modules[Shen2024Baseline.__module__])
    assert "RandomMaskGaussian" not in source
    assert not hasattr(adapter, "_masks")


def test_train_accelerations_are_read_validated_and_stamped() -> None:
    with pytest.raises(ValueError, match="train_accelerations"):
        Shen2024Baseline(
            image_size=_SIZE, base_channels=8, dim_mults=(1, 2), train_accelerations=[]
        )
    adapter = Shen2024Baseline(
        image_size=_SIZE, base_channels=8, dim_mults=(1, 2), train_accelerations=[2, 8]
    )
    assert adapter.training_accelerations() == (2, 8)
    assert adapter.provenance()["train_accelerations"] == "[2, 8]"
