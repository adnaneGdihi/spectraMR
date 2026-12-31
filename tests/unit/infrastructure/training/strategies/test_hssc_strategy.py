"""HSSC grades an image prediction against the image-domain target on the production path."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.engine.step import compute_step_losses
from spectramr.infrastructure.training.strategies.hssc_strategy import HSSCStrategy


def _interleave(z: torch.Tensor) -> torch.Tensor:
    out = torch.empty(z.shape[0], 2 * z.shape[1], *z.shape[2:])
    out[:, 0::2], out[:, 1::2] = z.real, z.imag
    return out


def _strategy() -> HSSCStrategy:
    s = object.__new__(HSSCStrategy)
    s.loop_state = LoopState()
    s.env = SimpleNamespace(generator=lambda x: x, losses={})
    s.config = SimpleNamespace()
    s._target_needs_image_ifft = True  # loader serves svd k-space (needs_ifft_for_visualization)
    s.loss_computer = SimpleNamespace(
        compute=lambda pred, target, **k: SimpleNamespace(
            total=torch.nn.functional.mse_loss(pred, target), components={}
        )
    )
    return s


def _loader_batch(coils: int = 2, size: int = 8):
    """The loader's layout: real-interleaved k-space target, image input after preparation."""
    real = torch.randn(2, coils, size, size)
    img = torch.complex(real, torch.zeros_like(real))
    k = fft2c(img)
    mask = torch.ones(2, 1, size, size)
    batch = BatchAdapter.from_dict({"input": _interleave(k), "target": _interleave(k), "mask": mask})
    return _interleave(img), batch


@pytest.mark.parametrize("coils", [1, 2])
def test_k_space_target_is_graded_as_an_image_with_interleaved_pairing(coils: int) -> None:
    input_img, batch = _loader_batch(coils)
    out = _strategy()._compute_losses_impl(input_img, batch.target, 0, batch=batch)
    assert out["g_total_loss"] < 1e-9


def test_a_wrong_image_prediction_is_not_masked_by_the_k_space_target() -> None:
    input_img, batch = _loader_batch()
    out = _strategy()._compute_losses_impl(input_img + 1.0, batch.target, 0, batch=batch)
    assert out["g_total_loss"] > 1e-3


def test_an_odd_channel_real_input_raises() -> None:
    x = torch.randn(1, 3, 8, 8)
    batch = {"mask": torch.ones(1, 1, 8, 8)}
    with pytest.raises(ValueError, match="real, imag"):
        _strategy()._compute_losses_impl(x, x, 0, batch=batch)


def test_validation_scores_the_projected_dc_output_against_the_image_target() -> None:
    input_img, batch = _loader_batch()
    s = _strategy()
    seen: dict[str, torch.Tensor] = {}
    s.device = "cpu"
    s._validation_computer = SimpleNamespace(get_metric_names=lambda: ["psnr"])
    s._validation_chained_pair = lambda i, t: (i, t)
    s._score_validation_output = lambda out, tgt: seen.update(out=out, tgt=tgt) or {"val_psnr": 0.0}
    s.config = SimpleNamespace(model=SimpleNamespace(model_domain="image", input_type="image"))
    s.env.generator = torch.nn.Identity()
    s.env.generator.train = lambda: None
    s.env.generator.eval = lambda: None
    s.validation_step(input_img, batch.target, batch_data=batch)
    assert torch.allclose(seen["tgt"], input_img, atol=1e-5)
    assert torch.allclose(seen["out"], input_img, atol=1e-5)


def test_validation_without_a_mask_raises() -> None:
    input_img, batch = _loader_batch()
    s = _strategy()
    s.config = SimpleNamespace()
    s._validation_computer = SimpleNamespace(get_metric_names=lambda: ["psnr"])
    with pytest.raises(ValueError, match="sampling mask"):
        s.validation_step(input_img, batch.target, batch_data=None)


def _declared(enabled: bool) -> SimpleNamespace:
    dc = SimpleNamespace(enabled=enabled, method="hard")
    return SimpleNamespace(physics=SimpleNamespace(data_consistency=dc), model=None)


def test_dc_follows_the_declaration_and_needs_no_mask_when_off() -> None:
    input_img, _ = _loader_batch()
    s = _strategy()
    s.config = _declared(False)
    shifted = input_img.clone()
    shifted[:, 0::2] += 1.0  # real part only: the Hermitian projection keeps it
    s.env.generator = lambda x: shifted
    out = s._reconstruct(input_img, {"input": input_img})
    assert torch.allclose(out, shifted, atol=1e-4)
    s.config = _declared(True)
    with pytest.raises(ValueError, match="sampling mask"):
        s._reconstruct(input_img, {"input": input_img})


def test_dc_clamps_to_the_batch_measured_kspace_on_the_mask() -> None:
    input_img, batch = _loader_batch(coils=1)
    s = _strategy()
    s.env.generator = lambda x: torch.zeros_like(x)
    measured = fft2c(torch.complex(input_img[:, 0::2], input_img[:, 1::2])) * 2.0
    raw = {"input": input_img, "target": input_img, "mask": batch.mask, "measured_kspace": measured}
    out = s._reconstruct(input_img, BatchAdapter.from_dict(raw))
    assert torch.allclose(out, 2.0 * input_img, atol=1e-4)


def test_the_step_runs_through_the_engine() -> None:
    assert HSSCStrategy._compute_losses_impl is compute_step_losses
