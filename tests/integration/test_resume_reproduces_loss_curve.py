"""I4: N steps and N/2 + resume + N/2 trace the same loss curve and end at the same weights.

Tiny CPU run (dummy model, 8 synthetic 16x16 samples, batch 1, ``device: cpu`` as dictated by the
test). Measured on 2026-11-28: the resumed steps are bit-identical to the uninterrupted ones, so
the tolerance below is slack against a future BLAS change, not a licence to drift. Green today.
The dummy model has no dropout or per-step noise: this covers optimizer, scheduler, loader
position and weights, not a stochastic strategy's RNG stream.
"""

import pytest
import torch
from safetensors.torch import load_file

from tests.fixtures.tiny_cpu_run import run_tiny, step_losses

pytestmark = pytest.mark.integration

N = 6
RTOL = 1e-6
ATOL = 1e-8


def test_a_resumed_run_reproduces_the_uninterrupted_loss_curve(tmp_path) -> None:
    full, split = tmp_path / "full", tmp_path / "split"
    run_tiny(full, iterations=N)
    run_tiny(split, iterations=N // 2)
    assert set(step_losses(split)) == set(range(1, N // 2 + 1))
    run_tiny(split, iterations=N, resume=True)

    expected, got = step_losses(full), step_losses(split)
    assert sorted(got) == sorted(expected) == list(range(1, N + 1)), (
        "resume repeated or skipped a step"
    )
    for step in range(1, N + 1):
        assert got[step] == pytest.approx(expected[step], rel=RTOL, abs=ATOL), f"step {step}"
    assert len(set(expected.values())) > 3, "a constant curve would make the comparison vacuous"


def _final_state(run_dir):
    return load_file(str(run_dir / f"checkpoints/step_{N:08d}.safetensors"))


def _pair(tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    run_tiny(full, iterations=N)
    run_tiny(split, iterations=N // 2)
    run_tiny(split, iterations=N, resume=True)
    return _final_state(full), _final_state(split)


def test_a_resumed_run_ends_at_the_uninterrupted_weights_and_optimizer_state(tmp_path) -> None:
    a, b = _pair(tmp_path)
    assert a.keys() == b.keys()
    keys = [k for k in a if ":models." in k or ":optim." in k]
    assert len(keys) >= 8
    for key in keys:
        assert a[key].allclose(b[key], rtol=RTOL, atol=ATOL), key


def test_a_resumed_run_ends_with_the_uninterrupted_torch_rng_state(tmp_path) -> None:
    """The first leg validates at step N/2 and the uninterrupted run does not; validation is forked
    off the training stream, so the step-N saves still carry the same torch RNG state.
    """
    a, b = _pair(tmp_path)
    key = next(k for k in a if k.endswith("rng.torch"))
    assert (a[key] == b[key]).all()


def test_a_stochastic_step_reproduces_its_draws_after_a_mid_epoch_resume(
    tmp_path, monkeypatch
) -> None:
    """Plant: every loss draws ``torch.randn``. Validation is forked off the stream here, so
    this isolates the resume path from the leg-boundary validation the plant above trips on.
    """
    from spectramr.models.losses.computers.base import BaseLossComputer
    from spectramr.pipelines.training.loop import execute

    stack, validate = BaseLossComputer._stack_components, execute.run_validation_event

    def noisy(self, *a, **k):
        return stack(self, *a, **k) + 1e-3 * torch.randn(())

    def isolated(*a, **k):
        with torch.random.fork_rng(devices=[]):
            return validate(*a, **k)

    monkeypatch.setattr(BaseLossComputer, "_stack_components", noisy)
    monkeypatch.setattr(execute, "run_validation_event", isolated)
    a, b = _pair(tmp_path)  # N // 2 = 3 is mid-epoch: the fixture's queue serves 56 batches
    assert step_losses(tmp_path / "full") == step_losses(tmp_path / "split")
    key = next(k for k in a if k.endswith("rng.torch"))
    assert torch.equal(a[key], b[key])
