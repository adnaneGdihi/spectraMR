import torch

from spectramr.pipelines.training.validation.rng_fork import validation_rng_fork
from spectramr.pipelines.training.validation.run import _run_validation


def test_draws_inside_the_fork_leave_the_training_stream_untouched() -> None:
    torch.manual_seed(7)
    state = torch.get_rng_state()
    with validation_rng_fork(torch.device("cpu")):
        torch.rand(5)
    assert torch.equal(torch.get_rng_state(), state)


def test_run_validation_restores_the_stream(monkeypatch) -> None:
    from spectramr.pipelines.training.validation import run

    monkeypatch.setattr(run, "_run_validation_pass", lambda *a, **k: (torch.rand(2), {})[1])
    torch.manual_seed(1)
    state = torch.get_rng_state()
    _run_validation(type("P", (), {"device": "cpu"})())
    assert torch.equal(torch.get_rng_state(), state)
