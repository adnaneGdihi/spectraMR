"""``build_data_iter``: a mid-epoch resume builds its iterator without drawing from the restored RNG."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.pipelines.training.loop import device_feed
from spectramr.pipelines.training.loop.prepare_run import build_data_iter

LEN = 8


def _ctx(start_iteration: int, depth: int = 0) -> SimpleNamespace:
    loader = DataLoader(TensorDataset(torch.arange(LEN, dtype=torch.float32)), batch_size=1)
    return SimpleNamespace(
        config=SimpleNamespace(
            data=SimpleNamespace(loader=SimpleNamespace(device_prefetch=depth)),
            validation=SimpleNamespace(loader=SimpleNamespace(device_prefetch=0)),
        ),
        pipeline=SimpleNamespace(device=torch.device("cuda" if depth else "cpu")),
        is_sanity_check=False,
        logging_service=None,
        start_iteration=start_iteration,
        train_loader=loader,
        train_loader_len=LEN,
    )


def _state_after_one_base_seed_draw(state: torch.Tensor) -> torch.Tensor:
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        torch.empty((), dtype=torch.int64).random_()
        return torch.get_rng_state()


@pytest.mark.parametrize("start_iteration", [3, LEN + 5])
def test_a_mid_epoch_resume_leaves_the_restored_stream_untouched(start_iteration) -> None:
    ctx = _ctx(start_iteration)
    torch.manual_seed(123)
    restored = torch.get_rng_state()
    build_data_iter(ctx)
    assert torch.equal(torch.get_rng_state(), restored)
    assert ctx.data_epoch == start_iteration // LEN


@pytest.mark.parametrize("start_iteration", [0, LEN, 2 * LEN])
def test_a_fresh_run_or_an_epoch_boundary_resume_still_draws_the_base_seed(start_iteration) -> None:
    """Unchanged behaviour: the uninterrupted run draws it here too (at step k+1 on a boundary)."""
    ctx = _ctx(start_iteration)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    build_data_iter(ctx)
    assert torch.equal(torch.get_rng_state(), _state_after_one_base_seed_draw(before))


class _EagerPrefetcher:
    """Pulls ``depth`` batches at construction, as an open prefetch window would."""

    def __init__(self, batches, device, depth, host_keys, stream=None):
        self.items = [next(batches) for _ in range(depth)]
        self.batches = batches

    def __iter__(self):
        yield from self.items
        yield from self.batches


@pytest.mark.parametrize("start_iteration", [3, LEN + 5])
def test_the_feed_is_built_inside_the_fork_so_resume_leaves_the_stream_untouched(
    monkeypatch, start_iteration
) -> None:
    ext = SimpleNamespace(DevicePrefetcher=_EagerPrefetcher, to_device=lambda batch, *_: batch)
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: ext)
    monkeypatch.setattr(CudaBackend, "new_stream", lambda self, device: object())
    plain = _ctx(start_iteration)
    build_data_iter(plain)
    ctx = _ctx(start_iteration, depth=2)
    torch.manual_seed(123)
    restored = torch.get_rng_state()
    build_data_iter(ctx)
    assert torch.equal(torch.get_rng_state(), restored)
    # The prefetched feed serves exactly the batches the plain iterator would.
    assert [b[0] for b in ctx.data_iter] == [b[0] for b in plain.data_iter]
