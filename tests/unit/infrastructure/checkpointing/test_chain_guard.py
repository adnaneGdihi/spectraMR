from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spectramr.data.plane.device_chain import DeviceChain
from spectramr.data.plane.device_placement import ChainPlacement
from spectramr.infrastructure.checkpointing.chain_guard import (
    ChainDeviceMismatchError,
    chain_device,
    check_chain_device,
)

_PATH = Path("run/ckpt.pt")


def _pipeline(on: str) -> SimpleNamespace:
    placed = ChainPlacement("cuda", (), ("RandomFlip",))
    chain = DeviceChain(None, None, None, torch.device("cuda"), placed) if on == "cuda" else None
    return SimpleNamespace(data_loaders={"train": SimpleNamespace(device_chain=chain)})


def test_the_device_is_the_train_loaders():
    assert chain_device(_pipeline("cuda")) == "cuda"
    assert chain_device(_pipeline("cpu")) == "cpu"
    assert chain_device(SimpleNamespace()) == "cpu"


@pytest.mark.parametrize("meta", [{}, {"chain_device": "cpu"}])
def test_a_host_checkpoint_resumes_on_the_host_and_not_on_a_device_chain(meta):
    check_chain_device(meta, _pipeline("cpu"), _PATH)
    with pytest.raises(ChainDeviceMismatchError, match=r"ckpt\.pt.*cpu.*cuda"):
        check_chain_device(meta, _pipeline("cuda"), _PATH)


def test_a_device_checkpoint_is_refused_on_the_host_and_validate_only_warns(caplog):
    meta = {"chain_device": "cuda"}
    check_chain_device(meta, _pipeline("cuda"), _PATH)
    with pytest.raises(ChainDeviceMismatchError):
        check_chain_device(meta, _pipeline("cpu"), _PATH)
    with caplog.at_level("WARNING"):
        check_chain_device(meta, _pipeline("cpu"), _PATH, validate_only=True)
    assert len(caplog.records) == 1


@pytest.mark.parametrize(("then", "now"), [("cpu", "cuda"), ("cuda", "cpu"), ("xpu", "cpu")])
def test_the_refusal_says_how_to_go_on(then, now):
    with pytest.raises(ChainDeviceMismatchError) as refusal:
        check_chain_device({"chain_device": then}, _pipeline(now), _PATH)
    text = str(refusal.value)
    assert f"run.device: {then}" in text and "--validate-only" in text
    assert f"To have them on {now}, start a new run" in text


def test_a_patch_queue_goes_back_to_the_cpu_its_checkpoint_ran_on():
    """The first run may have left the device for want of memory; its resume must not stop."""
    left = []
    pipeline = _pipeline("cuda")
    pipeline.data_loaders["train"].dataset = SimpleNamespace(
        device_visits=SimpleNamespace(leave_device=left.append)
    )
    check_chain_device({"chain_device": "cpu"}, pipeline, _PATH)
    assert len(left) == 1 and "ckpt.pt" in left[0]
    with pytest.raises(ChainDeviceMismatchError):
        check_chain_device({"chain_device": "xpu"}, pipeline, _PATH)


def test_a_chain_that_left_the_device_is_recorded_as_the_cpus():
    pipeline = _pipeline("cuda")
    pipeline.data_loaders["train"].device_chain.leave_device("no room")
    assert chain_device(pipeline) == "cpu"
