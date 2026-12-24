"""Run a validation pass off the training RNG stream."""

import contextlib

import torch

from spectramr.core.device_backend import backend_for


def validation_rng_fork(device) -> contextlib.AbstractContextManager:
    """Fork the torch RNG: whatever validation draws, the training stream is restored on exit.

    Only the CPU state and the state of the device in use are copied (a few KB, no kernel), and
    the device state only for a backend whose generators a checkpoint carries.
    """
    if device is None:
        return torch.random.fork_rng(devices=[])
    dev = torch.device(device)
    backend = backend_for(dev)
    if backend.rng_state_key is None:
        return torch.random.fork_rng(devices=[])
    return torch.random.fork_rng(devices=[dev], device_type=backend.device_type)
