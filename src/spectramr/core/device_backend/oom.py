"""What an allocation failure looks like, per device."""

from __future__ import annotations

import torch

from spectramr.core.device_backend.registry import accelerator_backends, backend_for


def oom_exceptions(device: torch.device | str | None = None) -> tuple[type[BaseException], ...]:
    """The exception classes an out-of-memory raises, for ``except oom_exceptions(device):``.

    With a device: that device's backend. Without: every accelerator backend this process can
    use. Empty when there is nothing to catch (the host CPU), which makes the clause inert.
    """
    if device is not None:
        return backend_for(device).oom_exceptions()
    classes: list[type[BaseException]] = []
    for backend in accelerator_backends():
        classes.extend(backend.oom_exceptions())
    return tuple(dict.fromkeys(classes))
