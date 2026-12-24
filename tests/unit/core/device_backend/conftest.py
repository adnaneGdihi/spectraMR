from __future__ import annotations

import pytest

from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend


@pytest.fixture
def fake_cuda():
    """Swap a two-device fake in for the CUDA backend, restoring the real one afterwards."""
    fake = FakeCudaBackend(device_count=2, current=1)
    previous = replace_backend(fake)
    yield fake
    replace_backend(previous)
