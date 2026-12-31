"""The data layer reaches the frozen loader only once it has been bound."""

import pytest

from spectramr.core import frozen_weights_port as port


def test_the_loader_is_refused_until_bound(monkeypatch):
    monkeypatch.setattr(port, "_LOADER", [])
    with pytest.raises(RuntimeError):
        port.frozen_loader()
    port.bind_frozen_loader(len)
    assert port.frozen_loader() is len
