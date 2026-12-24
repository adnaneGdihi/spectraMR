"""Record which ``spectramr_io`` tensor ops a production call runs, and on which device."""

from __future__ import annotations


def spy_ops(monkeypatch) -> list[tuple[str, str]]:
    """Wrap ``spectramr_io.dispatch.op``; the returned list fills with ``(op, device type)``."""
    from spectramr_io import dispatch

    seen: list[tuple[str, str]] = []
    real = dispatch.op

    def spy(name, *tensors, **kw):
        device = tensors[0].device if tensors else kw["device"]
        seen.append((name, str(device).split(":")[0]))
        return real(name, *tensors, **kw)

    monkeypatch.setattr(dispatch, "op", spy)
    return seen
