"""Lets a test that registers its own probe transform have ``PLANE`` build it."""

from __future__ import annotations

from spectramr.data.plane_spec.chain_classes import PLANE


def serve_probes(monkeypatch, *probes: type) -> None:
    """``PLANE.twin`` builds each of ``probes`` as itself; every other name as before."""
    real = PLANE.twin
    table = {cls.__name__: cls for cls in probes}
    monkeypatch.setitem(PLANE.__dict__, "twin", lambda name: table.get(name) or real(name))
