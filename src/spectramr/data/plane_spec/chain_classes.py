"""The classes a transform-chain walk and the dataset instantiator construct: :data:`PLANE`.

``stock`` is the namespace of the stock (torchio-API) operations, ``twin(name)`` the project class
of that name and ``dataset(name)`` the dataset class of that name. Nothing is imported at module
import, so the planner (``spectramr.data.chain``) imports this without the native extension.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["PLANE"]


#: Where a plane class is looked up, in order.
_PLANE_MODULES = ("spectramr.data.plane.project", "spectramr.data.plane")


class _Plane:
    """The plane classes (``spectramr.data.plane``), looked up by class name."""

    @property
    def stock(self) -> Any:
        return importlib.import_module("spectramr.data.plane")

    def twin(self, name: str) -> type:
        """The plane class named ``name``; ``PlaneRefused`` when there is none."""
        return _named("stage", name, _PLANE_MODULES)

    def dataset(self, name: str) -> type:
        """The plane dataset named ``name``; ``PlaneRefused`` when there is none."""
        return _named("dataset", name, ("spectramr.data.plane.datasets",))

    def __repr__(self) -> str:
        return "PLANE"


PLANE = _Plane()


def _named(area: str, name: str, modules: tuple[str, ...]) -> type:
    for module in modules:
        found = getattr(importlib.import_module(module), name, None)
        if isinstance(found, type):
            return found
    from spectramr.data.plane_spec.errors import PlaneRefused

    raise PlaneRefused(area, name, None, f"no plane class named {name!r} in {modules}")
