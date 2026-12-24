"""Tripwires for the device resolvers that were deleted rather than kept in sync.

``core.compute_device`` is the one owner of which device a run uses. An orphan
``infrastructure/accelerator`` package and a second ``IDeviceService`` ABC each answered the same
question with their own ladder and no contract; both were deleted. These tests fail if either
returns, since nothing imports them and so no other check would notice.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_the_orphan_accelerator_package_stays_deleted() -> None:
    # A bytecode-only leftover directory (a checkout that kept __pycache__ after git removed
    # the sources) resolves as a source-less namespace package; that is not the package.
    spec = importlib.util.find_spec("spectramr.infrastructure.accelerator")
    assert spec is None or (
        spec.origin is None
        and not any(any(Path(p).rglob("*.py")) for p in spec.submodule_search_locations or [])
    )


def test_there_is_one_idevice_service_and_it_is_the_domain_interface() -> None:
    import spectramr.infrastructure.services as services
    from spectramr.domain.interfaces.service_interfaces import IDeviceManager, IDeviceService

    assert not hasattr(services, "IDeviceService")
    assert "IDeviceService" not in services.__all__
    assert IDeviceService is IDeviceManager
