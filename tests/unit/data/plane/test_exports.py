"""The plane exports every name ``data/volumes`` had and conforms to the frozen torchio API."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from tests.unit.data.plane._cases import plane
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")

ROOT = Path(__file__).resolve().parents[4]


def test_exports_every_volumes_name():
    assert set(volumes.__all__) <= set(plane.__all__)
    assert all(hasattr(plane, name) for name in plane.__all__)


def test_conforms_to_the_frozen_torchio_manifest():
    from tests.contracts.torchio_api import conftest as cfg
    from tests.contracts.torchio_api.test_api_conformance import REQUIRED_MEMBERS, check_conformance

    manifest = json.loads(
        (ROOT / "tests/contracts/torchio_api/torchio_api_manifest.json").read_text()
    )
    assert check_conformance(plane, manifest, cfg.PHASE, cfg.CURRENT_PHASE, REQUIRED_MEMBERS) == []


def test_namespaces_hold_the_torchio_submodule_names():
    assert set(volumes.transforms.__all__) <= set(vars(plane.transforms))
    assert set(volumes.data.__all__) <= set(vars(plane.data))


def test_a_missing_extension_raises_at_import(monkeypatch):
    from spectramr.core import native_extension
    from spectramr.data.plane import _native

    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match="spectramr_io"):
        importlib.reload(_native)
    monkeypatch.undo()
    importlib.reload(_native)
