"""The core view of registered dataset_type names is a reference to DATASET_REGISTRY, not a copy."""

from __future__ import annotations

import pytest

from spectramr.core import dataset_type_names as names


@pytest.fixture
def isolated_source(monkeypatch):
    monkeypatch.setattr(names, "_source", None)


def test_unbound_view_is_empty(isolated_source):
    assert names.registered_dataset_types() == frozenset()


def test_bound_view_follows_later_registrations(isolated_source):
    registry: dict[str, object] = {}
    names.bind_dataset_type_source(registry)
    registry["late_plugin_dataset"] = object()
    assert names.registered_dataset_types() == {"late_plugin_dataset"}


def test_data_registry_binds_itself():
    from spectramr.data.builders.dataset_routes import DATASET_REGISTRY, register_dataset

    register_dataset("_probe_port_name", lambda c, t=None, v=None: (None, None), indexed=False)
    try:
        assert "_probe_port_name" in names.registered_dataset_types()
    finally:
        DATASET_REGISTRY.pop("_probe_port_name", None)
