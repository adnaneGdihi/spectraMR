"""``domain.services.services`` holds the one protocol an implementation satisfies."""

from __future__ import annotations

import inspect

import spectramr.domain.services as domain_services
from spectramr.domain.services import services
from spectramr.infrastructure.services.co_registration_service import CoRegistrationService


def _protocol_methods(protocol: type) -> set[str]:
    return {
        name
        for name, member in vars(protocol).items()
        if inspect.isfunction(member) and not name.startswith("_")
    }


def test_the_module_holds_only_the_co_registration_protocol():
    protocols = {
        name
        for name, obj in vars(services).items()
        if inspect.isclass(obj) and obj.__module__ == services.__name__
    }
    assert protocols == {"ICoRegistrationService"}


def test_the_infrastructure_service_implements_every_protocol_method():
    required = _protocol_methods(services.ICoRegistrationService)
    assert required == {"register_images", "apply_transform", "multi_modal_registration"}
    for name in required:
        assert callable(getattr(CoRegistrationService, name, None)), name


def test_the_package_exports_only_the_brain_extraction_service():
    assert domain_services.__all__ == ["BrainExtractionService"]
