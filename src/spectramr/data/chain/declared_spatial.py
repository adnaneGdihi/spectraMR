"""What a declared ``register_to_reference`` or ``brain_extraction`` refuses (``DECLARED_CHECKS``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from spectramr.data.signal_domain import is_complex_kspace_input

__all__ = ["check_needs_image", "holds_complex_kspace"]


def holds_complex_kspace(config: Any) -> bool:
    """Whether the ``input`` of this chain is k-space rather than an image."""
    plan = config.coil_plan
    return is_complex_kspace_input(
        config.dataset_type,
        plan.mode,
        coil_combine_pending=plan.combine_after_mask,
        declared_output=config.output_domain,
    )


def check_needs_image(name: str) -> Callable[[Mapping[str, Any], Any], None]:
    """The check of a step that reads anatomy: k-space input is refused."""

    def check(kwargs: Mapping[str, Any], config: Any) -> None:
        if holds_complex_kspace(config):
            raise ValueError(f"{name} [complex_kspace_input]: it works on images, not k-space.")

    return check
