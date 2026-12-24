"""Refuse a ``pre_model`` chain that inverse-transforms an input the shared step already converted.

``_prepare_model_input`` applies ``ifft2c`` to a k-space input of an image-domain model before the
declared chain runs. A chain that then starts from k-space applies a second inverse FFT, and
``ifft2c`` twice is a flipped k-space, not an image.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.adapters.registry import get_adapter_capabilities
from spectramr.data.plane_spec.coil_plan import coil_plan_of
from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace


def pre_model_consumes_kspace(config: Any) -> bool:
    """Whether the first enabled ``adapters.pre_model`` step that declares a domain reads k-space."""
    import spectramr.data.adapters  # noqa: F401  (registers the adapters)

    for step in getattr(getattr(config, "adapters", None), "pre_model", None) or []:
        caps = get_adapter_capabilities(step.name) if getattr(step, "enabled", True) else None
        domain = caps.bridges_from.get("domain") if caps is not None else None
        if domain is not None:
            return domain == "kspace"
    return False


def _second_inverse_message(source: str) -> str:
    """The refusal, naming why the shared step converts this input."""
    return (
        f"the shared input step converts this arm's k-space input to an image ({source}), and "
        "adapters.pre_model then starts from k-space, so the network would see ifft2c applied "
        "twice: a flipped k-space. Serve the coils as Re/Im pairs with model.input_type: image "
        "(physics.coil_processing.output {domain: kspace, channels: real_interleaved}), or "
        "remove the k-space step from adapters.pre_model."
    )


def refuse_second_inverse(config: Any, source: str) -> None:
    """Raise when the shared step is about to convert an input the chain converts again."""
    if pre_model_consumes_kspace(config):
        raise ValueError(_second_inverse_message(source))


def declared_second_inverse(config: Any, strategy_cls: type) -> str | None:
    """The refusal message when the config alone shows two inverse FFTs, else ``None``.

    The shared step converts complex coils always, and Re/Im pairs under ``input_type: kspace``.
    """
    if not getattr(strategy_cls, "prepares_model_input", True):
        return None
    if not (pre_model_consumes_kspace(config) and loader_serves_kspace(config)):
        return None
    model = config.model
    if str(getattr(model, "model_domain", None) or "image").lower() != "image":
        return None
    if str(getattr(model, "input_type", None) or "image").lower() == "kspace":
        return _second_inverse_message("model.input_type: kspace")
    plan = coil_plan_of(config.data, getattr(config, "physics", None))
    if plan is not None and plan.axes[3] == "complex":
        return _second_inverse_message("the loader serves complex coils")
    return None


__all__ = [
    "declared_second_inverse",
    "pre_model_consumes_kspace",
    "refuse_second_inverse",
]
