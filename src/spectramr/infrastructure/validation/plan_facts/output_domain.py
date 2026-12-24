"""The output-domain fact: what the generator emits, and every fact the decision reads.

Read through the functions the run calls: ``model.target_domain`` as the config holds it,
``registered_output_domain`` over the populated model registry, the two legacy model
tables, ``physics.kspace.enable_kspace_recon``, ``loader_serves_kspace`` and
``declared_coil_mode``, decided by ``resolve_output_domain``. The proven model
(``dispatch/output_domain``) decides from the same facts; the production decision is kept
beside them so the differential test can bind the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["OutputDomainFact", "output_domain_fact", "registration_of"]


@dataclass(frozen=True)
class OutputDomainFact:
    """One arm's output-domain facts and the decision on them.

    ``target`` is ``model.target_domain`` as held (``None`` when undeclared).
    ``registration`` is ``"image"`` or ``"kspace"`` when the model registers that one
    domain, ``"ambiguous"`` when its registration names no single domain (a tuple, or
    another domain), ``"absent"`` otherwise. ``loss_domain`` is
    ``losses.policy.output_domain``, which the decision must not read. ``domain`` and
    ``tier`` are ``resolve_output_domain``'s answer; ``refusal`` is its message when it
    raises ``ConfigurationError``.
    """

    target: Any
    registration: str
    listed_kspace: bool
    listed_image: bool
    kspace_recon: bool
    loader_serves_kspace: bool
    image_coil_mode: bool
    loss_domain: Any
    domain: str | None
    tier: int | None
    refusal: str | None = None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "domain_inference.registered_output_domain",
        "domain_inference.KNOWN_KSPACE_OUTPUT_MODELS",
        "domain_inference.KNOWN_IMAGE_OUTPUT_MODELS",
        "domain_inference.loader_serves_kspace",
        "domain_inference.declared_coil_mode",
        "domain_inference.resolve_output_domain",
    )

    @property
    def declared(self) -> bool | None:
        """Whether a declaration decided (tiers 1-2), as ``OutputDomainDecision.declared``."""
        from spectramr.infrastructure.training.utils.domain_inference import OutputDomainDecision

        if self.domain is None or self.tier is None:
            return None
        return OutputDomainDecision(self.domain, self.tier).declared  # type: ignore[arg-type]


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def registration_of(model_type: str) -> str:
    """The model's registration as the decision sees it; see :class:`OutputDomainFact`."""
    from spectramr.infrastructure.training.utils.domain_inference import registered_output_domain
    from spectramr.models.registry import MODEL_REGISTRY

    registered = registered_output_domain(model_type) if model_type else None
    if registered is not None:
        return registered
    entry = MODEL_REGISTRY.get(model_type) if model_type else None
    caps = entry.get("capabilities") if entry else None
    return "absent" if getattr(caps, "output_domain", None) is None else "ambiguous"


def output_domain_fact(settings: Any) -> OutputDomainFact:
    """The fact for any arm; a refusal or an unreadable fact is recorded, never raised."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.utils import domain_inference as di

    model = getattr(settings, "model", None)
    model_type = str(getattr(model, "model_type", "") or "").lower()
    kspace_cfg = getattr(getattr(settings, "physics", None), "kspace", None)
    policy = getattr(getattr(settings, "losses", None), "policy", None)
    errors: dict[str, str] = {}

    def read(name: str, fn: Any, default: Any) -> Any:
        try:
            return fn()
        except Exception as exc:  # observe-only: the run raises it itself
            errors[name] = _error(exc)
            return default

    domain = tier = refusal = None
    try:
        decision = di.resolve_output_domain(settings)
        domain, tier = decision.domain, decision.tier
    except ConfigurationError as exc:
        refusal = str(exc)
    except Exception as exc:  # observe-only, as above
        errors["output_domain"] = _error(exc)
    return OutputDomainFact(
        target=getattr(model, "target_domain", None),
        registration=read("registration", lambda: registration_of(model_type), "absent"),
        listed_kspace=model_type in di.KNOWN_KSPACE_OUTPUT_MODELS,
        listed_image=model_type in di.KNOWN_IMAGE_OUTPUT_MODELS,
        kspace_recon=bool(getattr(kspace_cfg, "enable_kspace_recon", False)),
        loader_serves_kspace=read("loader", lambda: di.loader_serves_kspace(settings), False),
        image_coil_mode=read(
            "coil_mode",
            lambda: di.declared_coil_mode(settings) in di.IMAGE_DOMAIN_COIL_MODES,
            False,
        ),
        loss_domain=getattr(policy, "output_domain", None),
        domain=domain,
        tier=tier,
        refusal=refusal,
        errors=tuple(sorted(errors.items())),
    )
