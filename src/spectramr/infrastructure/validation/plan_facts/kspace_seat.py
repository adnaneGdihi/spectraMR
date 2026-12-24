"""The network-seat fact: what ``bridge_seat_plan`` decides for a k-space cold-diffusion arm."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = ["SeatFact", "seat_fact"]


@dataclass(frozen=True)
class SeatFact:
    """The seat decision's inputs, as the generator reads them, and the plan it returned.

    ``seats`` is ``None`` when the plan refused (``refusal`` holds the rules), and
    ``error`` says why no input could be read; the run raises the same thing itself.
    """

    units: Any = None
    pure: bool = False
    log_compress: bool = False
    loader_log: bool = False
    sigma_supplied: bool = False
    backbone: tuple[bool, ...] = ()
    seats: tuple[str, ...] | None = None
    refusal: tuple[str, ...] = ()
    error: str | None = None
    sources: tuple[str, ...] = (
        "generator_kwargs.resolve_generator_kwargs",
        "kspace_cold_diffusion_generator.network_seat_inputs",
        "bridge_seats.bridge_seat_plan",
    )


def seat_fact(settings: Any) -> SeatFact | None:
    """The seat fact; ``None`` for an arm that builds no k-space cold-diffusion generator."""
    from spectramr.config.schemas.model import is_kspace_cold_diffusion

    model_type = getattr(getattr(settings, "model", None), "model_type", None)
    if not is_kspace_cold_diffusion(model_type):
        return None
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.models.generators.bridge_seats import SeatRefusedError, bridge_seat_plan
    from spectramr.models.generators.kspace_cold_diffusion_generator import network_seat_inputs
    from spectramr.models.registry import get_model_class

    # Observe-only: whatever an owner raises is recorded, the build raises it itself.
    try:
        kw = resolve_generator_kwargs(settings, model_cls=get_model_class(model_type))
        inputs = network_seat_inputs(kw)
    except Exception as exc:
        return SeatFact(error=f"{type(exc).__name__}: {exc}")
    b = inputs["backbone"]
    fact = SeatFact(
        units=inputs["units"],
        pure=inputs["pure"],
        log_compress=inputs["log_compress"],
        loader_log=inputs["loader_log"],
        sigma_supplied=inputs["sigma_supplied"],
        backbone=(
            b.unet,
            b.solver,
            b.reads_raw,
            b.score_prior,
            b.kspace_features,
            b.log_compress_host,
        ),
    )
    try:
        seats = bridge_seat_plan(**inputs)
    except SeatRefusedError as exc:
        return replace(fact, refusal=exc.rules)
    return replace(fact, seats=seats)
