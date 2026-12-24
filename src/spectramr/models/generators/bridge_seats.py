"""The seats the Fourier bridge opens on the k-space its backbone reads, or the refusal.

A seat is one change of units before the backbone: noise units, the network's ``log1p`` or
the entry ``ifft2c``. The generator computes the plan once at construction
(``network_seat_plan``) and hands it to ``FourierBridgeNetwork``, whose ``forward`` opens
the seats in plan order and closes them in reverse, before DC; it reads no seat knob of
its own. This module owns the decision and every refusal; its proven model is
``verification/bend/construct/network_seat``.
"""

from __future__ import annotations

from dataclasses import dataclass

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.noise_unit_encoding import (
    COMPRESSING_UNITS,
    NETWORK_KSPACE_UNITS,
    SIGMA_SOURCES,
)

__all__ = [
    "COMPRESSING_UNIT_BACKBONES",
    "SEAT_IMAGE",
    "SEAT_LOG1P",
    "BackboneSeatFacts",
    "SeatRefusedError",
    "bridge_seat_plan",
    "needs_noise_sigma",
    "noise_seat",
]

#: Seat names beside the ``network_kspace_units`` values: a log1p plane, an image.
SEAT_LOG1P = "log1p"
SEAT_IMAGE = "image_ifft"

#: Backbones that read the bridge input only as features, so a bent modulus is legal. The
#: transformer trunks (dit/uvit/diffit/kspace_former/hat) are absent: their CrossDomainLift
#: ifft2c's the k-space input, which is no image once the modulus is compressed.
COMPRESSING_UNIT_BACKBONES = frozenset({"complex_unet", "kspace_ar", "kspace_masked"})


@dataclass(frozen=True)
class BackboneSeatFacts:
    """What the seat decision reads about ``backbone_type``, each from its production owner."""

    name: str
    unet: bool
    solver: bool
    reads_raw: bool
    score_prior: bool
    kspace_features: bool
    log_compress_host: bool


#: Each refusal's message, formatted with the declaration; the keys are the proven model's rules.
_MESSAGES = {
    "LogcBackbone": "network_log_compress compresses the k-space the backbone reads and expands "
    "what it writes, which exists only for backbone_type: complex_unet under force_pure_kspace: "
    "true (got backbone_type={name!r}, force_pure_kspace={pure}). Remove the key.",
    "UnknownUnits": "{u} is unknown. Valid: {valid}.",
    "BentNotPure": "{u} bends the k-space modulus, which only a backbone running in k-space can "
    "read; set force_pure_kspace: true or use 'noise'.",
    "NoSigma": "{u} divides by the per-sample noise std, which only "
    "physics.data_consistency.noise_sigma_source in {sources} supplies (got {source!r}).",
    "TwoOwners": "{u} and network_log_compress both own the k-space the backbone reads; declare one.",
    "LoaderLog": "{u} needs linear k-space; the arm compresses it with "
    "data.processing.enable_log_scaling. Set it false.",
    "NoBridge": "{u} on backbone_type='unet' with force_pure_kspace: PureKSpaceUNet is built "
    "without the bridge that encodes. Use complex_unet.",
    "Solver": "{u} on backbone_type={name!r}: it is a solver.",
    "RawReader": "{u} on backbone_type={name!r}: the backbone reads the measured k-space in raw "
    "units beside its encoded input.",
    "ScorePrior": "{u} on backbone_type={name!r}: its score network trains by DSM outside the "
    "bridge, in the loader's units, and would sample in others.",
    "BentBackbone": "{u} on backbone_type={name!r}: a compressed modulus is legal only on "
    "backbones that read their input as features, {features}. Use 'noise', or add the backbone "
    "after checking it runs no physics on its input.",
    "LogcLoader": "network_log_compress needs linear k-space (data.processing.enable_log_scaling: "
    "false) and force_pure_kspace: true; got kspace_log_scaled=True, force_pure_kspace={pure}.",
}


class SeatRefusedError(ConfigurationError):
    """The declaration admits no seat plan; ``rules`` and ``defects`` align, in report order."""

    def __init__(self, rules: list[str], **context: object) -> None:
        self.rules = tuple(rules)
        self.defects = tuple(_MESSAGES[r].format(**context) for r in rules)
        super().__init__(" ".join(self.defects))


def _rules(
    units: str, pure: bool, log_compress: bool, loader_log: bool, sigma: bool, b: BackboneSeatFacts
) -> list[str]:
    """Every rule the declaration breaks, in report order; empty when it admits a plan."""
    out = ["LogcBackbone"] if log_compress and not (pure and b.log_compress_host) else []
    if not isinstance(units, str) or units not in NETWORK_KSPACE_UNITS:
        out.append("UnknownUnits")
    elif units != "none":
        bent = units in COMPRESSING_UNITS
        own = [
            r
            for r, broken in (
                ("BentNotPure", bent and not pure),
                ("NoSigma", not sigma),
                ("TwoOwners", log_compress),
                ("LoaderLog", loader_log),
            )
            if broken
        ]
        # Only the first backbone that reads k-space beside the seat is reported.
        beside = (
            ("NoBridge", b.unet and pure),
            ("Solver", b.solver),
            ("RawReader", b.reads_raw),
            ("ScorePrior", b.score_prior),
            ("BentBackbone", bent and not b.kspace_features),
        )
        out += own or [r for r, broken in beside if broken][:1]
    if log_compress and loader_log:
        out.append("LogcLoader")
    return out


def bridge_seat_plan(
    units: str,
    pure: bool,
    log_compress: bool,
    loader_log: bool,
    sigma_supplied: bool,
    backbone: BackboneSeatFacts,
    *,
    sigma_source: str,
) -> tuple[str, ...]:
    """The seats ``forward`` opens, outermost first; raises :class:`SeatRefusedError` otherwise.

    ``sigma_source`` only names the declared source in a refusal; ``sigma_supplied`` decides.
    """
    rules = _rules(units, pure, log_compress, loader_log, sigma_supplied, backbone)
    if rules:
        raise SeatRefusedError(
            rules,
            u=f"network_kspace_units={units!r}",
            name=backbone.name,
            pure=pure,
            source=sigma_source,
            valid=sorted(NETWORK_KSPACE_UNITS),
            sources=sorted(SIGMA_SOURCES),
            features=sorted(COMPRESSING_UNIT_BACKBONES),
        )
    inner = SEAT_LOG1P if log_compress else None
    seats = (units if units != "none" else None, SEAT_IMAGE if not pure else inner)
    return tuple(s for s in seats if s is not None)


def noise_seat(plan: tuple[str, ...]) -> str:
    """The plan's noise-unit seat (a ``network_kspace_units`` value), or ``none``."""
    return next((s for s in plan if s not in (SEAT_IMAGE, SEAT_LOG1P)), "none")


def needs_noise_sigma(plan: tuple[str, ...]) -> bool:
    """Whether the plan opens a noise-unit seat, which divides by the per-sample sigma."""
    return noise_seat(plan) != "none"
