"""Submit-time protocol checks of a campaign (SPEC-LIFECYCLE-001 F4).

``protocol_admission.refuse_protocol_violations`` calls it once per submit, beside the other
refusals. Cost: host-side, once per submit, no I/O.
"""

from spectramr.config.schemas.campaign import CampaignConfigSchema

__all__ = [
    "LPFTProtocolError",
    "refuse_lpft_without_plain_baseline",
]


class LPFTProtocolError(ValueError):
    """An LP-FT pair without the plain fine-tune baseline it must be compared against."""


def refuse_lpft_without_plain_baseline(campaign: CampaignConfigSchema) -> None:
    """Refuse every declared ``lpft`` pair that is not an LP arm, a fine-tune of it and a plain baseline.

    SPEC-LIFECYCLE-001 F4. The pair is the arm's ``lpft`` block, never the stage-group names. The
    fine-tune arm must take its checkpoint from ``lp_arm``; ``plain_baseline_arm`` must be a
    ``role: baseline`` arm that takes the same checkpoint as ``lp_arm`` and is not the pair itself.
    Host-side, once per submit; not measured.

    Raises:
        LPFTProtocolError: A named arm is absent, or a rule above is broken.
    """
    arms = {e.name: e for e in campaign.enabled_experiments}
    for ft in (a for a in arms.values() if a.lpft is not None):
        pair = ft.lpft
        for field, name in (("lp_arm", pair.lp_arm), ("plain_baseline_arm", pair.plain_baseline_arm)):
            if name not in arms:
                raise LPFTProtocolError(
                    f"{ft.name!r}: lpft.{field} {name!r} is not an enabled arm; available: {sorted(arms)}"
                )
        lp, plain = arms[pair.lp_arm], arms[pair.plain_baseline_arm]
        ref = ft.checkpoint_from
        if ref is None or ref.experiment != lp.name:
            raise LPFTProtocolError(f"{ft.name!r} must take checkpoint_from the LP arm {lp.name!r}")
        if plain.role != "baseline" or plain.name in (ft.name, lp.name):
            raise LPFTProtocolError(
                f"{ft.name!r}: lpft.plain_baseline_arm {plain.name!r} must be a role: baseline arm "
                f"other than the pair"
            )
        source = lp.checkpoint_from
        if plain.checkpoint_from is None or source is None or (
            (plain.checkpoint_from.stage, plain.checkpoint_from.experiment)
            != (source.stage, source.experiment)
        ):
            raise LPFTProtocolError(
                f"{ft.name!r}: plain baseline {plain.name!r} must fine-tune the same checkpoint "
                f"({source and source.experiment!r}) as the LP arm {lp.name!r}"
            )
