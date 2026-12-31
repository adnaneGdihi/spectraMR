"""What a scan would be refused for at run time, found by the run's own functions (DECLARE, T1).

``data.scan_import`` values go through the resolvers ``spectramr infer`` calls for a raw file, and the
protocols of ``data.scanner_twin`` are written by the library, so no rule is restated here.
Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.data.scan_import.settings import refused_settings
from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["scan_import_settled", "twin_protocols_playable"]

_CATEGORY = "scan_preflight"


@register_witness(
    "scan_import_settled",
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=("scan_preflight.scan_import",),
    severity=Severity.ERROR,
    description="data.scan_import agrees with what the arm declares about its k-space",
    fix_hint="Correct the data.scan_import key, or the declaration it contradicts.",
)
def scan_import_settled(subject: WitnessSubject) -> WitnessVerdict:
    """Error naming each value that inference on a raw file would refuse."""
    refused = refused_settings(subject.settings)
    return declared_readout_verdict(
        "scan_import_settled",
        category=_CATEGORY,
        defect="; ".join(f"{key}: {why}" for key, why in refused) or None,
        message="data.scan_import contradicts nothing the arm declares",
        yaml_keys=[key for key, _ in refused],
        class_ids=("scan_preflight.scan_import",),
    )


@register_witness(
    "twin_protocols_playable",
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=("scan_preflight.twin_protocols",),
    severity=Severity.ERROR,
    description="The library can write the sequence of every data.scanner_twin protocol",
    fix_hint="Change the time, angle or readout that the message of the library names.",
)
def twin_protocols_playable(subject: WitnessSubject) -> WitnessVerdict:
    """Error with the library's reason for each protocol it refuses; INFO pass for another dataset."""
    data, found = subject.settings.data, []
    if data.dataset_type == "scanner_twin":
        from spectramr.data.plane.datasets._scanner_twin_preflight import unplayable_protocols

        found = unplayable_protocols(data)
    return declared_readout_verdict(
        "twin_protocols_playable",
        category=_CATEGORY,
        defect="; ".join(f"data.scanner_twin.{why}" for why in found) or None,
        message="every declared protocol can be played",
        yaml_keys=("data.scanner_twin.protocols",),
        class_ids=("scan_preflight.twin_protocols",),
    )
