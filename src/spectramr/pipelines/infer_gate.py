"""Load the predict-time OOD gate after the weights and the parity check (SPEC-LIFECYCLE-001 U9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import nn

from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.infrastructure.builders.directors.infer_split import declared_input_sampling
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
from spectramr.infrastructure.calibration.ood_gate_runtime import OODGateRuntime
from spectramr.infrastructure.calibration.ood_gate_stamps import require_gate, verify_gate_stamps
from spectramr.infrastructure.checkpointing.restore import read_gate_state


def load_ood_gate(
    config: Any, checkpoint_path: Path, model: nn.Module, transform_signature: str
) -> OODGateRuntime | None:
    """The runtime for ``certification.ood_gate``, or ``None`` when the arm declares no gate.

    Raises:
        ConfigurationError: ``require_gate`` and no gate, or any stamp differs from this run.
    """
    cert = getattr(config, "certification", None)
    declared = None if cert is None else cert.ood_gate
    if declared is None:
        return None
    section, tables = read_gate_state(checkpoint_path, "fit_ood_gate")
    require_gate(section, str(checkpoint_path), declared.require_gate)
    if section is None:
        return None
    verify_gate_stamps(
        section,
        weights_sha256=checksum_parameters(model, list(model.state_dict())),
        input_sampling=declared_input_sampling(config),
        transform_signature=transform_signature,
    )
    gate = ConformalOODGate.from_manifest(section, tables)
    return OODGateRuntime(gate, declared.on_reject)
