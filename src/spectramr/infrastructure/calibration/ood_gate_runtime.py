"""The predict-time OOD gate: one score per volume over the slice loop, one decision pass after it (U9).

``observe_batch`` adds two device scalars per slice and never syncs; ``decide_all`` is the only host
transfer. A grouped gate needs per-volume field strengths the predict batch does not carry, so it
is refused at construction rather than pooled.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, get_args

import torch
from torch import Tensor

from spectramr.config.schemas.ood_gate import GateDecision, OnReject
from spectramr.core.metrics.dc_residual import dc_residual_sums, residual_ratio
from spectramr.data.measurement_fields import MeasurementContext, require_measurement
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate, JSONValue
from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex

DECISIONS_NAME = "ood_gate_decisions.json"


def measured_triplet(
    file_id: str,
    output: Tensor,
    batch: Mapping[str, Any],
    raw_scale: Tensor | None,
    context: MeasurementContext,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(k_pred, y, mask)`` on the acquisition grid: where predict and the fit pair a prediction with its measurement."""
    measurement = require_measurement(batch, context)
    k_pred = interleaved_to_complex(output)  # a complex output passes through
    y = measurement.y.to(k_pred.device)
    if raw_scale is not None:
        y = y * raw_scale
    if y.shape != k_pred.shape:
        raise ConfigurationError(
            f"{file_id}: predicted k-space {tuple(k_pred.shape)} and measured k-space "
            f"{tuple(y.shape)} differ; the gate scores a prediction on the acquisition grid."
        )
    return k_pred, y, measurement.mask.to(k_pred.device)


class VolumeResidualSums:
    """Per-``file_id`` running ``(num2, den2)`` residual sums: the one scorer the fit and predict share."""

    def __init__(self) -> None:
        self._sums: dict[str, tuple[Tensor, Tensor]] = {}

    def add(self, file_id: str, k_pred: Tensor, y: Tensor, mask: Tensor) -> None:
        """Add one slice's squared residual sums; per slice on device, no host sync."""
        num2, den2 = dc_residual_sums(k_pred, y, mask)
        num2, den2 = num2.sum(), den2.sum()
        if file_id in self._sums:
            num2, den2 = num2 + self._sums[file_id][0], den2 + self._sums[file_id][1]
        self._sums[file_id] = (num2, den2)

    def scores(self) -> tuple[list[str], Tensor]:
        """Sorted ids and one ``ndcr`` per volume; raises when empty."""
        ids = sorted(self._sums)
        if not ids:
            raise ConfigurationError("the OOD gate observed no volume.")
        nums, dens = zip(*(self._sums[i] for i in ids), strict=True)
        return ids, residual_ratio(torch.stack(nums), torch.stack(dens))


class OODGateRuntime:
    """Accumulates one score per ``file_id`` over the director loop, decides once, reports provenance."""

    def __init__(self, gate: ConformalOODGate, on_reject: OnReject) -> None:
        """``on_reject``: ``flag_only`` keeps every volume, ``abstain`` drops the rejected ones.

        Host-side once per run.
        """
        if on_reject not in get_args(OnReject):
            raise ConfigurationError(f"on_reject={on_reject!r} is not one of {list(get_args(OnReject))}.")
        if gate.grouping is not None:
            raise ConfigurationError(
                "a grouped OOD gate needs each volume's field strength, which the predict batch "
                "does not carry yet; fit a marginal gate."
            )
        self._gate = gate
        self._on_reject = on_reject
        self._sums = VolumeResidualSums()
        self._decisions: list[GateDecision] | None = None

    def fresh(self) -> "OODGateRuntime":
        """The same gate with no volume observed: one runtime holds one run's sums and decisions."""
        return OODGateRuntime(self._gate, self._on_reject)

    def observe(self, file_id: str, k_pred: Tensor, y: Tensor, mask: Tensor) -> None:
        """Add this slice's squared residual sums to the volume's running pair; no host sync.

        Per slice on device.
        """
        self._sums.add(file_id, k_pred, y, mask)

    def observe_batch(
        self, file_id: str, output: Tensor, batch: Mapping[str, Any], raw_scale: Tensor | None
    ) -> None:
        """Score the prediction against the batch's kept measurement.

        ``raw_scale`` is the loader's k-space scale when ``output`` is in raw units (a strategy
        that normalizes its own input), so ``y`` is brought to the same units; otherwise ``None``.
        """
        k_pred, y, mask = measured_triplet(file_id, output, batch, raw_scale, "infer")
        self.observe(file_id, k_pred, y, mask)

    def decide_all(self) -> list[GateDecision]:
        """One decision per observed volume, after the loop and before ``assembler.write_all``.

        One host sync per run.
        """
        ids, scores = self._sums.scores()
        rows = self._gate.decide_batch(ids, scores, None)
        if self._on_reject == "abstain":
            rows = [replace(r, action="abstained") if r.verdict == "reject" else r for r in rows]
        self._decisions = rows
        return rows

    def abstained(self) -> list[str]:
        """The ``file_id`` of every volume the gate dropped."""
        return [r.case_id for r in self._decided() if r.action == "abstained"]

    def _decided(self) -> list[GateDecision]:
        if self._decisions is None:
            raise ConfigurationError("decide_all() has not run.")
        return self._decisions

    def write_decisions(self, out_dir: str | Path) -> Path:
        """Write ``ood_gate_decisions.json``, one row per volume."""
        path = Path(out_dir) / DECISIONS_NAME
        path.write_text(json.dumps([asdict(r) for r in self._decided()], indent=2))
        return path

    def provenance(self) -> dict[str, JSONValue]:
        """``ood_gate_at_predict``: alpha, n, table hash, counts per verdict and action.

        Host-side once per run.
        """
        rows = self._decided()
        manifest = self._gate.to_manifest()
        return {
            "present": True,
            "alpha": manifest["alpha"],
            "n": manifest["n"],
            "table_sha256": manifest["table_sha256"],
            "on_reject": self._on_reject,
            "verdicts": dict(Counter(r.verdict for r in rows)),
            "actions": dict(Counter(r.action for r in rows)),
        }


def refuse_gated_test_split(section: Mapping[str, JSONValue] | None) -> None:
    """``infer --test-split`` re-enters training and skips the director loop: a gated checkpoint refuses.

    Host-side once per CLI call.
    """
    if section is not None:
        raise ConfigurationError(
            "infer --test-split does not run the OOD gate (it re-enters training and skips the "
            "predict loop), but certification.ood_gate.require_gate is set and the checkpoint "
            "carries a gate; use `spectramr infer --input ...` or unset require_gate."
        )
