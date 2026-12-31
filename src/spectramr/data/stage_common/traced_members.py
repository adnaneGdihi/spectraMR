"""The snapshot recording and the precision gate of ``TracedCompose``, shared by the plane's and the
torchio twin's: the central plane of a stage tensor, a member's record, the by-content change test,
and the entry/exit precision boundary around the members (``precision_bounded_apply``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from spectramr.core import snapshot_trace
from spectramr.data import chain_precision
from spectramr.data.precision import active_precision

#: The stage that stands for those a snapshot may not show.
WITHHELD = "withheld"


def plane(t: torch.Tensor) -> torch.Tensor:
    """``[C, H, W, D]`` -> the central ``[C, H, W]`` plane; anything else unchanged."""
    if t.dim() == 4:
        return t[..., t.shape[-1] // 2]
    return t


def _params(transform: Any) -> dict[str, Any]:
    record = getattr(transform, "applied_record", None)
    if callable(record):
        try:
            return {"applied_record": record()}
        except Exception as exc:  # stamped, never dropped
            return {"applied_record": f"unavailable: {type(exc).__name__}: {exc}"}
    return {}


def _snapshot(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in tensors.items()}


def _differs(before: torch.Tensor | None, after: torch.Tensor) -> bool:
    """By content: a member may copy the subject or edit a tensor in place."""
    if before is None or before.shape != after.shape or before.dtype != after.dtype:
        return True
    return not torch.equal(before, after.detach())


def keep_changed(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> Callable[[snapshot_trace.Stage], None]:
    """A stage's settle step: keep only the keys whose content the member changed."""

    def settle(stage: snapshot_trace.Stage) -> None:
        changed = [k for k in after if _differs(before.get(k), after[k])]
        stage.tensors = {k: stage.tensors[k] for k in changed}
        stage.views = {k: stage.views[k] for k in changed}
        stage.params["changed"] = sorted(changed)

    return settle


def withheld(members: Sequence[Any]) -> int:
    """How many of ``members`` a snapshot may not show: up to the last that removes a face."""
    at = (i for i, m in enumerate(members) if getattr(m, "removes_face", False))
    return max(at, default=-1) + 1


def record_withheld(members: Sequence[Any]) -> int:
    """``withheld(members)``, stated in the trace before any of them runs: a trace is written even
    when its sample fails, and what was recorded before this stage is dropped from it."""
    if n := withheld(members):
        last = f"{n - 1:02d}_{type(members[n - 1]).__name__}"
        snapshot_trace.record("loader", WITHHELD, {}, params={"until_after": last})
    return n


def record_members(
    subject: Any,
    members: Sequence[Any],
    apply: Callable[[Any, Any], Any],
    tensors_of: Callable[[Any], dict[str, torch.Tensor]],
) -> Any:
    """Run ``members`` over ``subject``, recording one ``loader`` stage per member.

    The by-content change test runs on the snapshot writer thread (``settle``), so the step
    pays only the clones; each member's full-size clone is held until the writer settles.
    A trace is written to disk, so it starts after the last member that removes a face.
    """
    first = record_withheld(members)
    for member in members[:first]:
        subject = apply(member, subject)
    before = _snapshot(tensors_of(subject))
    snapshot_trace.record("loader", "dataset_output", {k: plane(v) for k, v in before.items()})
    for i, member in enumerate(members[first:], first):
        subject = apply(member, subject)
        now = _snapshot(tensors_of(subject))
        snapshot_trace.record(
            "loader",
            f"{i:02d}_{type(member).__name__}",
            {k: plane(v) for k, v in now.items()},
            params=_params(member),
            settle=keep_changed(before, now),
        )
        before = now
    return subject


def precision_bounded_apply(self, subject):
    """Run ``self._apply_members``, lifting held data on entry and narrowing it on exit when
    ``self.precision_boundary`` is set (the loader chain sets it)."""
    plan = active_precision()
    # Readers already cast to the held dtype: single, and double for a float64 compute, need nothing.
    if (
        not self.precision_boundary
        or plan.mode == "single"
        or (plan.mode == "double" and not plan.casts_down_at_entry)
    ):
        return self._apply_members(subject)
    lifted = chain_precision.lift(subject, plan)
    subject = self._apply_members(subject)
    chain_precision.narrow(subject, plan, lifted)
    return subject
