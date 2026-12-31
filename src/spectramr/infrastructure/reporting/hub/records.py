"""The shapes of the hub's index: what the builders write and the page scripts read."""

from __future__ import annotations

from typing import Literal, TypedDict

Outcome = Literal["better", "worse", "unclear"]


class RunRecord(TypedDict, total=False):
    """One run folder, or an arm the campaign state lists that left none."""

    id: str
    campaign: str
    kind: Literal["current", "archived", "smoke"]
    name: str
    status: str
    error_type: str | None
    error: str | None
    duration_h: float | None
    started: str | None
    host: str | None
    gpu: str | None
    sha: str | None
    model: str | None
    strategy: str | None
    params: int | None
    R: float | None
    pattern: str | None
    qc: str | None
    dir: str
    key: str
    page: str
    has_curves: bool
    figs: list[list[str]]


class PassRecord(TypedDict, total=False):
    """One inference folder of one run."""

    run: str
    variant: str
    split: str | None
    manifest: str | None
    n_cases: int | None
    weights_iteration: int | None
    weights: str | None
    metrics: dict[str, float]
    report: str | None
    ended: str
    copies: int
    key: str
    has_slices: bool
    slices_csv: str | None


class ComparisonRow(TypedDict):
    """One arm against its baseline on one metric, over the subjects both scored.

    ``diff`` is arm minus baseline on ``scale``; ``p`` is the paired t-test and ``p_holm``
    its Holm correction over the arms compared on that metric in that inference folder.
    """

    run: str
    ref: str
    metric: str
    n_subjects: int
    n_slices: int
    mean: float | None
    ref_mean: float | None
    diff: float | None
    low: float | None
    high: float | None
    d: float | None
    p: float | None
    p_holm: float | None
    scale: str
    outcome: Outcome


class SkippedArm(TypedDict):
    """An arm that has a test score but could not be paired, and why."""

    run: str
    ref: str
    reason: str
