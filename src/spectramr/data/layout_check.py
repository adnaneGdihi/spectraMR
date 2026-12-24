"""Report-mode check of a real batch against the route's declared layout (``data/layout.py``).

Reads only metadata (keys, shape, dtype), once per split, and never raises: a failure of the
checker is itself recorded. The first training batch and the first validation batch are the two
observations; ``Step0Recorder`` stamps the record into ``step0_trace.json``. The phase-encode
axis is not checked here: ``line_axis_gate`` owns it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from spectramr.config.schemas.enums import BatchLayoutInvariant as Inv
from spectramr.config.schemas.enums import ComplexLayout
from spectramr.data.layout import Container, Depth, RouteLayout

__all__ = [
    "MISMATCH",
    "PASS",
    "STRICT_INVARIANTS",
    "BatchLayoutMismatchError",
    "CollationPlan",
    "LayoutReport",
    "check_batch_layout",
    "input_of",
    "leaf",
    "shape_of",
]

#: Invariants whose unwaived mismatch raises. Empty: the check is report-only until one graduates.
STRICT_INVARIANTS: frozenset[str] = frozenset()

PASS, MISMATCH, UNDECIDABLE, WAIVED = "pass", "mismatch", "not_decidable", "waived"
_Verdict = tuple[str, str]


class BatchLayoutMismatchError(ValueError):
    """An unwaived mismatch of an invariant listed in ``STRICT_INVARIANTS``."""


@dataclass(frozen=True)
class CollationPlan:
    """What the collate function applied to the batch."""

    squeeze_depth: bool
    flatten_3d_to_2d: bool
    slab: bool
    loader_patch_depth: int | None = None


@dataclass(frozen=True)
class LayoutReport:
    checks: dict[str, dict[str, str]] = field(default_factory=dict)
    mismatch_count: int = 0

    def as_record(self) -> dict[str, Any]:
        return {"checks": self.checks, "mismatch_count": self.mismatch_count}


def _field(batch: Any, name: str) -> Any:
    """``batch[name]`` of a mapping, or the attribute (then ``metadata`` entry) of a TrainingBatch."""
    if isinstance(batch, Mapping):
        return batch.get(name)
    value = getattr(batch, name, None)
    meta = getattr(batch, "metadata", None)
    return value if value is not None or not isinstance(meta, Mapping) else meta.get(name)


def _has_key(batch: Any, name: str) -> bool:
    return _field(batch, name) is not None


def _is_tio(value: Any) -> bool:
    return isinstance(value, Mapping) and "data" in value


def leaf(value: Any) -> Any:
    return value["data"] if _is_tio(value) else value


def shape_of(value: Any) -> tuple[int, ...] | None:
    shape = getattr(leaf(value), "shape", None)
    return None if shape is None else tuple(int(d) for d in shape)


def input_of(batch: Any) -> Any:
    inp = _field(batch, "input")
    if inp is None:
        raise TypeError(f"the batch has no 'input' ({type(batch).__name__})")
    return inp


def _allowed_ranks(route: RouteLayout, plan: CollationPlan) -> set[int]:
    full = 2 + len(route.axes)
    has_depth = "depth" in route.axes
    if plan.slab and has_depth:
        return {full - 1}
    if plan.flatten_3d_to_2d and has_depth:
        return {full - 1}
    ranks = {full}
    # A plain-dict route may serve one slice per item, so the batch has no depth axis at all.
    if has_depth and (
        plan.squeeze_depth or (route.container is Container.DICT and route.depth is Depth.KNOB)
    ):
        ranks.add(full - 1)
    return ranks


def _rank(route: RouteLayout, inp: Any, plan: CollationPlan, wrappers: tuple[str, ...]) -> _Verdict:
    shape = shape_of(inp)
    if shape is None or "expand_depth" in wrappers:
        return UNDECIDABLE, "no shape" if shape is None else "validation expands depth"
    allowed = _allowed_ranks(route, plan)
    if len(shape) not in allowed:
        return MISMATCH, f"rank {len(shape)} not in {sorted(allowed)} for shape {list(shape)}"
    full = 2 + len(route.axes)
    if plan.squeeze_depth and len(shape) == full == 5 and shape[-1] == 1:
        return MISMATCH, f"depth 1 left unsqueezed: {list(shape)}"
    return PASS, f"rank {len(shape)}"


def _depth_of(route: RouteLayout, shape: tuple[int, ...], plan: CollationPlan) -> int | None:
    if "depth" not in route.axes or plan.slab or plan.flatten_3d_to_2d:
        return None
    return shape[-1] if len(shape) == 2 + len(route.axes) else 1


def _depth(
    route: RouteLayout, inp: Any, plan: CollationPlan, wrappers: tuple[str, ...]
) -> _Verdict:
    shape = shape_of(inp)
    if shape is None or "expand_depth" in wrappers:
        return UNDECIDABLE, "no shape" if shape is None else "validation expands depth"
    depth = _depth_of(route, shape, plan)
    if depth is None:
        return UNDECIDABLE, "depth folded or absent"
    if route.depth is Depth.ONE:
        return (PASS, "D=1") if depth == 1 else (MISMATCH, f"D={depth}, route is depth ONE")
    if route.depth is Depth.VOLUME:
        if depth > 1 or plan.loader_patch_depth == 1:
            return PASS, f"D={depth}"
        return (
            MISMATCH,
            f"D={depth}, route is a volume (loader patch depth {plan.loader_patch_depth})",
        )
    return PASS, f"D={depth} recorded (depth KNOB)"


def _complex_dtype(route: RouteLayout, inp: Any) -> _Verdict:
    dtype = getattr(leaf(inp), "dtype", None)
    if dtype is None:
        return UNDECIDABLE, "no dtype"
    if getattr(dtype, "is_complex", False) and ComplexLayout.NATIVE not in route.complex:
        return MISMATCH, f"input is {dtype}, route does not declare native complex"
    return PASS, str(dtype)


def _channel_parity(route: RouteLayout, inp: Any, plan: CollationPlan) -> _Verdict:
    shape = shape_of(inp)
    if not (route.complex_always and ComplexLayout.CHANNEL_STACKED in route.complex) or plan.slab:
        return UNDECIDABLE, "route does not always carry channel-stacked complex"
    if shape is None or len(shape) < 2:
        return UNDECIDABLE, "no channel axis"
    return (PASS, f"C={shape[1]}") if shape[1] % 2 == 0 else (MISMATCH, f"C={shape[1]} is odd")


def _container(route: RouteLayout, batch: Any, inp: Any) -> _Verdict:
    if not isinstance(batch, Mapping):
        return UNDECIDABLE, "the batch is not a mapping"
    if route.container is Container.DICT:
        return (MISMATCH, "tio mapping on a plain-dict route") if _is_tio(inp) else (PASS, "dict")
    return (PASS, "tio mapping") if _is_tio(inp) else (UNDECIDABLE, "a custom collate may unwrap")


def _keys(batch: Any) -> _Verdict:
    if not isinstance(batch, Mapping):
        return UNDECIDABLE, "the batch is not a mapping"
    missing = [k for k in ("input",) if k not in batch]
    if "target" not in batch and not (_has_key(batch, "kspace_reps") or "has_target" in batch):
        missing.append("target")
    note = "" if "file_id" in batch else "; file_id absent"
    return (MISMATCH, f"missing {missing}{note}") if missing else (PASS, f"input, target{note}")


def _scale_rows(batch: Any, inp: Any, plan: CollationPlan) -> _Verdict:
    scale = _field(batch, "kspace_scale") if isinstance(batch, Mapping) else None
    shape, scale_shape = shape_of(inp), shape_of(scale)
    if scale is None or shape is None or scale_shape is None:
        return UNDECIDABLE, "no kspace_scale"
    if not scale_shape:
        return PASS, "scalar"
    rows, n = shape[0], scale_shape[0]
    if n == rows:
        return PASS, f"{n} rows"
    tag = "per_subject_on_folded_rows" if plan.flatten_3d_to_2d and rows % n == 0 else "length"
    return MISMATCH, f"{tag}: kspace_scale has {n} rows, input has {rows}"


def check_batch_layout(
    route: RouteLayout | None,
    batch: Any,
    *,
    plan: CollationPlan | None,
    wrappers: tuple[str, ...] = (),
    waived: Mapping[str, str] | None = None,
) -> LayoutReport:
    """Verdicts of every invariant for one batch; raises ``TypeError`` on a batch with no input."""
    inp = input_of(batch)
    undeclared = (UNDECIDABLE, "no layout or collation plan")
    if route is None or plan is None:
        results = {i.value: undeclared for i in Inv}
        results[Inv.KEYS.value] = _keys(batch)
    else:
        results = {
            Inv.RANK.value: _rank(route, inp, plan, wrappers),
            Inv.DEPTH.value: _depth(route, inp, plan, wrappers),
            Inv.COMPLEX_DTYPE.value: _complex_dtype(route, inp),
            Inv.CHANNEL_PARITY.value: _channel_parity(route, inp, plan),
            Inv.CONTAINER.value: _container(route, batch, inp),
            Inv.KEYS.value: _keys(batch),
            Inv.KSPACE_SCALE_ROWS.value: _scale_rows(batch, inp, plan),
        }
    waived = waived or {}
    checks = {}
    for name, (verdict, detail) in results.items():
        if verdict == MISMATCH and name in waived:
            verdict, detail = WAIVED, f"{detail} (waived: {waived[name]})"
        checks[name] = {"verdict": verdict, "detail": detail}
    return LayoutReport(checks, sum(c["verdict"] == MISMATCH for c in checks.values()))
