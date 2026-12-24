"""Train/val split-leakage analysis (data SSOT).

This module is the data-layer half of the audit guard
``ConfigHealthChecker.check_train_val_split_leakage``. Reading a manifest
file into records is a data concern (pitfall #7/#11: file→records code lives
under ``src/spectramr/data/``), so the raw scan lives here and the infrastructure
checker only *consumes* the report — it never opens a manifest itself.

A declared manifest is read by the loader's own reader (manifest v1 through ``spectramr_io``),
and the train/validation split is the loader's own (:meth:`ManifestLoader.load_index`) replayed
with the run's partition seed. A split the crate refuses because a subject or file sits in two
sides is a leak (:func:`crate_leak`); every other refusal is ``refused``, a failure carrying the
loader's reason. Only an inapplicable audit is skipped, with the reason: no data section, a
route with no manifest pool, or a manifest that is not on this host (manifests are gitignored).

Leak model
----------
The one statically-detectable, high-value leak is a subject (or an exact
on-disk file) present in BOTH splits. The framework's own random/LOSO/directory
splits partition a *single* index through ``spectramr_io.split_records``
(subject-grouped), so those are disjoint by construction — only a
subject straddling the boundary, or the SAME subject appearing at both the LOSO
holdout site and elsewhere, can leak. The ``manifest`` split reads two
independently-authored files with no code enforcing disjointness — that is where
the real leaks live (the 2026-07-07 mrixfields cluster failure).
"""

from __future__ import annotations

import json
import re
from typing import Any

from spectramr.data.index.paired_partition import declares_carved_test, declares_hint_test
from spectramr.data.splits.declared_subjects import with_declared_subjects
from spectramr.data.splits.split_leakage_core import (
    SplitLeakageReport,
    SplitStatus,
    _overlap_report,
    _refused,
    _skipped,
    read_present,
)
from spectramr.data.splits.split_leakage_partition import partition_leakage_report

__all__ = [
    "analyze_calibration_split_leakage",
    "analyze_split_leakage",
    "analyze_test_split_leakage",
    "crate_leak",
]


def analyze_test_split_leakage(config: Any) -> SplitLeakageReport:
    """Analyse a declared HELD-OUT test manifest against the training pool.

    The pool is every record the run can see while training or selecting a
    checkpoint: ``index_path`` plus ``validation_index_path``. A subject (or
    file) present in both the pool and ``test_index_path`` makes the reported
    number a training-set number. Skips, with the reason, when no test set is
    declared or a manifest is absent from this host; never raises. A present
    manifest, or records, the loader would refuse are reported as ``refused``,
    a failure carrying the loader's reason.
    """
    data = getattr(config, "data", None)
    if data is None:
        return _skipped("unknown", "no data section.")
    source = getattr(data, "source", None)
    test_path = getattr(source, "test_index_path", None)
    if not test_path and (declares_hint_test(data) or declares_carved_test(data)):
        return _skipped(
            "held_out_test",
            "the held-out test set is a side of the data.source.index_path partition; "
            "analyze_split_leakage checks it with the loader's own partition.",
        )
    if not test_path:
        return _skipped(
            "held_out_test",
            "no data.source.test_index_path declared: the arm reports on its "
            "validation (checkpoint-selection) set.",
        )
    pool: list[dict[str, Any]] = []
    try:
        test, why = read_present(str(test_path), "test_index_path")
        if test is None:
            return _skipped(
                "held_out_test",
                "test manifest not present locally (gitignored — the audit runs for real on the "
                f"cluster): {why}",
            )
        test = with_declared_subjects(test, data.dataset_type, source=str(test_path))
        for key in ("index_path", "validation_index_path"):
            path = getattr(source, key, None)
            if not path:
                continue
            records, why = read_present(str(path), key)
            if records is None:
                return _skipped(
                    "held_out_test",
                    f"{key} manifest not present locally; cannot compare the test set against "
                    f"it: {why}",
                )
            pool.extend(with_declared_subjects(records, data.dataset_type, source=str(path)))
    except ValueError as exc:
        return _refused("held_out_test", exc)
    if not pool:
        return _skipped(
            "held_out_test",
            "no train/validation manifest declared to compare the test set against.",
        )
    return _overlap_report("held_out_test", pool, test, sides=("training pool", "held-out test"))


def analyze_calibration_split_leakage(config: Any) -> SplitLeakageReport:
    """Analyse a declared residual CALIBRATION manifest against train, validation and test.

    kappa fitted on a scored subject inflates the spread the judge then reads as calibrated,
    so each of the three manifests is compared in turn and a leak names the side it found.
    Skips, with the reason, when no calibration set is declared or a manifest is absent from this
    host; never raises. A present manifest, or records, the loader would refuse are reported as
    ``refused``, a failure carrying the loader's reason.
    """
    source = config.data.source
    path = getattr(source, "calibration_index_path", None)
    if not isinstance(path, str) or not path:
        return _skipped("calibration", "no data.source.calibration_index_path declared.")
    dataset_type = config.data.dataset_type
    try:
        calibration, why = read_present(path, "calibration_index_path")
        if calibration is None:
            return _skipped("calibration", f"calibration manifest not present locally: {why}")
        calibration = with_declared_subjects(calibration, dataset_type, source=path)
    except ValueError as exc:
        return _refused("calibration", exc)
    compared = 0
    for key, side in (
        ("index_path", "train"),
        ("validation_index_path", "validation"),
        ("test_index_path", "held-out test"),
    ):
        other = getattr(source, key, None)
        if not isinstance(other, str) or not other:
            continue
        try:
            records, why = read_present(other, key)
            if records is None:
                return _skipped("calibration", f"{key} manifest not present locally: {why}")
            records = with_declared_subjects(records, dataset_type, source=other)
        except ValueError as exc:
            return _refused("calibration", exc)
        report = _overlap_report("calibration", records, calibration, sides=(side, "calibration"))
        if report.status != "clean":
            return report
        compared += 1
    if not compared:
        return _skipped("calibration", "no train/validation/test manifest declared to compare.")
    return SplitLeakageReport(
        status=SplitStatus.CLEAN,
        mode="calibration",
        key_kind=None,
        overlap=(),
        n_train=0,
        n_val=len(calibration),
        detail=f"calibration set is disjoint from the {compared} declared manifest(s).",
    )


def analyze_split_leakage(
    config: Any, *, split_seed: int, few_shot_seed: int | None = None
) -> SplitLeakageReport:
    """Replay the loader's split of ``config`` and check its sides for subject or file overlap.

    ``split_seed`` is the partition seed the loader draws with, so the replay is the run's own
    split; ``few_shot_seed`` is ``SeedPlan.few_shot_seed(dataset_type)``, the draw seed the
    director hands the loader when ``few_shot.seed`` is unset. A two-manifest arm compares two
    independently authored files (the real leak surface); a split the crate draws is disjoint by
    subject unless a record names no identity. The crate's overlap refusal is a ``leak``; any other
    refusal by the loader or the crate is ``refused``, a failure carrying its reason. Skipped, with
    the reason: no data section, a route that takes no manifest split
    (:func:`~spectramr.data.builders.loader_plan.manifest_pre_split`), or a declared manifest or
    scanned directory absent from this host.

    Raises:
        ValueError: ``data.split.few_shot`` draws with no seed and no ``few_shot_seed`` is given,
            so the replay cannot be the run's split.
    """
    data = getattr(config, "data", None)
    if data is None:
        return _skipped("unknown", "no data section.")
    from spectramr.data.builders.loader_plan import manifest_pre_split
    from spectramr.data.index.manifest_loader import ManifestLoader
    from spectramr.data.index.manifest_v1 import ManifestAbsentError
    from spectramr.data.splits.site_split_apply import SiteSplitSink
    from spectramr.data.staging.routes import route_for

    few = getattr(getattr(data, "split", None), "few_shot", None)
    if few is not None and few.seed is None and few_shot_seed is None:
        raise ValueError(
            "analyze_split_leakage: data.split.few_shot.seed is unset; pass few_shot_seed "
            "(SeedPlan.few_shot_seed(dataset_type)) so the replay draws the run's subjects."
        )
    sink = SiteSplitSink(derived_few_shot_seed=few_shot_seed)
    try:
        route = route_for(data)
        if not manifest_pre_split(data, route):
            return _skipped(
                route,
                f"dataset_type={data.dataset_type!r} on route {route!r} builds and splits its own "
                "records, so there is no manifest pool to replay; the director's split guard "
                "checks the split it serves.",
            )
        index = ManifestLoader.load_index(data, split_seed, sink)
    except ManifestAbsentError as exc:
        return _skipped("loader", f"the data this split reads is not on this host: {exc}")
    except (ValueError, RuntimeError) as exc:
        return crate_leak(exc) or _refused("loader", exc)
    route = index.partition.route
    if not index.val and not index.test:
        return SplitLeakageReport(
            status=SplitStatus.CLEAN,
            mode=route,
            key_kind=None,
            overlap=(),
            n_train=len(index.train),
            n_val=0,
            detail="no validation or test side: a train-only run.",
        )
    report = partition_leakage_report(index.train, index.val, index.test)
    return SplitLeakageReport(**{**report.__dict__, "mode": route})


#: The crate's disjointness postcondition (``splits/leak.rs``), which raises a plain ValueError.
_CRATE_LEAK = re.compile(
    r"(?P<n>\d+) (?P<kind>subject|file path)\(s\) appear in more than one split "
    r"\((?P<sides>[^)]*)\), e\.g\. (?P<sample>\[.*?\]): that is \S+ leakage"
)
#: One escape of Rust's ``{:?}`` string form: ``\u{XXXX}``, else any escaped character.
_RUST_ESCAPE = re.compile(r"\\(?:u\{(?P<hex>[0-9a-fA-F]{1,6})\}|(?P<ch>.))", re.DOTALL)
_RUST_TO_JSON = {"0": "\\u0000", "'": "'"}


def _rust_debug_strings(sample: str) -> tuple[str, ...]:
    """The strings of a Rust ``{:?}``-formatted ``Vec<&str>``; ``(sample,)`` when unparsable.

    Rust escapes like JSON except ``\\u{XXXX}``, ``\\0`` and ``\\'``, which JSON rejects.
    """

    def to_json(m: re.Match[str]) -> str:
        if m["hex"] is not None:
            code = int(m["hex"], 16)
            return json.dumps(chr(code))[1:-1] if code <= 0x10FFFF else m[0]
        return _RUST_TO_JSON.get(m["ch"], m[0])

    try:
        parsed = json.loads(_RUST_ESCAPE.sub(to_json, sample), strict=False)
    except ValueError:
        return (sample,)
    if not isinstance(parsed, list) or not all(isinstance(s, str) for s in parsed):
        return (sample,)
    return tuple(parsed)


def crate_leak(exc: BaseException) -> SplitLeakageReport | None:
    """The crate's refusal of a split whose sides share a subject or file, as a ``leak`` report
    naming the shared ids; ``None`` for any other refusal.

    Crate follow-up: a typed leakage error would retire this match on the message text.
    """
    m = _CRATE_LEAK.search(str(exc))
    if m is None:
        return None
    return SplitLeakageReport(
        status="leak",
        mode="loader",
        key_kind=m["kind"].split()[0],
        overlap=_rust_debug_strings(m["sample"]),
        n_train=0,
        n_val=0,
        detail=f"the crate refuses the split: {m['n']} {m['kind']}(s) in {m['sides']}.",
    )
