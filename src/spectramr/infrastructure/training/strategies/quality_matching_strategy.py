"""Frozen-parameter orchestrator: fit a degradation chain, synthesise LQ volumes.

No learned parameters. The strategy walks the fit under the standard training
harness -- the ``PairedSynthesisStrategy`` precedent -- and its deliverable is the
calibration artifact plus the synthetic volumes, not a checkpoint.

The artifact carries a ``digital_twin`` block of DEGENERATE ``degradation_ranges``,
so a downstream arm replays the fitted severities through the already-wired
production simulator rather than through anything defined here.
"""

from __future__ import annotations

import itertools
import json
import logging
import statistics
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import torch
import yaml

from spectramr.core.seed_lookup import fixed_seed
from spectramr.infrastructure.physics.chain_fitter import (
    DegenerateFitError,
    FitResult,
    apply_chain,
    check_fit,
    fit_chain,
)

from .degradation_policy_objective import PolicyObjective
from .qm_learned import (
    chain_document,
    chain_entries,
    refuse_training_people,
    synthesis_stamp,
)
from .qm_picker import ChainPicker, build_picker, contrast_volumes
from .qm_selection import (
    ABSOLUTE_PATH_KEYS,
    acquisition_and_weighting,
    acquisition_of_path,
    contrast_matches,
    hq_source_paths,
    manifest_records,
    pair_weighting,
    record_path,
    ref_spacing_mm,
    select_paths,
    split_pairs,
)
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)

#: The synthesised pairs' manifest v1 (under ``<output_dir>/synthetic``) and its contrast names.
SYNTH_MANIFEST = "quality_matching_synth_pairs.json"
SYNTH_LQ_CONTRAST, SYNTH_HQ_CONTRAST = "synth_lq", "synth_hq"

__all__ = [
    "QualityMatchingStrategy",
    "cohort_volume_paths",
    "extract_hq_header",
    "extract_hq_volume",
    "measure_cohort_acquisition",
    "measure_cohort_spacing",
    "measure_cohort_target",
    "paired_agreement",
    "require_quality_matching_config",
    "resolve_target",
    "run_quality_matching",
    "select_explicit_pairs",
    "select_field",
    "select_field_pairs",
    "synthesis_provenance",
    "synthesise_pairs",
    "write_calibration_artifact",
]


def require_quality_matching_config(config: Any) -> Any:
    """Return ``config.training.quality_matching`` or RAISE.

    The field is declared ``| None``, so ``hasattr`` is always True and an absent
    block reads as ``None``. Substituting a default chain here would let an arm
    advertise quality matching and silently run without it (pitfall #16).
    """
    cfg = getattr(config.training, "quality_matching", None)
    if cfg is None:
        raise ValueError(
            "training.quality_matching is required by QualityMatchingStrategy but is "
            "absent. Declare the block; there is deliberately no default chain, "
            "because a default would make an unconfigured arm look configured."
        )
    return cfg


def cohort_volume_paths(manifest_path: Path | str) -> list[str]:
    """Volume paths listed in a low-quality-cohort manifest. Raises if unusable.

    The audit's manifest read is deliberately tolerant -- a missing or unreadable
    manifest is a reason to report "skipped" rather than crash. Here that tolerance would be
    dangerous: a silently-empty cohort would fit the chain against nothing and still emit a
    confident-looking calibration.
    """
    records = manifest_records(manifest_path)
    paths = [p for r in records if (p := record_path(r)) is not None]
    if not paths:
        raise ValueError(
            f"cohort manifest {manifest_path!r} has {len(records)} records but none "
            f"carries a usable volume path (looked for {list(ABSOLUTE_PATH_KEYS)})."
        )
    return paths


def select_field(
    manifest_path: Path | str,
    field_t: float,
    *,
    contrast: str | None = None,
    tol: float = 1e-6,
) -> list[str]:
    """Volume paths acquired at ``field_t`` Tesla, optionally one contrast.

    A field with no records RAISES rather than returning an empty list: an empty
    cohort silently becomes "measure nothing", and the fit would calibrate against a
    target derived from zero volumes.
    """
    records = manifest_records(manifest_path)
    hits = [
        p
        for r in records
        if abs(float(r.get("field_strength", float("nan"))) - float(field_t)) <= tol
        and contrast_matches(r, contrast)
        and (p := record_path(r)) is not None
    ]
    if not hits:
        available = sorted({float(r["field_strength"]) for r in records if "field_strength" in r})
        raise ValueError(
            f"no volumes at {field_t} T"
            + (f" with contrast {contrast!r}" if contrast else "")
            + f" in {manifest_path!r}. Fields present: {available}."
        )
    return hits


def select_field_pairs(
    manifest_path: Path | str,
    source_field_t: float,
    target_field_t: float,
    *,
    contrast: str | None = None,
    tol: float = 1e-6,
) -> list[tuple[str, str]]:
    """``[(source_path, target_path)]`` for subjects scanned at BOTH fields.

    This is what a travelling-volunteer cohort buys and an unpaired one cannot: the
    same anatomy at both field strengths, so a synthesised low-field volume can be
    compared against the REAL low-field scan of that subject with full-reference
    metrics. No-reference attribute matching can never establish that.

    A pair is one subject and one weighting: the low-field scan with no ``acq-`` entity and the
    high-field ``acq-highres`` scan of the same weighting (``qm_selection.HIGH_FIELD_ACQ``); a
    localizer or any other acquisition never pairs. ``contrast`` filters on the weighting. A
    subject with several low-field scans of one weighting pairs its first by path.

    Subjects present at only one field are dropped -- they are not pairs. The count
    is logged rather than silently absorbed, because a manifest that yields far fewer
    pairs than expected usually means the cohort is retrospective (one field per
    volunteer) and was mislabelled as paired.
    """
    high_t = max(source_field_t, target_field_t)
    wanted = None if contrast is None else acquisition_and_weighting(contrast)[1]

    def _at_a_pair_field(r: dict[str, Any]) -> bool:
        if "field_strength" not in r:
            return False
        field = float(r["field_strength"])
        return abs(field - source_field_t) <= tol or abs(field - target_field_t) <= tol

    located = [
        (path, r)
        for r in manifest_records(manifest_path)
        if _at_a_pair_field(r) and (path := record_path(r)) is not None
    ]
    groups: dict[tuple[str, str], dict[float, str]] = {}
    for path, r in sorted(located, key=lambda item: item[0]):
        field = float(r["field_strength"])
        weighting = pair_weighting(r, high_field=abs(field - high_t) <= tol)
        if weighting is None or (wanted is not None and weighting != wanted):
            continue
        key = (str(r.get("pairing_group") or r.get("subject_id") or path), weighting)
        groups.setdefault(key, {}).setdefault(field, path)

    def _at(fields: dict[float, str], want: float) -> str | None:
        for got, path in fields.items():
            if abs(got - want) <= tol:
                return path
        return None

    pairs: list[tuple[str, str]] = []
    for key in sorted(groups):
        src = _at(groups[key], source_field_t)
        dst = _at(groups[key], target_field_t)
        if src is not None and dst is not None:
            pairs.append((src, dst))

    if not pairs:
        raise ValueError(
            f"no subject in {manifest_path!r} appears at BOTH {source_field_t} T and "
            f"{target_field_t} T, so there are no pairs. A retrospective cohort has "
            "one field per volunteer and must be used with pairing: unpaired."
        )
    logger.info(
        "QualityMatching: %d paired subjects at %.3g T -> %.3g T (of %d groups)",
        len(pairs),
        source_field_t,
        target_field_t,
        len(groups),
    )
    return pairs


def select_explicit_pairs(
    manifest_path: Path | str,
    *,
    contrast: str | None = None,
    hq_keys: Sequence[str] = ("target_path",),
    lq_keys: Sequence[str] = ("input_path", "primary_path"),
) -> list[tuple[str, str]]:
    """``[(hq_path, lq_path)]`` from a manifest whose records ALREADY carry both sides.

    **The naming inverts against this direction, and that is the trap.** A ULF->HF
    manifest is written for RESTORATION: ``input_path`` / ``primary_path`` is the ULF
    scan (the model's input) and ``target_path`` is the HF scan (what it must
    produce). Degradation runs the other way, so the high-quality SOURCE here is the
    manifest's *target* and the low-quality TARGET is its *input*.

    Reading ``primary_path`` as the source -- the obvious first guess -- would degrade
    the ULF scan toward itself and still emit a confident-looking calibration, since
    the attributes would already nearly match.

    Records missing either side are dropped: a paired manifest carries unpaired ULF volumes
    (no ``target_path``), and those cannot anchor a paired check.
    """
    records = manifest_records(manifest_path)

    def _pick(record: dict[str, Any], keys: Sequence[str]) -> str | None:
        for key in keys:
            if value := record.get(key):
                return str(value)
        return None

    pairs: list[tuple[str, str]] = []
    unpaired = 0
    for r in records:
        if not contrast_matches(r, contrast):
            continue
        hq = _pick(r, hq_keys)
        lq = _pick(r, lq_keys)
        if hq and lq:
            pairs.append((hq, lq))
        else:
            unpaired += 1

    if not pairs:
        raise ValueError(
            f"{manifest_path!r} yielded no complete pairs"
            + (f" for contrast {contrast!r}" if contrast else "")
            + f" ({unpaired} record(s) carried only one side). A manifest built with "
            "allow_unpaired may hold ULF volumes with target_path: null; those cannot "
            "anchor a paired check. Use pairing: unpaired instead."
        )
    if unpaired:
        logger.info(
            "QualityMatching: %d complete pairs from %s (%d record(s) dropped as one-sided)",
            len(pairs),
            manifest_path,
            unpaired,
        )
    return pairs


def paired_agreement(
    synthetic: torch.Tensor,
    real_lq: torch.Tensor,
    *,
    metrics: Sequence[str] = ("psnr", "ssim"),
) -> dict[str, float]:
    """Full-reference agreement between a synthesised volume and the REAL low-field
    scan of the same subject.

    This is the only check that can say whether the degradation chain is *right*
    rather than merely *consistent*: the fit matches no-reference attributes, which a
    wrong chain can also match. Reported, never optimised -- folding it into the
    objective would turn an independent check into a training signal.
    """
    from spectramr.core.metrics.registry import get_metric

    a = synthetic.float()
    b = real_lq.float()
    if a.shape != b.shape:
        import torch.nn.functional as F

        a = F.interpolate(
            a[None, None], size=tuple(b.shape), mode="trilinear", align_corners=False
        )[0, 0]
    a4 = a.unsqueeze(1) if a.dim() == 3 else a
    b4 = b.unsqueeze(1) if b.dim() == 3 else b
    return {m: float(get_metric(m)(a4, b4)) for m in metrics}


def _cohort_spacing(path: str) -> tuple[float, float, float]:
    """``(slice, row, col)`` mm of one cohort volume: NIfTI affine or ISMRMRD header."""
    from spectramr.data.reference_volume import (
        is_nifti_path,
        load_reference_volume,
        nifti_spacing_mm,
    )

    # A NIfTI spacing is in its header: the voxels of a cohort are not decoded for it.
    if is_nifti_path(path):
        return nifti_spacing_mm(path)
    return ref_spacing_mm(path, load_reference_volume(path))


def measure_cohort_spacing(
    volume_paths: Sequence[str], *, max_volumes: int | None = None
) -> tuple[float, float, float]:
    """Per-axis MEDIAN voxel spacing across the low-quality cohort.

    This is the GEOMETRIC half of the target: the resolution the synthetic volume is
    resampled onto. Measured from real headers rather than assumed, for the same
    reason the quality attributes are -- an asserted resolution is a fabrication.
    """
    paths = list(volume_paths)
    if max_volumes is not None:
        paths = paths[:max_volumes]
    if not paths:
        raise ValueError("cannot measure cohort spacing from zero volumes")
    per_volume = [_cohort_spacing(p) for p in paths]
    return (
        float(statistics.median(s[0] for s in per_volume)),
        float(statistics.median(s[1] for s in per_volume)),
        float(statistics.median(s[2] for s in per_volume)),
    )


def _cohort_acquisition(path: str) -> Any:
    """Acquisition parameters of one cohort volume: header (h5) or sidecar (NIfTI)."""
    return acquisition_of_path(path)


def measure_cohort_acquisition(
    volume_paths: Sequence[str], *, max_volumes: int | None = None
) -> Any:
    """Per-field MEDIAN acquisition parameters across the cohort.

    A cohort is not one protocol: subjects differ in averages and occasionally in
    bandwidth. The median is the representative acquisition, consistent with how the
    quality target and the voxel grid are derived. A field absent from EVERY header
    stays ``None`` -- the prior then treats it as neutral rather than inventing one.
    """
    from spectramr.infrastructure.physics.acquisition_params import AcquisitionParams

    paths = list(volume_paths)
    if max_volumes is not None:
        paths = paths[:max_volumes]
    if not paths:
        raise ValueError("cannot measure cohort acquisition from zero volumes")

    per_volume = [_cohort_acquisition(p) for p in paths]

    def _median(field: str) -> float | None:
        vals = [getattr(a, field) for a in per_volume if getattr(a, field) is not None]
        return float(statistics.median(vals)) if vals else None

    return AcquisitionParams(
        field_strength_t=_median("field_strength_t"),
        te_ms=_median("te_ms"),
        tr_ms=_median("tr_ms"),
        bandwidth_hz_px=_median("bandwidth_hz_px"),
        averages=_median("averages"),
    )


def _measure_volume(
    path: str,
    attributes: Sequence[str],
    intensity_percentile: float | None = None,
) -> dict[str, float]:
    """Attributes of one cohort volume, read through the data layer's suffix dispatch.

    With ``intensity_percentile`` the volume is put on the shared intensity unit first.
    """
    from spectramr.data.reference_volume import load_reference_volume
    from spectramr.infrastructure.physics.quality_descriptors import (
        measure_attributes,
        normalise_intensity,
    )

    volume = load_reference_volume(path)["data"]
    if intensity_percentile is not None:
        volume = normalise_intensity(volume, intensity_percentile)
    return measure_attributes(volume, attributes=attributes)


def measure_cohort_target(
    volume_paths: Sequence[str],
    *,
    attributes: Sequence[str],
    max_volumes: int | None = None,
    intensity_percentile: float | None = None,
) -> dict[str, float]:
    """Per-attribute MEDIAN across a real low-quality cohort.

    Median rather than mean: a cohort carries outliers (a motion-corrupted subject,
    a truncated volume), and a single bad volume would drag a mean target into a
    regime no real scan occupies.
    """
    paths = list(volume_paths)
    if max_volumes is not None:
        paths = paths[:max_volumes]
    if not paths:
        raise ValueError("cannot measure a cohort target from zero volumes")

    per_volume = [_measure_volume(p, attributes, intensity_percentile) for p in paths]
    return {key: float(statistics.median(v[key] for v in per_volume)) for key in attributes}


def resolve_target(
    target_cfg: Any,
    *,
    cohort_paths: Sequence[str] | None = None,
    max_volumes: int | None = None,
    intensity_percentile: float | None = None,
) -> dict[str, float]:
    """The matched quality target, from a cohort measurement or literal values.

    With ``source='cohort'`` the overrides are applied ON TOP of the measured
    values, which is the documented ablation pattern: inherit the cohort fit and pin
    one attribute at a time.
    """
    attributes = list(target_cfg.attributes)

    if target_cfg.source == "literal":
        # The schema already guarantees an override exists for every attribute.
        return {k: float(target_cfg.override[k]) for k in attributes}

    if not cohort_paths:
        raise ValueError(
            "target.source='cohort' but no cohort volume paths were supplied, so "
            "there is nothing to measure. Resolve them from "
            f"target.cohort_manifest ({target_cfg.cohort_manifest!r}) first."
        )

    measured = measure_cohort_target(
        cohort_paths,
        attributes=attributes,
        max_volumes=max_volumes,
        intensity_percentile=intensity_percentile,
    )
    measured.update({k: float(v) for k, v in target_cfg.override.items()})
    return measured


def _paired_agreement_over(
    chains: Sequence[Any | None],
    field_pairs: Sequence[tuple[str, str]],
    *,
    seed: int,
    dst_spacing_mm: tuple[float, float, float] | None,
    resample: dict[str, Any],
    intensity_percentile: float,
    max_subjects: int | None = None,
) -> list[dict[str, float]]:
    """Median full-reference agreement across paired subjects, one result per chain.

    A ``None`` chain scores the UNDEGRADED high-quality volume: the comparator that says
    what the chain has to beat. Each subject's volumes are read once for all chains.
    Both sides are put on the shared intensity unit, since PSNR and SSIM depend on the
    scale they are read in. Median rather than mean for the same reason the target is:
    one motion-corrupted volunteer should not set the headline number.
    """
    from spectramr.data.reference_volume import load_reference_volume
    from spectramr.infrastructure.physics.quality_descriptors import (
        normalise_intensity,
        resample_to_spacing,
    )

    pairs = list(field_pairs)
    if max_subjects is not None:
        pairs = pairs[:max_subjects]

    per_chain: list[list[dict[str, float]]] = [[] for _ in chains]
    for hq_path, lq_path in pairs:
        hq_ref = load_reference_volume(hq_path)
        vol = hq_ref["data"].float()
        if dst_spacing_mm is not None:
            vol = resample_to_spacing(vol, ref_spacing_mm(hq_path, hq_ref), dst_spacing_mm, **resample)
        real_lq = normalise_intensity(load_reference_volume(lq_path)["data"].float(), intensity_percentile)
        for chain, per_subject in zip(chains, per_chain, strict=True):
            if chain is None:
                synth = vol.abs()
            else:
                synth = apply_chain(chain, vol.unsqueeze(1), seed=seed).squeeze(1)
            synth = normalise_intensity(synth, intensity_percentile)
            per_subject.append(paired_agreement(synth, real_lq))

    return [
        {k: float(statistics.median(d[k] for d in per_subject)) for k in per_subject[0]}
        for per_subject in per_chain
    ]


def _volume_stem(path: str | Path) -> str:
    """File name without its ``.h5`` / ``.nii`` / ``.nii.gz`` suffix."""
    name = Path(str(path)).name
    for suffix in (".nii.gz", ".nii", ".h5"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def synthesise_pairs(
    chain: Any,
    hq_paths: Sequence[str],
    output_dir: Path | str,
    *,
    seed: int,
    dst_spacing_mm: tuple[float, float, float] | None = None,
    resample: dict[str, Any] | None = None,
    val_fraction: float = 0.1,
    max_volumes: int | None = None,
    picker: ChainPicker | None = None,
    contrast_step: Any = None,
) -> Path:
    """Apply the fitted chain to each HQ volume; write the pairs and their manifest v1.

    The manifest is plain (``spectramr_io`` ``manifest_from_pairs``, profile ``flat_nifti``,
    paths relative to ``output_dir``); the chain, seed and grid are recorded by
    :func:`synthesis_provenance` in the calibration artifact.

    This is what turns a calibration into a usable dataset. Without it the fit is a
    number in a YAML and the downstream restoration arm has no data to read.

    Each volume is written twice -- the degraded ``primary`` and the clean ``target``
    -- on the SAME grid, because a paired restoration set needs input and target
    voxel-aligned. Writes are slice-LAST, the layout the paired-NIfTI loader slices, and
    are read back with ``verify_slice_last_nifti``: a transposed write would hand the
    downstream arm a cut through the wrong plane.

    Returns the manifest path, which the downstream arm consumes via
    ``data.paired_manifest_path``.
    """
    from spectramr.data.reference_volume import load_reference_volume
    from spectramr.data.synthetic_pairs import SyntheticPair, write_synthetic_pairs
    from spectramr.infrastructure.physics.quality_descriptors import resample_to_spacing

    paths = list(hq_paths)[:max_volumes]
    if not paths and contrast_step is None:
        raise ValueError("cannot synthesise pairs from zero high-quality volumes")

    n_val = max(1, round(len(paths) * float(val_fraction))) if len(paths) > 1 else 0

    def volumes() -> Iterator[tuple[str, str, Any, Any, Any, str]]:
        """``(stem, subject, input, clean, spacing, split)``."""
        if contrast_step is not None:
            made = contrast_volumes(contrast_step, seed=seed, device=torch.device("cpu"))
            yield from itertools.islice(made, max_volumes)
            return
        for idx, src in enumerate(paths):
            ref = load_reference_volume(src)
            volume = ref["data"].float()
            grid = ref_spacing_mm(src, ref)
            if dst_spacing_mm is not None:
                volume = resample_to_spacing(volume, grid, dst_spacing_mm, **(resample or {}))
                grid = dst_spacing_mm
            stem = _volume_stem(src)
            yield stem, stem, volume, volume, grid, "val" if idx >= len(paths) - n_val else "train"

    def pairs() -> Iterator[SyntheticPair]:
        for idx, (stem, subject, volume, clean, grid, split) in enumerate(volumes()):
            link = chain
            if picker is not None:
                picker.refuse_people([subject])
                link = picker(volume, stem)
            # Per-volume seed: distinct artefact realisations across the cohort, but
            # reproducible for a given (seed, index). One realisation reused for every
            # subject would teach the restorer that artefact, not the degradation.
            degraded = volume
            if link is not None:
                degraded = apply_chain(link, volume.unsqueeze(1), seed=seed + idx).squeeze(1)
            yield SyntheticPair(
                stem=stem,
                subject_id=subject,
                degraded=degraded,
                clean=clean,
                spacing_mm=grid,
                contrast=SYNTH_LQ_CONTRAST,
                target_contrast=SYNTH_HQ_CONTRAST,
                split=split,
                source="quality_matching_synthesis",
            )

    manifest = write_synthetic_pairs(pairs(), Path(output_dir), SYNTH_MANIFEST)
    if picker is not None:
        record = picker.stamp | {"picks": picker.picks}
        (Path(output_dir) / "picks.json").write_text(json.dumps(record, indent=1) + "\n")
    logger.info("QualityMatching: wrote synthetic pairs and their manifest v1 to %s", manifest)
    return manifest


def synthesis_provenance(
    output_dir: Path | str, *, seed: int, dst_spacing_mm: Sequence[float] | None
) -> dict[str, Any]:
    """What produced the synthesised pairs (the manifest v1 itself stays plain).

    Per-volume realisations draw ``seed + index`` in the order the manifest lists them.
    """
    return {
        "manifest": str(Path(output_dir) / SYNTH_MANIFEST),
        "seed": int(seed),
        "per_volume_seed": "seed + index",
        "spacing_mm": None if dst_spacing_mm is None else [float(v) for v in dst_spacing_mm],
    }


def write_calibration_artifact(
    result: FitResult,
    output_dir: Path | str,
    *,
    synthesis: dict[str, Any] | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    source_spacing_mm: tuple[float, float, float] | None = None,
    acquisition_snr_delta_db: float | None = None,
    acquisition_prior_enabled: bool | None = None,
    acquisition_prior_declared: bool | None = None,
    theta0: Sequence[float] | None = None,
    pairing: str | None = None,
    paired_agreement: dict[str, float] | None = None,
    undegraded_agreement: dict[str, float] | None = None,
    seed_spread: dict[str, Any] | None = None,
    fit_policy: dict[str, Any] | None = None,
    held_out: dict[str, Any] | None = None,
) -> Path:
    """Write the auditable record of one fit. Returns the artifact path.

    Records achieved-versus-target PER ATTRIBUTE, not just the scalar residual: a
    single number hides which attribute missed and by how much. ``spacing_mm`` is the
    IMPOSED target grid and ``source_spacing_mm`` the grid it came from -- both are
    recorded so a reader can see the geometric half of the match, which no quality
    attribute reveals.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "calibration.yaml"

    chain_doc = chain_document(result.chain)
    doc: dict[str, Any] = {
        "chain": chain_doc["chain"],
        "fit": {
            "method": result.method,
            "seed": result.seed,
            "n_evals": result.n_evals,
            "residual": float(result.residual),
            "initial_residual": float(result.initial_residual),
            "gap_closed": float(result.gap_closed),
        },
        "attributes": {
            key: {
                "target": float(result.target[key]),
                "achieved": float(result.achieved.get(key, float("nan"))),
                "weight": float(result.weights[key]),
            }
            for key in result.target
        },
        # Replayable through the production twin path: degenerate ranges pin theta
        # regardless of the diffusion corruption factor, `enabled` is set, and the
        # simulator's own unconditional AWGN stage is pinned to zero so the replay
        # reproduces the fitted degradation instead of adding an unfitted 10-25 dB
        # noise draw on top of it. The block still does not choose a ROUTE: an arm
        # consuming it sets physics.digital_twin.apply_as_transform (k-space
        # datasets) or selects a VF strategy that builds the simulator itself.
        "digital_twin": chain_doc["digital_twin"],
    }
    if "status" in chain_doc:
        doc["status"] = chain_doc["status"]
    if spacing_mm is not None:
        doc["spacing_mm"] = [float(v) for v in spacing_mm]
    if source_spacing_mm is not None:
        doc["source_spacing_mm"] = [float(v) for v in source_spacing_mm]
    if pairing is not None:
        doc["pairing"] = str(pairing)
    if paired_agreement is not None:
        # The independent check. Recorded next to the residual so a reader can see
        # that a good attribute match did NOT guarantee a good reconstruction of the
        # real low-field scan -- or that it did.
        doc["paired_agreement_vs_real"] = {k: float(v) for k, v in paired_agreement.items()}
    if seed_spread is not None:
        # theta over the fit seeds: the spread is the estimand, not one fit's noise.
        doc["seed_spread"] = seed_spread
    if fit_policy is not None:
        doc["fit_policy"] = fit_policy
    if held_out is not None:
        doc["held_out"] = held_out
    if synthesis is not None:
        doc["synthesis"] = synthesis
    if undegraded_agreement is not None:
        # The comparator the chain must beat: the undegraded HQ against the same real scans.
        doc["paired_agreement_undegraded_vs_real"] = {
            k: float(v) for k, v in undegraded_agreement.items()
        }
    if acquisition_prior_enabled is not None:
        # Stamped on every run, so an arm that opted out says so in its artifact.
        doc["acquisition_prior"] = {
            "enabled": bool(acquisition_prior_enabled),
            # The raw knob; None means the source-dependent default resolved `enabled`.
            "declared": acquisition_prior_declared,
            "predicted_snr_delta_db": (
                None if acquisition_snr_delta_db is None else float(acquisition_snr_delta_db)
            ),
            "theta0": [float(t) for t in (theta0 or ())],
        }
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    logger.info(
        "QualityMatching: calibration written to %s (gap closed %.1f%%, %d evals)",
        path,
        100.0 * result.gap_closed,
        result.n_evals,
    )
    return path


def extract_hq_volume(batch: Any) -> torch.Tensor:
    """Pull the high-quality volume out of a training batch, or RAISE.

    Accepts a bare tensor or a mapping under the usual keys. Guessing wrong here
    would fit the chain against the wrong tensor and still produce a confident
    calibration, so an unrecognised batch is an error rather than a fallback.
    """
    if isinstance(batch, torch.Tensor):
        return batch
    if hasattr(batch, "get"):
        value = batch.get("target")
        if isinstance(value, torch.Tensor):
            return value
        raise ValueError(
            "QualityMatchingStrategy could not find a high-quality volume in the "
            f"batch: 'target' holds no tensor (keys: "
            f"{sorted(batch.keys()) if hasattr(batch, 'keys') else '?'})."
        )
    raise ValueError(
        f"QualityMatchingStrategy needs a tensor or mapping batch; got {type(batch)!r}."
    )


def extract_hq_header(batch: Any) -> Any:
    """The ISMRMRD header carried alongside the volume, or ``None``.

    Returns ``None`` rather than raising: whether a header is REQUIRED is
    ``match_spacing``'s decision, made in :func:`run_quality_matching`. Deciding it
    here would either force a header on quality-only arms or silently skip the
    geometric match on arms that asked for it.
    """
    if hasattr(batch, "get"):
        for key in ("header", "ismrmrd_header", "hq_header"):
            value = batch.get(key)
            if value is not None:
                return value
    return None


def _fit_volume(
    qm_config: Any,
    hq_paths: Sequence[str],
    cohort_paths: Sequence[str] | None,
) -> tuple[torch.Tensor, tuple[float, float, float], tuple[float, float, float] | None]:
    """The ``fit_volumes`` declared HQ volumes, on the imposed grid, stacked on slices.

    Each volume is put on the shared intensity unit before stacking. Returns ``(volume
    [S, H, W], source spacing, target spacing or None)``. Raises when fewer volumes exist
    than requested, or when their grids disagree after imposition: a silent truncation
    would fit against fewer subjects than the artifact claims.
    """
    from spectramr.data.reference_volume import load_reference_volume
    from spectramr.infrastructure.physics.quality_descriptors import (
        normalise_intensity,
        resample_to_spacing,
    )

    n = int(qm_config.fit_volumes)
    if len(hq_paths) < n:
        raise ValueError(
            f"fit_volumes={n} but only {len(hq_paths)} high-quality volume(s) were "
            "selected. Lower fit_volumes or widen the selection."
        )
    vols: list[torch.Tensor] = []
    spacings: list[tuple[float, float, float]] = []
    for path in hq_paths[:n]:
        ref = load_reference_volume(path)
        vols.append(ref["data"].float())
        spacings.append(ref_spacing_mm(path, ref))

    dst: tuple[float, float, float] | None = None
    if qm_config.match_spacing:
        dst = (
            tuple(qm_config.target.spacing_mm)  # type: ignore[assignment]
            if qm_config.target.spacing_mm is not None
            else measure_cohort_spacing(cohort_paths or [])
        )
        how = qm_config.spacing_resample.resolved()
        vols = [
            resample_to_spacing(v, sp, dst, **how) for v, sp in zip(vols, spacings, strict=True)
        ]

    pct = float(qm_config.intensity_percentile)
    vols = [normalise_intensity(v, pct) for v in vols]
    shapes = {tuple(v.shape[1:]) for v in vols}
    if len(shapes) != 1:
        raise ValueError(
            f"selected high-quality volumes disagree on in-plane shape {sorted(shapes)} "
            "after the grid was imposed; they cannot be stacked into one fit volume. "
            "Set fit_volumes: 1 or narrow the selection to one protocol."
        )
    return torch.cat(vols, dim=0), spacings[0], dst


def _best_accepted_fit(
    fits: Sequence[FitResult], *, min_gap_closed: float, max_residual: float | None
) -> FitResult:
    """The lowest-residual fit that passes :func:`check_fit`; raises the best fit's refusal if none does."""
    ranked = sorted(fits, key=lambda f: f.residual)
    for fit in ranked:
        try:
            check_fit(fit, min_gap_closed=min_gap_closed, max_residual=max_residual)
        except DegenerateFitError:
            continue
        return fit
    check_fit(ranked[0], min_gap_closed=min_gap_closed, max_residual=max_residual)
    raise AssertionError("unreachable: check_fit raised above")


def _theta_spread(fits: Sequence[FitResult]) -> dict[str, Any]:
    """Mean and sample sd of each severity over the fit seeds: the objective-3 estimand."""
    cols = list(zip(*[[float(link.theta) for link in f.chain.links] for f in fits], strict=True))
    return {
        "seeds": [int(f.seed) for f in fits],
        "residuals": [float(f.residual) for f in fits],
        "theta_mean": [statistics.fmean(c) for c in cols],
        "theta_sd": [statistics.stdev(c) if len(c) > 1 else 0.0 for c in cols],
    }


def run_quality_matching(
    qm_config: Any,
    hq_volume: torch.Tensor,
    *,
    hq_header: Any = None,
    hq_manifest: str | None = None,
) -> FitResult:
    """Resolve the target, impose its geometry, fit the chain, write the artifact.

    * **Geometric (imposed).** With ``match_spacing`` on, the high-quality volumes are
      resampled onto the cohort's measured voxel grid BEFORE fitting.
    * **Intensity (shared).** Every volume is put on one robust intensity unit
      (``intensity_percentile``) before any attribute is measured.
    * **Quality (fitted).** The severities are fitted so the correctly sampled volume
      matches the cohort's no-reference attributes, over ``fit_seeds`` seeds.

    The fit input is the declared high-quality selection when the arm declares one. The
    loader batch is used only for an arm with no manifest and no pairs.
    """
    from spectramr.infrastructure.physics.quality_descriptors import (
        normalise_intensity,
        read_spacing_mm,
        resample_to_spacing,
    )

    target_cfg = qm_config.target
    pct = float(qm_config.intensity_percentile)

    cohort_paths = None
    field_pairs: list[tuple[str, str]] | None = None
    held_pairs: list[tuple[str, str]] | None = None

    if target_cfg.source == "cohort":
        if target_cfg.pairing == "paired":
            # Pairs are kept so the synthesised volume can later be checked against
            # the REAL low-quality scan of the same subject.
            if target_cfg.pair_layout == "explicit":
                # Records already carry both sides (a ULF->HF restoration manifest).
                field_pairs = select_explicit_pairs(
                    target_cfg.cohort_manifest, contrast=target_cfg.contrast
                )
            else:
                # Per-field snapshots grouped by subject (a travelling-volunteer
                # cohort such as MRIxFields2026).
                field_pairs = select_field_pairs(
                    target_cfg.cohort_manifest,
                    float(target_cfg.source_field_t),
                    float(target_cfg.target_field_t),
                    contrast=target_cfg.contrast,
                )
            all_pairs = field_pairs
            if qm_config.held_out_fraction > 0.0:
                field_pairs, held_pairs = split_pairs(
                    all_pairs, qm_config.held_out_fraction, seed=fixed_seed("quality_matching_fit")
                )
            cohort_paths = [lq for _hq, lq in field_pairs]
        else:
            # Unpaired: the low-quality cohort is selected by its own field and contrast.
            cohort_paths = select_paths(
                target_cfg.cohort_manifest,
                field_t=target_cfg.target_field_t,
                contrast=target_cfg.contrast,
            )
        logger.info(
            "QualityMatching: %s target over %d cohort volumes from %s",
            target_cfg.pairing,
            len(cohort_paths),
            target_cfg.cohort_manifest,
        )

    target = resolve_target(target_cfg, cohort_paths=cohort_paths, intensity_percentile=pct)
    logger.info("QualityMatching: target resolved -> %s", target)

    pair_layout = target_cfg.pair_layout if field_pairs is not None else None
    hq_paths = hq_source_paths(
        pair_layout=pair_layout,
        field_pairs=field_pairs,
        hq_manifest=hq_manifest,
        source_field_t=target_cfg.source_field_t,
        contrast=target_cfg.contrast,
    )
    # Synthesis covers every subject, held-out ones included: the held-out set only
    # gates the agreement score, not which volumes the restorer later sees.
    synth_paths = (
        hq_source_paths(
            pair_layout=pair_layout,
            field_pairs=all_pairs,
            hq_manifest=hq_manifest,
            source_field_t=target_cfg.source_field_t,
            contrast=target_cfg.contrast,
        )
        if field_pairs is not None
        else hq_paths
    )

    # ── geometric half + fit input ──
    resample = qm_config.spacing_resample.resolved()
    src_spacing: tuple[float, float, float] | None = None
    dst_spacing: tuple[float, float, float] | None = None
    volume = hq_volume

    if hq_paths is not None:
        volume, src_spacing, dst_spacing = _fit_volume(qm_config, hq_paths, cohort_paths)
        logger.info(
            "QualityMatching: fit volume %s from %d HQ volume(s); source %s mm -> target %s mm",
            tuple(volume.shape),
            min(int(qm_config.fit_volumes), len(hq_paths)),
            src_spacing,
            dst_spacing,
        )
    else:
        if qm_config.match_spacing:
            if hq_header is None:
                raise ValueError(
                    "match_spacing is enabled but no ISMRMRD header is reachable: the batch "
                    "carried none and the arm declares no high-quality manifest or pairs. "
                    "Resampling on an assumed 1 mm default would put every synthetic volume "
                    "on the wrong grid. Point data.source.index_path at a manifest, or set "
                    "match_spacing: false and say so in metadata.note."
                )
            src_spacing = read_spacing_mm(hq_header, hq_volume)
            dst_spacing = (
                tuple(target_cfg.spacing_mm)  # type: ignore[assignment]
                if target_cfg.spacing_mm is not None
                else measure_cohort_spacing(cohort_paths or [])
            )
            volume = resample_to_spacing(hq_volume, src_spacing, dst_spacing, **resample)
        volume = normalise_intensity(volume, pct)

    # ── acquisition prior: a physics-derived warm start for the noise axis ──
    # The acquisition SAYS how the scan was taken, which predicts part of the gap; the
    # warm start puts the search in the physically plausible basin, because several
    # severity combinations can reach the same measured quality.
    theta0: list[float] | None = None
    snr_delta_db: float | None = None

    if qm_config.acquisition_prior_enabled:
        from spectramr.infrastructure.physics.acquisition_params import (
            predicted_snr_delta_db,
            read_acquisition_params,
        )
        from spectramr.infrastructure.physics.chain_warm_start import acquisition_warm_start

        if hq_paths is not None:
            hq_acq = acquisition_of_path(hq_paths[0])
        elif hq_header is not None:
            hq_acq = read_acquisition_params(hq_header)
        else:
            raise ValueError(
                "the acquisition prior is enabled but no high-quality acquisition is "
                "reachable. Declare a high-quality manifest, or set "
                "enable_acquisition_prior: false -- a guessed field strength would make the "
                "prior a fabrication."
            )

        if not cohort_paths:
            raise ValueError(
                "the acquisition prior needs the low-quality cohort's acquisition, which "
                "requires target.source='cohort'. With a literal target there is no "
                "acquisition to read the field strength from."
            )
        lq_acq = measure_cohort_acquisition(cohort_paths)

        snr_delta_db = predicted_snr_delta_db(hq_acq, lq_acq)
        theta0 = acquisition_warm_start(qm_config.physics_axes, snr_delta_db)
        logger.info(
            "QualityMatching: acquisition prior %.2f T -> %.2f T predicts "
            "%+.2f dB SNR; theta0 = %s",
            hq_acq.field_strength_t,
            lq_acq.field_strength_t,
            snr_delta_db,
            [round(t, 4) for t in theta0],
        )

    entries = chain_entries(qm_config.axes, hq_volume.device, target_cfg.contrast)
    refuse_training_people(
        entries,
        [cohort_paths or (), hq_paths, synth_paths],
        [target_cfg.cohort_manifest, hq_manifest],
    )

    # ── fit over every seed; the lowest-residual chain is the deliverable, and only it is gated ──
    seeds = [fixed_seed("quality_matching_fit") + i for i in range(int(qm_config.fit_seeds))]
    fits = [
        fit_chain(
            volume,
            axes=entries,
            target=target,
            attributes=list(target_cfg.attributes),
            theta0=theta0,
            seed=seed,
            max_evals=int(qm_config.max_evals),
            method=str(qm_config.method),
            min_gap_closed=float(qm_config.min_gap_closed),
            max_residual=qm_config.max_residual,
            gate=False,
        )
        for seed in seeds
    ]
    result = _best_accepted_fit(
        fits,
        min_gap_closed=float(qm_config.min_gap_closed),
        max_residual=qm_config.max_residual,
    )
    seed_spread = _theta_spread(fits)

    # ── paired check: does the chain reproduce the REAL low-field scan? ──
    # Scored on held-out subjects when a hold-out is declared, otherwise in-sample. The
    # undegraded comparator is scored on the same subjects: the chain must beat it.
    eval_pairs = held_pairs if held_pairs is not None else field_pairs
    agreement: dict[str, float] | None = None
    undegraded: dict[str, float] | None = None
    if eval_pairs:
        undegraded, agreement = _paired_agreement_over(
            (None, result.chain),
            eval_pairs,
            seed=fixed_seed("quality_matching_fit"),
            dst_spacing_mm=dst_spacing,
            resample=resample,
            intensity_percentile=pct,
            max_subjects=qm_config.max_synth_volumes,
        )
        logger.info("QualityMatching: paired agreement vs REAL low-field: %s", agreement)

    synth_dir = Path(qm_config.output_dir) / "synthetic"
    synth_seed = fixed_seed("quality_matching_fit")
    synthesising = bool(
        qm_config.synthesise and (synth_paths is not None or qm_config.contrast_step is not None)
    )
    picker = None
    if synthesising:
        picker = build_picker(qm_config, target, seed=synth_seed)
    if picker is not None:
        # The contrast step's volumes are named by its people file and refused one by one.
        made = [] if qm_config.contrast_step is not None else [hq_paths, synth_paths]
        picker.refuse_volumes(
            [cohort_paths or (), *made], [target_cfg.cohort_manifest, hq_manifest]
        )
    write_calibration_artifact(
        result,
        qm_config.output_dir,
        synthesis=(
            synthesis_provenance(synth_dir, seed=synth_seed, dst_spacing_mm=dst_spacing)
            | synthesis_stamp(result.chain)
            | (picker.stamp if picker is not None else {})
            if synthesising
            else None
        ),
        spacing_mm=dst_spacing,
        source_spacing_mm=src_spacing,
        acquisition_snr_delta_db=snr_delta_db,
        acquisition_prior_enabled=bool(qm_config.acquisition_prior_enabled),
        acquisition_prior_declared=qm_config.enable_acquisition_prior,
        theta0=theta0,
        pairing=target_cfg.pairing,
        paired_agreement=agreement,
        undegraded_agreement=undegraded,
        seed_spread=seed_spread,
        fit_policy={
            "intensity_percentile": pct,
            "max_residual": qm_config.max_residual,
            "min_gap_closed": float(qm_config.min_gap_closed),
            "fit_volumes": int(qm_config.fit_volumes),
            "spacing_resample": resample if dst_spacing is not None else None,
        },
        held_out={
            "fraction": float(qm_config.held_out_fraction),
            "fit_pairs": len(field_pairs) if field_pairs is not None else None,
            "scored_pairs": len(eval_pairs) if eval_pairs else 0,
            "scope": "held_out" if held_pairs is not None else "in_sample",
        },
    )

    # Turn the calibration into an actual dataset. Without this the fit is a number in a
    # YAML and the downstream restoration arm has nothing to read.
    if synthesising:
        synthesise_pairs(
            result.chain,
            synth_paths or [],
            synth_dir,
            seed=synth_seed,
            dst_spacing_mm=dst_spacing,
            resample=resample,
            max_volumes=qm_config.max_synth_volumes,
            picker=picker,
            contrast_step=qm_config.contrast_step,
        )
    elif qm_config.synthesise:
        raise ValueError(
            "synthesise is enabled but the arm declares no high-quality volumes (no "
            "manifest and no pairs), so there is nothing to degrade. Point "
            "data.source.index_path at a manifest, or set synthesise: false if the "
            "calibration alone is the deliverable."
        )
    return result


class QualityMatchingStrategy(ReconstructionTrainingStrategy):
    """Fit a compounded degradation chain to a measured quality target.

    A frozen-parameter orchestrator: it LEARNS NOTHING. The fit runs once, on the
    first batch (the earliest point at which real volumes are available), and the
    deliverable is the calibration artifact rather than a checkpoint. Every
    subsequent step is a no-op returning an exactly-zero, differentiable loss so the
    harness's backward/step cycle stays valid while no parameter moves.
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="quality_matching",
        workflows=None,
        lifecycle_stage=None,
    )

    #: Loss ownership (issue #1918). Terminates in `return {"loss_total": self._zero_loss()}` -- it computes no
    #: loss at all and folds nothing.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    _policy: PolicyObjective | None = None  # set only for the arm that trains the picker

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        policy_cfg = getattr(self.config.training, "degradation_policy", None)
        self._fit_result: FitResult | None = None
        if policy_cfg is not None:
            if getattr(self.config.training, "quality_matching", None) is not None:
                raise ValueError(
                    "set training.quality_matching (make pairs) or training.degradation_policy "
                    "(train the picker), not both"
                )
            self._policy = PolicyObjective(policy_cfg, self.env.generator)
            return
        self._qm_config = require_quality_matching_config(self.config)
        logger.info(
            "QualityMatchingStrategy: axes=%s, method=%s, budget=%d evals, "
            "min_gap_closed=%.2f, target source=%s",
            [a if isinstance(a, str) else a.model for a in self._qm_config.axes],
            self._qm_config.method,
            self._qm_config.max_evals,
            self._qm_config.min_gap_closed,
            self._qm_config.target.source,
        )

    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, float]:
        if self._policy is not None:
            self._policy.target_batch = target_batch
        return super().validation_step(input_batch, target_batch, **kwargs)

    def _validation_forward(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        if self._policy is not None:
            return self._policy.predict(input_batch)
        return super()._validation_forward(input_batch, batch_context, **kwargs)

    def _validation_witnesses(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_context: Any
    ) -> dict[str, float]:
        return {} if self._policy is None else dict(self._policy.scores)

    @property
    def fit_result(self) -> FitResult | None:
        """The completed fit, or ``None`` before the first batch."""
        return self._fit_result

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: torch.Tensor,
        batch_context: dict[str, Any],
        batch_data: Any,
    ) -> torch.Tensor:
        """The objective is exactly zero; answering here keeps validation from running the fit."""
        return torch.zeros((), device=target_batch.device)

    def _zero_loss(self) -> torch.Tensor:
        """An exactly-zero loss that is still differentiable w.r.t. the model.

        A bare ``torch.zeros(())`` has no grad_fn, so ``backward()`` would raise.
        Summing the parameters and multiplying by zero keeps the graph intact and
        yields exactly-zero gradients -- nothing moves, and nothing crashes.
        """
        params = [p for p in self.env.generator.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), requires_grad=True)
        return sum(p.sum() for p in params) * 0.0

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if self._policy is not None:
            return self._policy.losses(input_batch, target_batch)
        if self._fit_result is None:
            # The HQ volume is the prepared target; the loader's batch carries the header.
            batch = kwargs.get("batch", input_batch)
            volume = extract_hq_volume(batch if target_batch is None else target_batch)
            # Metrics take [S, H, W]; a [B, C, H, W] batch collapses to slices.
            if volume.dim() == 4:
                volume = volume.abs().mean(dim=1)
            result = run_quality_matching(
                self._qm_config,
                volume,
                hq_header=extract_hq_header(batch),
                # The arm's own HQ manifest: the fallback source of voxel geometry
                # when the dataset drops the header during collation.
                #
                # Canonical `data.source.index_path`, read DIRECTLY. This was
                # `getattr(self.config.data, "index_path", None)` -- a string-keyed
                # read of a name that folded to `data.source.index_path`, so it
                # returned None for every arm, including arms declaring a real
                # manifest. That did not degrade quietly: the comment at the
                # `match_spacing` resolution below records that most datasets drop
                # the ISMRMRD header during collation, making this the USUAL path,
                # so the arm hit `raise ValueError(...)` telling it to "point
                # data.index_path at a manifest" -- which it had already done.
                # `synthesise` hit the same wall. `source` has a default_factory,
                # so the block is always present and a defensive getattr buys
                # nothing (non-negotiable #1: read the canonical path, fail loud).
                hq_manifest=self.config.data.source.index_path,
            )
            self._fit_result = result
            logger.info(
                "QualityMatching: chain fitted -> %s (gap closed %.1f%%)",
                [(link.axis, round(link.theta, 4)) for link in result.chain.links],
                100.0 * result.gap_closed,
            )
        return {"loss_total": self._zero_loss()}
