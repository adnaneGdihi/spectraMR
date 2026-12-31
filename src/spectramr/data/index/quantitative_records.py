"""Quantitative-map records against their declaration: whether a record's ``input_paths`` are the
declared target maps, the construction-time check of ``quantitative.input_source``, the phase of
complex images, and the maps a fit reads beside its images."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.config.schemas.data.map_names import QuantitativeInputMap

__all__ = [
    "INPUT_MAP_KEYS",
    "UNMEASURED",
    "check_input_source",
    "input_map_paths",
    "phase_paths",
    "with_phase",
]

#: ``quantitative.input_maps`` entry -> its batch key; the bare name is a target map's.
INPUT_MAP_KEYS: dict[str, str] = {n: f"input_map_{n}" for n in get_args(QuantitativeInputMap)}


#: What a voxel without a finite value reads, where 0 is a measurement: no measured offset reaches
#: this water line (ppm), so the solver marks the voxel invalid.
UNMEASURED = {"input_map_shift": 1e6}


def input_map_paths(record: dict[str, Any], names: Sequence[str]) -> dict[str, str]:
    """``{batch key: file}`` of the maps a fit reads. They sit under ``map_paths``, as the targets
    do, so node-local staging copies them.

    Raises:
        KeyError: when the record names no file for one of them.
    """
    paths = record.get("map_paths") or {}
    if missing := [n for n in names if not paths.get(n)]:
        raise KeyError(
            f"Quantitative record {record.get('subject_id')!r} has no map_paths.{missing[0]}, "
            "which quantitative.input_maps declares."
        )
    return {INPUT_MAP_KEYS[n]: str(paths[n]) for n in names}


def phase_paths(record: dict[str, Any], holds: str) -> list[str]:
    """The phase files of a record's images under ``quantitative.input_holds: complex``, else none.

    Raises:
        ValueError: when the record does not list one per input path.
    """
    if holds != "complex":
        return []
    paths = [str(p) for p in record.get("phase_paths") or []]
    if len(paths) != len(record.get("input_paths") or []):
        raise ValueError(
            f"Quantitative record {record.get('subject_id')!r} lists {len(paths)} phase_paths for "
            f"{len(record.get('input_paths') or [])} input_paths, and quantitative.input_holds: "
            "complex needs one each."
        )
    return paths


def with_phase(magnitude: torch.Tensor, phase: torch.Tensor, subject: str) -> torch.Tensor:
    """``(2C, X, Y, Z)``, real and imaginary parts in turn, of ``magnitude`` and ``phase (C, X, Y, Z)``.

    Raises:
        ValueError: when the shapes differ or the phase cannot be in radians.
    """
    if phase.shape != magnitude.shape:
        raise ValueError(
            f"Quantitative record {subject!r}: the phase has shape {tuple(phase.shape)} and the "
            f"magnitude {tuple(magnitude.shape)}."
        )
    low, high = phase.aminmax()
    if not (largest := max(-float(low), float(high))) <= 2.01 * math.pi:
        raise ValueError(
            f"Quantitative record {subject!r}: the phase reaches {largest:g}: store it in radians."
        )
    size, angle = magnitude.float(), phase.float()
    images = size.new_empty((2 * len(size), *size.shape[1:]))
    real, imaginary = images[0::2], images[1::2]
    torch.cos(angle, out=real).mul_(size)
    torch.sin(angle, out=imaginary).mul_(size)
    return images


def _declared_map_paths(record: dict[str, Any], target_maps: list[str]) -> list[str]:
    """The record's map paths for ``target_maps``, normalised for compare."""
    map_paths = record.get("map_paths") or {}
    return [str(Path(map_paths[m])) for m in target_maps if m in map_paths]


def _input_is_the_maps(record: dict[str, Any], target_maps: list[str]) -> bool:
    """True when ``input_paths`` is the same *set of files* as the declared maps.

    ``scripts/data/build_nist_mrf_manifest.py`` writes records this way on
    purpose (the stacked parameter maps ARE the generative model's data), so
    the condition is a legitimate mode -- but it is also what makes ``input``
    and ``target`` the same tensor, which is the identity for any arm that
    means to *predict* the maps. It is declared, never inferred; see
    ``QuantitativeConfigSchema.input_source``.

    Compared as a multiset, deliberately. The question is whether the inputs
    are the same files as the maps, not whether two channel axes happen to
    agree: ``input`` is ordered by ``input_paths`` (the order the generator was
    invoked with) while ``target`` is ordered by ``target_maps`` (which an arm
    sets to match its consumer -- ``[pd, t1, t2]`` for the Bloch manifold's
    (M0, T1, T2) coordinates). An ordered compare would make a correct arm
    unconstructible because of how someone invoked a script on the cluster.
    """
    declared = _declared_map_paths(record, target_maps)
    if len(declared) != len(target_maps):
        return False
    return sorted(str(Path(p)) for p in record.get("input_paths", [])) == sorted(declared)


def check_input_source(
    config: QuantitativeConfigSchema, index: list[dict[str, Any]], target_maps: list[str]
) -> None:
    """Enforce the declared ``input_source`` against the actual index.

    The declaration is the arm's claim about what ``input_paths`` are; this
    is where the claim meets the manifest. Both directions are errors: a
    ``contrasts`` arm whose inputs ARE the maps would train the identity,
    and a ``maps`` arm whose inputs are something else is not modelling the
    map distribution it says it is.

    O(N) over the whole index, once per construction (so twice per run,
    train and val). Measured at ~180 ms per 10k records, ~1.7 s per 100k —
    one-off startup cost, but worth knowing because the BIDS globber path
    of ``build_quantitative_index`` puts no bound on N.
    """
    declared = config.input_source
    if declared is None:
        raise ValueError(
            "QuantitativeMapDataset requires quantitative.input_source to "
            "be declared ('contrasts' or 'maps'); got None. The schema "
            "validator normally catches this at load time."
        )
    want_self_paired = declared == "maps"
    offenders = [
        record.get("subject_id", f"record-{i}")
        for i, record in enumerate(index)
        if _input_is_the_maps(record, target_maps) is not want_self_paired
    ]
    if not offenders:
        return
    shown = offenders[:10]
    more = f" (+{len(offenders) - len(shown)} more)" if len(offenders) > len(shown) else ""
    if want_self_paired:
        detail = (
            "input_source='maps' claims every record's input_paths ARE the "
            f"target maps {target_maps}, but these records' input_paths are "
            "something else. Either the manifest is not a maps-style "
            "manifest, or the arm means input_source='contrasts'."
        )
    else:
        detail = (
            "input_source='contrasts' claims input_paths are weighted "
            "images the maps are predicted from, but these records' "
            f"input_paths are exactly the target maps {target_maps} -- so "
            "input and target would be the same tensor and the arm would "
            "train the identity. Declare input_source='maps' if that is a "
            "generative arm, or point input_paths at real contrasts."
        )
    raise ValueError(
        f"{len(offenders)} of {len(index)} quantitative records disagree "
        f"with the declared input_source. {detail}\n  " + "\n  ".join(str(o) for o in shown) + more
    )
