"""Quantitative-map records against their declaration: whether a record's ``input_paths`` are the
declared target maps, the construction-time check of ``quantitative.input_source``, the b-values a
diffusion record carries, and the maps a fit reads beside its images."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, get_args

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.config.schemas.data.modality_maps import QuantitativeInputMap

__all__ = ["INPUT_MAP_KEYS", "check_input_source", "input_map_paths", "record_b_values"]

#: ``quantitative.input_maps`` entry -> its batch key; the bare name is a target map's.
INPUT_MAP_KEYS: dict[str, str] = {n: f"input_map_{n}" for n in get_args(QuantitativeInputMap)}


def input_map_paths(record: dict[str, Any], names: list[str]) -> dict[str, str]:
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


def record_b_values(record: dict[str, Any]) -> list[float] | None:
    """The record's ``b_values`` (s/mm², one per volume of ``input_paths``), or None without them.

    They live in the record because node-local staging copies the images without their
    ``.bval`` files, and each volume of a series can have its own file.
    """
    declared = record.get("b_values")
    if declared is None:
        return None
    values = [float(b) for b in declared]
    if not values or not all(math.isfinite(b) and b >= 0 for b in values):
        raise ValueError(
            f"Quantitative record {record.get('subject_id')!r}: b_values must be finite and "
            f">= 0 s/mm^2, got {declared}."
        )
    return values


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
