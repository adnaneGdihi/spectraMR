"""The contrast of a record: its filename token, its index and its field strength."""

from __future__ import annotations

import re
from typing import Any

import torch

CONTRAST_PATTERN = re.compile(r"_(T1w|T2w|T1|T2|FLAIR|DWI|PD)_", re.IGNORECASE)


CANONICAL_CONTRASTS = ["T1w", "T2w", "FLAIR", "DWI", "PD", "unknown"]


CONTRAST_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CONTRASTS)}


# Upper-cased matched token -> canonical label. Kept in lockstep with
# CONTRAST_PATTERN: returning the raw ``.upper()`` token ("T1W"/"T2W") misses the
# mixed-case CONTRAST_TO_IDX / PHYSICS_REGISTRY keys and silently relabels the
# scan as "unknown" (CLAUDE.md pitfall #16 facade / #9 silent mislabel).
_TOKEN_TO_CANONICAL = {
    "T1W": "T1w",
    "T1": "T1w",
    "T2W": "T2w",
    "T2": "T2w",
    "FLAIR": "FLAIR",
    "DWI": "DWI",
    "PD": "PD",
}


def extract_contrast_from_filename(filename: str) -> str:
    """Extract MRI contrast from filename.

    Args:
        filename: Filename like 'sub-0015_FLAIR_slice084.npy'

    Returns:
        Contrast string (T1w, T2w, FLAIR, DWI, PD) or 'unknown'
    """
    match = CONTRAST_PATTERN.search(filename)
    if not match:
        return "unknown"
    # Canonicalize to the CONTRAST_TO_IDX / PHYSICS_REGISTRY case (T1/T2 aliases
    # fold to T1w/T2w). Direct index (not .get) so a pattern token missing from
    # the map fails loud instead of silently mislabelling (pitfall #9).
    return _TOKEN_TO_CANONICAL[match.group(1).upper()]


def resolve_contrast_idx(
    record: dict[str, Any], contrast_map: dict[str, int] | None
) -> torch.Tensor | None:
    """Map a record's ``contrast`` string to a long ``contrast_idx`` tensor.

    Used by the ``nifti_paired`` path so FiLM / contrast-guidance conditioning
    actually fires: ``GeoMambaUNet.forward`` and the latent-diffusion generator
    default to contrast 0 when ``contrast_idx`` is absent — a silent single-token
    collapse that turned every contrast-conditioned ULF→HF arm into a
    contrast-agnostic one (pitfall #16 facade).

    Args:
        record: One dataset record; must carry ``contrast`` when ``contrast_map``
            is configured.
        contrast_map: Per-arm ``data.multi_contrast.contrast_map`` (contrast name →
            embedding index). ``None`` or empty turns the feature off.

    Returns:
        A scalar ``torch.long`` tensor, or ``None`` when no map is configured.

    Raises:
        ValueError: ``contrast_map`` is set but the record has no ``contrast``, or
            the contrast is not in the map. Never silently falls back (pitfall #9).
    """
    if not contrast_map:
        return None
    contrast = record.get("contrast")
    if contrast is None:
        raise ValueError(
            "contrast_map is configured but record has no 'contrast' field "
            f"(record keys: {sorted(record)}). A contrast-conditioned arm needs "
            "the manifest to carry per-record contrast tags."
        )
    if contrast not in contrast_map:
        raise ValueError(
            f"contrast {contrast!r} is not in contrast_map "
            f"{sorted(contrast_map)}. Add it to data.multi_contrast.contrast_map "
            "or exclude it via data.contrasts — refusing to silently stamp "
            "contrast 0 (pitfall #9)."
        )
    return torch.tensor(int(contrast_map[contrast]), dtype=torch.long)


def resolve_field_strength(value: float | None) -> torch.Tensor | None:
    """Coerce a config field strength (Tesla) into a scalar float tensor, or None.

    Used by the ``nifti_paired`` path so field-conditioned ULF→HF strategies
    fire instead of raising on a missing ``field_strength_target`` key.
    ``ulf_dps``, ``monotone_field``, ``field_conditioned_inr``,
    ``generative_refiner`` and ``ulf_redegrad_tta`` read
    ``batch['field_strength_target']`` directly (their own errors say "set
    data.expose_field_strength_target"); the ``mrixfields`` dataset stamps it
    per-record, but ``nifti_paired`` never did — so those methods were unrunnable
    on the paired-ULF data (pitfall #16, in the "blocks the whole cohort" sense).

    A fixed 64mT→3T paired translation has a CONSTANT target field, so the value
    comes from config (``data.mrixfields_target_field``), not the manifest.

    Args:
        value: The field strength in Tesla, or ``None`` to disable the feature.

    Returns:
        A 0-dim ``torch.float32`` tensor, or ``None`` when ``value`` is ``None``.

    Raises:
        ValueError: ``value`` is non-positive — a field strength cannot be 0 or
            negative Tesla; refuse to fabricate one (pitfall #9).
    """
    if value is None:
        return None
    v = float(value)
    if v <= 0.0:
        raise ValueError(
            f"field strength must be a positive Tesla value; got {value!r}. "
            "Set data.mrixfields_target_field (e.g. 3.0) — refusing to stamp a "
            "non-physical field (pitfall #9)."
        )
    return torch.tensor(v, dtype=torch.float32)
