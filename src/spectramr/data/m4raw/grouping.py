"""Anatomy grouping for the M4Raw repetition dataset: repetition groups per scan, the single-contrast
index or the cross-contrast pairs, and the construction-time refusals over the groups."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectramr.data.index.m4raw_identity import (
    group_by_repetition,
    path_group_key,
)
from spectramr.data.m4raw.constants import _FEDERATED_SOURCE_CONTRAST

logger = logging.getLogger(__name__)


class M4RawGrouping:
    """Builds ``_groups`` from the split's files."""

    def _configure_groups(self, h5_files: list[Path], single_contrast: bool) -> None:
        """Group the files by repetition, pair or index them, and refuse what the groups cannot serve."""
        # Build groups: base_stem → sorted list of rep paths (as strings for pickle safety)
        # BUG FIX: Store paths as strings to avoid Path object pickling issues with TorchIO Queue
        raw_groups = group_by_repetition(h5_files)

        if single_contrast:
            # Single-contrast mode: each contrast group = one sample
            # No cross-contrast pairing (T1→T2). Each contrast trained independently.
            single_index = self._build_single_contrast_index(raw_groups)
            self._federated_pairs = []  # Not used in single_contrast mode
            self._groups: list[dict[str, Any]] = [
                {
                    "paths": [str(p) for p in entry["paths"]],
                    "contrast": entry["contrast"],
                    "patient_id": entry["patient_id"],
                }
                for entry in single_index
            ]
        else:
            # Cross-contrast mode: pair the source contrast with each target contrast.
            self._federated_pairs = self._build_federated_pairs(
                raw_groups, source=self.source_contrast, targets=self.target_contrasts
            )

            # DEBUG: Log first path before conversion to detect corruption
            if self._federated_pairs and self._federated_pairs[0]["target"]:
                first_path = self._federated_pairs[0]["target"][0]
                logger.debug(
                    f"[M4Raw __init__] First target group[0] PATH BEFORE string conversion: {first_path}"
                )

            # We will use the federated pairs as the source of truth for length and indexing
            self._groups: list[dict[str, Any]] = [
                {
                    "source": [str(p) for p in pair["source"]],
                    "target": [str(p) for p in pair["target"]],
                    "patient_id": pair["patient_id"],
                    "target_contrast": pair["target_contrast"],
                }
                for pair in self._federated_pairs
            ]

        # DEBUG: Log first stored string path to verify storage
        if self._groups:
            g0 = self._groups[0]
            if single_contrast:
                first_str = g0["paths"][0] if g0.get("paths") else "Empty"
                logger.debug(
                    f"[M4Raw __init__] Single-contrast mode: first group paths[0]: {first_str}"
                )
            else:
                first_str = g0["target"][0] if g0.get("target") else "Empty"
                logger.debug(
                    f"[M4Raw __init__] Cross-contrast mode: first group target[0]: {first_str}"
                )
            logger.debug(
                f"[M4Raw __init__] _groups id: {id(self._groups)}, _groups[0] id: {id(g0)}"
            )

        # Leave-one-out needs >= _MIN_REPS_FOR_LOO reps in EVERY group it will
        # serve; refuse here, before any GPU time, rather than at the first
        # short group mid-epoch (or -- the #695 shape -- never).
        self._refuse_undersized_loo_groups()
        self._refuse_groups_without_an_alternate()
        self._refuse_heldout_repetitions()
        # The same for the precomputed coil maps: every group's file must exist now, not when
        # the first affected sample is drawn.
        if self._coil_maps is not None:
            self._coil_maps.refuse_absent_maps(
                Path(g["paths"][0]).stem for g in self._groups if g.get("paths")
            )

    @property
    def index(self) -> list[dict[str, Any]]:
        """The index records — the SSOT for ``__len__`` / ``__getitem__``.

        One per (patient, contrast) group by default; one per (group, slice)
        under ``slice_level_records`` (each then carries ``slice_index``).

        Exposed so :meth:`queue_guards.filter_patch_compatible_subjects`
        can read each record's ``shape`` (no-voxel fast path) and prune in place
        via the setter without materialising any subject. See F1.
        """
        return self._groups

    @index.setter
    def index(self, value: list[dict[str, Any]]) -> None:
        self._groups = value

    @staticmethod
    def _build_single_contrast_index(
        groups_list: list[list[Path]],
    ) -> list[dict]:
        """Create one entry per contrast group (no cross-contrast pairing).

        Each entry contains all repetition paths for ONE contrast of ONE patient.
        Used for contrast-agnostic training where each contrast is treated
        independently.

        Args:
            groups_list: List of Path lists from group_by_repetition.

        Returns:
            List of dicts with keys:
                - ``paths``: list of repetition file paths for this contrast
                - ``contrast``: contrast name (T1, T2, FLAIR, etc.)
                - ``patient_id``: patient identifier
        """
        entries = []
        for group in groups_list:
            if not group:
                continue
            stem = path_group_key(group[0])
            parts = stem.split("_")
            if len(parts) >= 2:
                patient_id = parts[0]
                contrast = parts[1].upper()
            else:
                patient_id = stem
                contrast = "UNKNOWN"
            entries.append(
                {
                    "paths": group,
                    "contrast": contrast,
                    "patient_id": patient_id,
                }
            )
        entries.sort(key=lambda x: f"{x['patient_id']}_{x['contrast']}")
        return entries

    @staticmethod
    def _build_federated_pairs(
        groups_list: list[list[Path]],
        source: str = _FEDERATED_SOURCE_CONTRAST,
        targets: frozenset[str] | None = None,
    ) -> list[dict]:
        """Pair the source contrast with each target contrast from the grouped list.

        Args:
            groups_list: List of Path lists from group_by_repetition.
            source: Source contrast; patients without it are skipped.
            targets: Target contrasts; ``None`` pairs every other contrast.

        Returns:
            List of dicts {"source": [...T1 paths...], "target": [...Target paths...], "patient_id": str, "target_contrast": str, "source_contrast": "T1"}.
        """
        # Catalog groups by PatientID and Contrast
        inventory = {}
        for group in groups_list:
            if not group:
                continue
            # E.g., baseline stem: "2022091411_FLAIR" -> Patient: "2022091411", Contrast: "FLAIR"
            stem = path_group_key(group[0])
            parts = stem.split("_")
            if len(parts) >= 2:
                patient_id = parts[0]
                contrast = parts[1].upper()
                if patient_id not in inventory:
                    inventory[patient_id] = {}
                inventory[patient_id][contrast] = group
            else:
                # Fallback if the naming convention is violated
                patient_id = stem
                contrast = "UNKNOWN"
                if patient_id not in inventory:
                    inventory[patient_id] = {}
                inventory[patient_id][contrast] = group

        federated_pairs = []
        for patient_id, contrasts in inventory.items():
            if source not in contrasts:
                continue

            source_group = contrasts[source]
            for contrast_name, target_group in contrasts.items():
                if contrast_name == source or (
                    targets is not None and contrast_name not in targets
                ):
                    continue
                federated_pairs.append(
                    {
                        "source": source_group,
                        "target": target_group,
                        "patient_id": patient_id,
                        "target_contrast": contrast_name,
                        # Both sides name their own contrast. Without this the
                        # source files are attributable only by re-parsing the
                        # filename, and a reader that keyed them off
                        # ``target_contrast`` instead would file every T1
                        # repetition under T2/FLAIR.
                        "source_contrast": source,
                    }
                )

        # Sort for deterministic ordering
        federated_pairs.sort(key=lambda x: f"{x['patient_id']}_{x['target_contrast']}")
        return federated_pairs
