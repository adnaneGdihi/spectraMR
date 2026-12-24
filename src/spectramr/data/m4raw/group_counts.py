"""Per-unit counts of an M4Raw repetition split (files, groups, patients, contrasts) for the run
provenance record, read from the in-memory groups."""

from __future__ import annotations

from typing import Any


class M4RawGroupCounts:
    """``provenance_counts`` over ``_groups``."""

    def provenance_counts(self) -> dict[str, Any]:
        """Per-unit counts for the run provenance record.

        The hook ``provenance.describe_dataloader`` looks for. It answers "did
        all my data arrive?" in the units the *user* has -- files on disk and
        patients -- rather than the patch/batch units a DataLoader speaks. For
        this corpus the chain is ``1024 files -> 384 groups (128 patients x 3
        contrasts)``, so a record carrying only ``batches=768`` cannot separate
        a correct run from a 25 % load failure.

        Cheap by construction: this walks ``self._groups``, which is metadata
        already in memory, and opens no HDF5 file (non-negotiable 9).

        Keys:

        ``groups``
            (patient, contrast) groups. One per ``__getitem__`` on the
            per-group index, where it equals ``__len__``; under
            ``slice_level_records`` several records share a group and the
            record count is published separately as ``slice_records``.
        ``patients``
            Distinct ``patient_id``. Deliberately *not* named ``subjects``:
            torchio's ``Queue.num_subjects`` counts index entries (groups, 384
            here) and two different numbers must never share one name.
        ``files``
            Distinct HDF5 paths in the index, deduplicated across ``paths`` /
            ``source`` / ``target``. All three are read because a
            federated-pair record carries real files in **both** ``source`` and
            ``target``; the ``rec.get("source") or rec.get("target")`` idiom at
            ``_attach_shape_metadata`` takes only the first non-empty list and
            would undercount exactly those records, by half.
        ``per_contrast``
            Groups per contrast -- not files, and one entry per pair rather
            than per side; federated records key off ``target_contrast``.
        ``files_per_contrast``
            Distinct files per contrast, deduplicated exactly as ``files`` is,
            and attributed **per side**: a federated pair contributes its
            ``source`` files to ``source_contrast`` and its ``target`` files to
            ``target_contrast``, so the same T1 group paired against both T2 and
            FLAIR is counted once, under T1.

            This is the key that makes M4Raw's repetition asymmetry visible in a
            run record (#1392). ``per_contrast`` counts *groups*, so a uniform
            ``{T1: 30, T2: 30, FLAIR: 30}`` is what a 3/3/2-repetition split
            looks like from there -- it cannot distinguish 90 files from 80.
            ``files_per_contrast`` reads ``{T1: 90, T2: 90, FLAIR: 60}`` and
            states the difference. It matters because the NEX target is an
            average over a group's repetitions: a FLAIR target averages 2 and a
            T1/T2 target averages 3, so the input's own noise persists in its
            target at 1/2 rather than 1/3, and leave-one-out
            (``nex_target_exclude_input``) is structurally impossible for FLAIR
            (:data:`_MIN_REPS_FOR_LOO`).

            ``sum(files_per_contrast.values()) == files`` holds in both index
            shapes; a divergence means a record carried files under neither
            contrast key and is a defect, not a rounding artefact.

            The older ``per_contrast`` is retained rather than renamed so run
            records written before this key stay readable side by side.
        ``slice_records``
            Only under ``slice_level_records``: ``len(self.index)``, the slice
            count the loader serves (#1757). ``groups`` keeps counting groups,
            so the two are never confused for one another.
        """
        patients: set[str] = set()
        files: set[str] = set()
        per_contrast: dict[str, int] = {}
        # Sets, not counters: the same T1 source group is paired against every
        # other contrast, so a federated index visits its files once per pair.
        files_by_contrast: dict[str, set[str]] = {}
        # Group-level counts are taken once per group. Slice records carry
        # ``group_index``; a per-group record is its own group (its position).
        seen_groups: set[int] = set()
        for position, record in enumerate(self._groups):
            group_id = int(record.get("group_index", position))
            first_of_group = group_id not in seen_groups
            seen_groups.add(group_id)
            patient_id = record.get("patient_id")
            if patient_id is not None:
                patients.add(str(patient_id))
            for key in ("paths", "source", "target"):
                for path in record.get(key) or ():
                    files.add(str(path))
            # Exactly one of these is present per record shape, and both are
            # non-empty strings, so ``or`` is safe here -- unlike the path
            # lists above, where it silently drops a populated second list.
            contrast = record.get("contrast") or record.get("target_contrast")
            if contrast is not None and first_of_group:
                per_contrast[str(contrast)] = per_contrast.get(str(contrast), 0) + 1
            # Per SIDE. ``paths``/``target`` belong to the record's own
            # contrast; ``source`` belongs to ``source_contrast``. A record that
            # declares neither is left OUT rather than folded into an arbitrary
            # bucket -- the sum invariant in the docstring is then what reports
            # it, instead of a plausible-looking wrong number.
            for key, contrast_key in (
                ("paths", "contrast"),
                ("target", "target_contrast"),
                ("source", "source_contrast"),
            ):
                side_contrast = record.get(contrast_key)
                if side_contrast is None:
                    continue
                bucket = files_by_contrast.setdefault(str(side_contrast), set())
                for path in record.get(key) or ():
                    bucket.add(str(path))
        counts: dict[str, Any] = {
            "groups": len(seen_groups),
            "patients": len(patients),
            "files": len(files),
            "per_contrast": dict(sorted(per_contrast.items())),
            "files_per_contrast": {
                contrast: len(paths) for contrast, paths in sorted(files_by_contrast.items())
            },
        }
        if self.slice_level_records:
            counts["slice_records"] = len(self._groups)
        return counts
