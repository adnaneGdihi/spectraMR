"""Repetition-split M4Raw triplets: input and target are two independent acquired repetitions.

M4Raw acquires every contrast more than once. Feeding one repetition as the input and an
independent one as the target makes the target's noise independent of everything the model
sees, so a loss against it estimates the true error plus a constant (Noise2Noise), and a
power-domain version corrects the magnitude bias exactly (``qmap_rep_split``).

The registered triplet (``M4RawTripletDataset``) supplies the subjects, valid slices and
protocols. Each raw repetition is moved into the T1 frame with the rigid fit its contrast's
registered average recorded (``registration_shift_px``, ``registration_slice_offset``;
rotation is never applied there either), so no second registration job is needed.
Repetitions of one contrast are taken as mutually aligned; residual inter-repetition motion
adds a constant shared by every model under comparison.
"""

from __future__ import annotations

from pathlib import Path

from spectramr.data.m4raw.triplet_index import M4RawTripletIndex
from spectramr.data.m4raw_noise_units import root_attrs, scan_noise_power
from spectramr.data.plane_spec.contrastive_views import CONTRASTS


def _fit(path: Path) -> tuple[tuple[float, float], int]:
    """The in-plane shift and slice offset a registered average recorded; none for T1."""
    attrs = root_attrs(path)
    shift = attrs.get("registration_shift_px")
    offset = attrs.get("registration_slice_offset")
    if shift is None:
        return (0.0, 0.0), 0
    return (float(shift[1]), float(shift[2])), int(offset)


class M4RawRepetitionTripletIndex:
    """Subjects with two repetitions of each contrast, their rigid fits and noise fits.

    Args:
        t2_root, flair_root: the registration trees, as for ``M4RawTripletDataset``.
        raw_root: the acquired tree holding ``<subject>_<contrast><NN>.h5`` repetitions.
        split: split directory under every root.
        deterministic: pair the first two repetitions (validation) instead of a random
            pair per item (training).
    """

    def __init__(
        self, t2_root: Path, flair_root: Path, raw_root: Path, split: str, *, deterministic: bool
    ) -> None:
        base = M4RawTripletIndex(t2_root, flair_root, split)
        raw = Path(raw_root) / split
        self.deterministic = deterministic
        self.excluded = dict(base.excluded)
        self._protocol = base._protocol
        self._reps: dict[str, list[list[Path]]] = {}
        self._fits: dict[str, list[tuple[tuple[float, float], int]]] = {}
        self._sigma2: dict[Path, float] = {}
        for subject, paths in base._files.items():
            reps = [sorted(raw.glob(f"{subject}_{c}0[1-9].h5")) for c in CONTRASTS]
            short = [c for c, r in zip(CONTRASTS, reps, strict=True) if len(r) < 2]
            if short:
                self.excluded[subject] = f"fewer than two repetitions of {short}"
                continue
            self._reps[subject] = reps
            self._fits[subject] = [_fit(p) for p in paths]
            for path in (p for r in reps for p in r):  # once here, it pickles into workers
                self._sigma2[path] = scan_noise_power(path)
        self.records = [(s, i) for s, i in base.records if s in self._reps]
        if not self.records:
            raise FileNotFoundError(f"no subject with two repetitions of each contrast under {raw}")

    def split_records(self) -> list[dict]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return [{"subject_id": s, "file_id": s, "slice": i} for s, i in self.records]

    def __len__(self) -> int:
        return len(self.records)
