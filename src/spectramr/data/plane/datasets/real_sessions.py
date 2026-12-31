"""Measured multi-contrast sessions, one person and slice an item, with the keys a simulated
session has and no tissue truth.

Each contrast is one repetition's k-space on the equispaced or random columns of the arm, its
reference the phase-aligned average of the other repetitions (itself noisy), and its own intensity
scale under the run's NormalizationPlan. The coil maps are those of one contrast, from the M4Raw
map store or its estimator. Contrasts are not registered; their shift is reported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS
from spectramr.core.scan_faults import fault_vectors
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.index.real_sessions import FOV_KEY, Session, protocol_values
from spectramr.data.m4raw.reads import _load_kspace, _read_kspace_shape
from spectramr.data.m4raw.refusals import M4RawRefusals
from spectramr.data.m4raw_registration import estimate_shift
from spectramr.data.nex_averaging import average_reps
from spectramr.data.plane.datasets._measured_session import measured_session_item
from spectramr.data.plane.datasets._scanner_twin_lines import sampled_lines
from spectramr.data.plane.datasets._scanner_twin_targets import unit_coils
from spectramr.data.session_slots import vector_row
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["TRUTH_KEYS", "RealSessionDataset", "file_records"]

#: What a simulated session knows and a measured one does not: each is stamped ``has_<name>`` False.
TRUTH_KEYS = (
    "t1_ms", "t2_ms", "pd", "adc", "lesion_mask", "error_b0_hz", "error_b1", "error_delay_us",
    "error_motion", "error_faults", "motion_path",
)  # fmt: skip


def file_records(sessions: Sequence[Session]) -> list[dict[str, Any]]:
    """One split record per file of ``sessions``. ``file_id`` is the real path, so one file is
    one file under any subject name or link."""
    return [
        {"subject_id": s.subject, "file_id": str(p.resolve())}
        for s in sessions
        for files in s.files.values()
        for p in files
    ]


class RealSessionDataset(torch.utils.data.Dataset):
    """Items of ``sessions``, slice by slice. ``config`` is ``data.mixed.real_sessions``. With a
    ``plan`` (training) a random line pattern is drawn per pass, item and contrast; without one it
    is fixed by the item."""

    #: The lines of the files are columns.
    phase_encode_axis = COLUMNS

    def __init__(
        self, sessions: Sequence[Session], config: Any, plan: SeedPlan | None = None
    ) -> None:
        self._plan, self._pass = plan, 0
        self.config = config
        self.sessions = list(sessions)
        # A shift is read off the repetition averages; items of one dataset share their keys.
        self._shifts = all(len(f) > 1 for s in self.sessions for f in s.files.values())
        self._maps = M4RawRefusals._coil_map_source(
            config.coil_maps_root, config.coil_maps_missing, "none", True,
            recipe=config.coil_maps_recipe, acs_size=config.coil_maps_acs_size,
        )  # fmt: skip
        self.rows: list[tuple[int, int]] = []
        for i, session in enumerate(self.sessions):
            first = session.files[config.contrasts[0].contrast][0]
            if (shape := _read_kspace_shape(first)) is None:
                raise ValueError(f"{first}: no readable k-space")
            slices = range(shape[0]) if session.slices is None else session.slices
            if bad := [s for s in slices if not 0 <= s < shape[0]]:
                raise ValueError(f"{session.subject}: slices {bad} of a volume of {shape[0]}")
            self.rows += [(i, s) for s in slices]
        checked = [
            s.files[config.coil_maps_contrast][0] for s in self.sessions if s.coil_maps is None
        ]
        self._maps.refuse_absent_maps(p.stem for p in checked)

    def __len__(self) -> int:
        return len(self.rows)

    def set_pass(self, number: int) -> None:
        """The pass of the training loader the next items belong to."""
        self._pass = int(number)

    def _line_key(self, index: int, contrast: str) -> int:
        if self._plan is None:
            return index
        return self._plan.stream_bits(
            SeedStream.SCANNER_TWIN_CONDITION,
            self._pass,
            f"real_session/{index}/{contrast}",
            bits=62,
        )

    def split_records(self) -> list[dict[str, Any]]:
        return file_records(self.sessions)

    def provenance(self) -> dict[str, Any]:
        """The values of one contrast of the first session with their sources, and the counts."""
        first = self.sessions[0]
        values = {
            c.contrast: dict(zip(("values", "sources"), protocol_values(
                first.files[c.contrast][0], c, first.stated.get(c.contrast, {})), strict=True))
            for c in self.config.contrasts
        }  # fmt: skip
        return {"people": len(self.sessions), "slices": len(self), "contrasts": values}

    def __getitem__(self, index: int) -> dict[str, Any]:
        which, plane = self.rows[index]
        session = self.sessions[which]
        cfg = self.config
        reps = {
            c.contrast: [
                _load_kspace(p, plane).to(torch.complex64) for p in session.files[c.contrast]
            ]
            for c in cfg.contrasts
        }
        _, coils, h, w = reps[cfg.contrasts[0].contrast][0].shape
        anchor = session.files[cfg.coil_maps_contrast][0]
        maps = self._maps.maps_for(
            anchor.stem, reps[cfg.coil_maps_contrast], slice_index=plane, missing=session.coil_maps
        )[0]
        maps, _ = unit_coils(maps.reshape(coils, h, w).to(torch.complex64))
        out: dict[str, list[Any]] = {k: [] for k in ("k", "mask", "obs", "ref", "row", "vec", "fault")}
        held, sources = [], {}
        for contrast in cfg.contrasts:
            name = contrast.contrast
            stack = reps[name]
            first = stack[0][0]
            if not bool((first.abs().amax((0, 2)) > 0).all()):
                raise ValueError(f"{session.files[name][0].name}: the unmeasured lines are rows")
            acquired = first.abs().amax((0, 1)) > 0
            mask = torch.zeros(h, w)
            lines = sampled_lines(cfg, acquired, self._line_key(index, name))
            mask[:, lines] = 1.0
            left = 1.0 - len(lines) / acquired.sum()
            out["fault"].append(fault_vectors({"undersampling": left}, left.device))
            measured = first * mask
            has_reference = len(stack) > 1
            full = (
                average_reps(
                    stack, registration=cfg.registration, exclude_index=0,
                    mode="phase_aligned_mean",
                ).kspace[0]
                if has_reference
                else torch.zeros_like(first)
            )  # fmt: skip
            observed = (maps.conj() * ifft2c(measured)).sum(0).abs()
            values, sources[name] = protocol_values(
                session.files[name][0], contrast, session.stated.get(name, {})
            )
            held.append(has_reference)
            out["k"].append(measured)
            out["mask"].append(mask)
            out["obs"].append(observed)
            out["ref"].append((maps.conj() * ifft2c(full)).sum(0).abs())
            settings = _settings(contrast, values, h, w)
            out["row"].append({k: settings[k] for k in _ROW})
            vector = torch.tensor(vector_row(settings), dtype=torch.float32)
            vector[10] = _corner_noise(first, acquired)
            out["vec"].append(vector)
        if not all(held) and any(held):
            raise ValueError(f"{session.subject}: some contrasts have one repetition, others more")
        item = measured_session_item(
            observed=torch.stack(out["obs"]),
            reference=torch.stack(out["ref"]),
            kspace=torch.stack(out["k"]),
            masks=torch.stack(out["mask"]),
            maps=maps,
            rows=out["row"],
            vectors=torch.stack(out["vec"]),
            has_reference=all(held),
            subject=session.subject,
            file_id=f"{session.subject}-slice{plane:02d}",
            plane=plane,
            sources=sources,
        )
        if self._shifts:
            anchor_k, *others = (
                fft2c(image.to(torch.complex64))[None, None] for image in item["target"]
            )
            shifts = [estimate_shift(anchor_k, other) for other in others]
            #: ``[N - 1, 2]`` (y, x) of each later contrast against the first; not corrected.
            item["contrast_shift_px"] = torch.tensor(shifts, dtype=torch.float32).reshape(-1, 2)
        strength, known = zip(
            *out["fault"],
            strict=True,
        )
        item["fault_strength"], item["fault_known"] = torch.stack(strength), torch.stack(known)
        item.update({f"has_{name}": torch.tensor(False) for name in TRUTH_KEYS})
        return item


#: The columns of ``acquisition_params``.
_ROW = ("TR_ms", "TE_ms", "FA_deg", "b_s_per_mm2", "TI_ms", "family")


def _settings(contrast: Any, values: dict[str, Any], h: int, w: int) -> dict[str, Any]:
    """The settings of one contrast under the names of a session file."""
    fov = values[FOV_KEY]
    return {
        "TR_ms": values["tr_ms"],
        "TE_ms": values["te_ms"],
        "FA_deg": values["flip_deg"],
        "b_s_per_mm2": 0.0,
        "TI_ms": values["ti_ms"],
        "family": contrast.family,
        "voxel_mm": (fov[0] / h, fov[1] / w, values["slice_mm"]),
        "field_t": values["field_t"],
        "echo_train": values["echo_train"],
    }


def _corner_noise(kspace: torch.Tensor, acquired: torch.Tensor) -> torch.Tensor:
    """Standard deviation of one component of the noise, from the corners of the acquired k-space,
    where little signal lies.

    Reads the outer sixteenth of the columns of the scan before it is undersampled, and the outer
    eighth of the rows. ``session_files.noise_of`` has only the undersampled scan and reads
    more of it, so the two numbers differ for one scan."""
    h = kspace.shape[-2]
    columns = acquired.nonzero().flatten()
    edge = max(1, len(columns) // 16)
    columns = torch.cat([columns[:edge], columns[-edge:]])
    rows = torch.cat([torch.arange(h // 8), torch.arange(h - h // 8, h)])
    return kspace[:, rows][:, :, columns].abs().square().mean().sqrt() / math.sqrt(2.0)
