"""What the mapper and the policy see of an episode: one contrast per menu row, or per setting with each
patient's own protocol in every table row, the repeats of one averaged. SIMULATED data.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.data.plane.datasets._scanner_twin_targets import acquisition_vector

from .scan_episode import batch_of, protocol_row

__all__ = ["observe_rows", "observe_slots"]

#: Stands for any setting in a table row: no family, no contrast agent.
_PLAIN = ScannerTwinProtocolSchema(tr_ms=1000, te_ms=10)


def _columns(env: Any) -> int:
    return pair(env.menu.scanner.config.matrix)[-1]


def observe_rows(env: Any, episode: Any) -> dict[str, Any]:
    """One contrast per menu row."""
    rows = [env.menu.row(i) for i in range(len(env.menu.names))]

    def vectors(b: int, noise: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        preset = episode.presets[b]
        maps = env._scene(episode.patients[b], preset)[0]
        scans: list[Any] = [row._replace(noise_std=noise[i]) for i, row in enumerate(rows)]
        return acquisition_vector(scans, maps, env.menu.scanner.field_t(preset), scale, _columns(env))

    def table(taken: torch.Tensor) -> list[dict[str, Any]]:
        n = len(episode.presets)
        return [
            {
                **protocol_row(env.menu.rows[name].scan, r.timing, r.b_value, n),
                "averages": taken[:, i] * env.menu.rows[name].scan.averages,
            }
            for i, (name, r) in enumerate(zip(env.menu.names, rows, strict=True))
        ]

    return batch_of(episode, len(rows), vectors, table)


def observe_slots(env: Any, episode: Any) -> dict[str, Any]:
    """One contrast per slot, padded to the fullest patient; each patient's own settings."""
    k = max(1, max(len(s) for s in episode.slots))
    blank = env.menu.row(env.menu.localiser)
    rows: list[list[tuple]] = []

    def vectors(i: int, noise: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        preset = episode.presets[i]
        maps = env._scene(episode.patients[i], preset)[0]
        scans, row = [], []
        for slot in range(k):
            if slot < len(episode.slots[i]):
                _, protocol, scan = episode.slots[i][slot]
                timing, b_value, matrix = scan.timing, scan.b_value, scan.matrix
                played = _played(env, protocol)
            else:
                timing, b_value, matrix, played = blank.timing, blank.b_value, blank.matrix, _PLAIN
            scans.append(blank._replace(timing=timing, b_value=b_value, matrix=matrix,
                                        noise_std=noise[slot]))  # fmt: skip
            row.append((timing, b_value, played))
        rows.append(row)
        out = acquisition_vector(scans, maps, env.menu.scanner.field_t(preset), scale, _columns(env))
        if env.slices:
            thick = [env.slices.get(name, maps.slice_mm) for _, name, _ in episode.slots[i]]
            out[: len(thick), 7] = out.new_tensor(thick)
        return out

    def table(count: torch.Tensor) -> list[dict[str, Any]]:
        return [_table_row([r[slot] for r in rows], count[:, slot]) for slot in range(k)]

    return batch_of(episode, k, vectors, table)


def _played(env: Any, protocol: str) -> Any:
    found = env.menu.config.protocols.get(protocol)
    if found is None:  # dropped from the written protocols while its slot was still open
        raise RuntimeError("scan_agent: too many new settings in one batch of episodes")
    return found


def _table_row(patients: list[tuple], taken: torch.Tensor) -> dict[str, Any]:
    """One slot's ``acquisition_params``, each patient with its own setting."""
    rows = [protocol_row(_PLAIN, timing, b, 1) for timing, b, _ in patients]
    row = {key: torch.cat([r[key] for r in rows]) for key in rows[0]}
    row["TI_ms"] = torch.tensor([t.ti_ms for t, _, _ in patients])
    row["averages"] = taken * taken.new_tensor([p.averages for _, _, p in patients])
    # A menu row after contrast agent keeps its time and dose; 0 for the others.
    after = [p if p.contrast_minutes is not None else None for _, _, p in patients]
    if any(after):
        row["minutes"] = torch.tensor([p.contrast_minutes if p else 0.0 for p in after])
        row["contrast_dose_mmol_kg"] = torch.tensor(
            [p.contrast_dose_mmol_kg if p else 0.0 for p in after]
        )
    return row
