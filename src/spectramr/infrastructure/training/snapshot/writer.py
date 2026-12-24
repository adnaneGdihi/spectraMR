"""Write one trace as ``manifest.json``, a PNG per stage tensor, and ``overview.png``.

The manifest lists the stages in recording order with each tensor's statistics, view
and PNG; ``overview.png`` lays the same previews out left to right in that order, so
one picture reads as the pipeline. Coil maps that did not change since an earlier step
are written once and referenced.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from spectramr.core.snapshot_trace import SnapshotTrace, View
from spectramr.infrastructure.training.snapshot.render import (
    MASK_IN_IMAGE_MIN_ZERO_FRAC,
    image_domain_mask_fraction,
    render_image_preview,
    split_channel_segments,
)
from spectramr.infrastructure.training.snapshot.stats import (
    json_default,
    json_safe,
    report_dict,
    resolve_deferred_extra,
    safe_name,
    tensor_report,
)
from spectramr.infrastructure.training.snapshot_coil_maps import COIL_MAP_KEYS, render_coil_map_grid
from spectramr.infrastructure.training.utils.kspace_view import KSpaceLogStateError

logger = logging.getLogger(__name__)

MANIFEST = "manifest.json"
OVERVIEW = "overview.png"
TENSORS = "tensors.pt"


def _is_coil_map(key: str, t: torch.Tensor) -> bool:
    leaf = key.rsplit(".", 1)[-1]
    return t.dim() == 4 and (leaf in COIL_MAP_KEYS or "coil_map" in leaf or "smaps" in leaf)


def _units(key: str, t: torch.Tensor, view: View) -> list[tuple[str, torch.Tensor, View]]:
    """The rendering units: the tensor, or one per declared channel segment."""
    parts = split_channel_segments(key, t, view.segments) if view.segments else None
    if parts is None:
        return [(key, t, view)]
    return [
        (
            name,
            sub,
            View(
                kspace=seg_k,
                authoritative=view.authoritative and seg_k,
                log_scaled=view.log_scaled and (seg_log if seg_log is not None else seg_k),
            ),
        )
        for name, sub, seg_k, seg_log in parts
    ]


class TraceWriter:
    """Writes the traces of one run under ``root``; remembers coil maps across steps."""

    def __init__(
        self,
        root: Path,
        *,
        save_images: bool = True,
        save_json: bool = True,
        save_tensors: bool = False,
    ) -> None:
        self.root = root
        self.save_images = save_images
        self.save_json = save_json
        self.save_tensors = save_tensors
        self._coil_pngs: dict[tuple, str] = {}

    def write(self, trace: SnapshotTrace, head: dict[str, Any]) -> Path:
        out = self.root / trace.phase / f"step_{trace.step:06d}"
        out.mkdir(parents=True, exist_ok=True)
        stages: list[dict[str, Any]] = []
        tiles: list[tuple[str, torch.Tensor]] = []
        for i, stage in enumerate(trace.stages):
            entries = []
            for key, t in stage.tensors.items():
                stem = safe_name(f"{i:02d}_{stage.group}_{stage.name}__{key}")
                entries.append(
                    self._tensor_entry(out, stem, key, t, stage.views[key], tiles, stage)
                )
            stages.append(
                {
                    "index": i,
                    "group": stage.group,
                    "name": stage.name,
                    "source": stage.source,
                    "params": stage.params,
                    "tensors": entries,
                }
            )
        manifest = {
            **head,
            "phase": trace.phase,
            "step": trace.step,
            "extra": resolve_deferred_extra(dict(trace.extra)) or {},
            "stages": stages,
        }
        if self.save_json:
            (out / MANIFEST).write_text(
                json.dumps(json_safe(manifest), indent=2, default=json_default)
            )
        if tiles:
            # Imported here: the reporting package pulls in matplotlib.
            from spectramr.infrastructure.reporting.plotters.snapshot_overview import (
                write_snapshot_overview,
            )

            write_snapshot_overview(tiles, out / OVERVIEW)
        if self.save_tensors:
            from spectramr.data.plane.writers.service import WRITER

            stages = {f"{s.group}/{s.name}": s.tensors for s in trace.stages}
            WRITER.write_payload(out / TENSORS, stages)
        return out

    def _tensor_entry(
        self,
        out: Path,
        stem: str,
        key: str,
        t: torch.Tensor,
        view: View,
        tiles: list[tuple[str, torch.Tensor]],
        stage: Any,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "key": key,
            "view": {
                "kspace": view.kspace,
                "authoritative": view.authoritative,
                "log_scaled": view.log_scaled,
            },
            **report_dict(tensor_report(key, t)),
            "png": [],
        }
        if not self.save_images:
            return entry
        if _is_coil_map(key, t):
            # abs() before float(): casting complex maps to real would drop the imaginary part.
            fp = (tuple(t.shape), round(float(t.abs().float().sum()), 4))
            if fp not in self._coil_pngs:
                grid = render_coil_map_grid(t, in_kspace=view.kspace, log_scaled=view.log_scaled)
                path = out / f"{stem}.png"
                # Deferred: the native plane stays off training imports.
                from spectramr.data.plane.writers.service import WRITER

                WRITER.write_image_grid(path, grid, nrow=(grid.shape[0] - 1) // 2)
                self._coil_pngs[fp] = str(path.relative_to(self.root))
            entry["png"].append(self._coil_pngs[fp])
            return entry
        notes = [entry["note"]] if entry["note"] else []
        for name, sub, unit_view in _units(key, t, view):
            try:
                preview = render_image_preview(
                    sub,
                    in_kspace=unit_view.kspace,
                    authoritative=unit_view.authoritative,
                    log_scaled=unit_view.log_scaled,
                )
            except KSpaceLogStateError as exc:
                # The disagreement goes into the manifest; the step's other tensors still render.
                notes.append(f"LOG STATE in {name}: {exc}")
                continue
            if preview is None:
                continue
            if unit_view.kspace:
                frac = image_domain_mask_fraction(preview)
                if frac >= MASK_IN_IMAGE_MIN_ZERO_FRAC:
                    notes.append(
                        f"DOMAIN SUPERPOSITION in {name}: {frac:.0%} of interior image lines are "
                        "zero; a k-space mask appears to have been applied in the image domain"
                    )
            path = out / f"{safe_name(stem + name[len(key) :])}.png"
            # Deferred: the native plane stays off training imports.
            from spectramr.data.plane.writers.service import WRITER

            WRITER.write_image_grid(path, preview[:1])
            entry["png"].append(str(path.relative_to(self.root)))
            tiles.append((f"{stage.group}/{stage.name}\n{name}", preview[0, 0]))
        entry["note"] = "; ".join(notes)
        return entry


__all__ = ["MANIFEST", "OVERVIEW", "TENSORS", "TraceWriter"]
