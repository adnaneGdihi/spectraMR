"""Clean-reference dataset for meta-evaluation (``.pt`` slices).

Phase 4 of ``TODO/backlog_ssot_and_layering_cleanup.md``: the CLI's
meta-evaluation path was calling ``torch.load(fp, ...)`` directly,
violating the data-SSOT rule (CLAUDE.md pitfall #11 — file → Dataset
transitions live under ``spectramr.data``).

This dataset wraps a directory of ``.pt`` tensors / dicts and surfaces
them as ``(id, tensor)`` pairs. It is a non-TorchIO ``map-style`` dataset
because the meta-evaluation harness wants simple tensor access, not the
full TorchIO subject pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import torch
import torch.utils.data as _torch_data

from spectramr.shared.utils.safe_io import safe_torch_load

logger = logging.getLogger(__name__)


class MetaEvalCleanRefsDataset(_torch_data.Dataset):
    """Map-style dataset over ``.pt`` clean-reference volumes.

    Accepts raw tensors or dicts with one of the common keys (``image``,
    ``clean``, or the first value). Each item must be one slice, ``[H, W]`` or
    ``[1, H, W]``, or carry an explicit ``coil_axis``; anything else raises (see
    :func:`_as_channel_slice`). Tensors are coerced to ``float32`` and optionally
    moved to the caller's device.

    Args:
        input_dir: Directory containing the ``.pt`` files.
        max_subjects: Hard cap on how many files to enumerate (sorted by
            filename, so deterministic).
        device: Optional target device for the returned tensors.
        loader: Underlying loader function. Defaults to
            :func:`spectramr.shared.utils.safe_io.safe_torch_load` with
            ``weights_only=True``: the clean references are tensors or dicts of
            tensors, so unpickling arbitrary objects is never needed.
    """

    def __init__(
        self,
        input_dir: str | Path,
        *,
        max_subjects: int = 50,
        device: torch.device | None = None,
        loader: Callable[[Path], object] | None = None,
    ) -> None:
        super().__init__()
        self.input_dir = Path(input_dir)
        if not self.input_dir.is_dir():
            raise FileNotFoundError(f"Clean-refs directory not found: {self.input_dir}")
        self.device = device
        self._loader = loader or self._default_load
        self._files: list[Path] = sorted(self.input_dir.glob("*.pt"))[:max_subjects]

    @staticmethod
    def _default_load(path: Path) -> object:
        return safe_torch_load(path, map_location="cpu", weights_only=True)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor] | None:
        """Return ``(stem, tensor)`` for ``idx`` — ``None`` if the file is malformed."""
        fp = self._files[idx]
        raw = self._loader(fp)
        coil_axis: object = None
        if isinstance(raw, dict):
            coil_axis = raw.get("coil_axis")
            if "image" in raw:
                raw = raw["image"]
            elif "clean" in raw:
                raw = raw["clean"]
            else:
                raw = next(v for k, v in raw.items() if k != "coil_axis")
        if not isinstance(raw, torch.Tensor):
            return None
        t = _as_channel_slice(raw, coil_axis, fp).float()
        if self.device is not None:
            t = t.to(self.device)
        return fp.stem, t


def _as_channel_slice(t: torch.Tensor, coil_axis: object, fp: Path) -> torch.Tensor:
    """Coerce to ``[C, H, W]``: ``[H, W]``, ``[1, H, W]``, or coils named by ``coil_axis``.

    A bare ``[S, H, W]`` is ambiguous between slices and coils; reading it as coils
    would mix noise and gains across slices, so it raises instead.
    """
    if t.is_complex():
        raise ValueError(
            f"{fp}: complex reference {tuple(t.shape)}; casting to float would drop the "
            "imaginary part. Save the magnitude (or the real image) instead."
        )
    if coil_axis is not None:
        if (
            not isinstance(coil_axis, int)
            or isinstance(coil_axis, bool)
            or t.ndim != 3
            or not -3 <= coil_axis < 3
        ):
            raise ValueError(
                f"{fp}: coil_axis={coil_axis!r} must be an int axis of a 3-D [C, H, W] "
                f"tensor; got shape {tuple(t.shape)}."
            )
        return t.movedim(coil_axis, 0)
    if t.ndim == 2:
        return t.unsqueeze(0)
    if t.ndim == 3 and t.shape[0] == 1:
        return t
    raise ValueError(
        f"{fp}: shape {tuple(t.shape)} is not a slice. meta-evaluate is slice-wise: save "
        "[H, W] or [1, H, W], or a dict {'image': t, 'coil_axis': k} for coils. A stack "
        "of slices or a volume belongs in sim2rank --mode 3d."
    )


def load_clean_volumes(
    input_dir: str | Path,
    *,
    max_subjects: int,
    device: torch.device | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Convenience factory: build the dataset and materialise its items.

    Matches the old ``_load_clean_volumes_from_pt`` contract that the
    meta-evaluation CLI consumes (a flat list of ``(id, tensor)``).

    Args:
        input_dir: Directory of ``.pt`` clean-reference files.
        max_subjects: Maximum number of files to load.
        device: Optional target device for the tensors.

    Returns:
        ``[(stem, tensor), ...]``, skipping any file that didn't decode
        to a Tensor.
    """
    ds = MetaEvalCleanRefsDataset(
        input_dir,
        max_subjects=max_subjects,
        device=device,
    )
    out: list[tuple[str, torch.Tensor]] = []
    for i in range(len(ds)):
        item = ds[i]
        if item is not None:
            out.append(item)
    return out


__all__ = ["MetaEvalCleanRefsDataset", "load_clean_volumes"]


def load_clean_volumes_from_h5(
    input_dir: Path,
    max_subjects: int,
    max_contrasts: int = 3,
    contrasts: tuple[str, ...] | None = None,
    device: torch.device | None = None,
    assets_out: dict[str, object] | None = None,
    dataset_kind: str = "m4raw",
    allow_incomplete: bool = False,
    grid_out: dict[str, object] | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Synthesize pseudo-GT magnitude volumes from the content grid of an H5 tree.

    Contents come from :func:`spectramr.data.index.native_grid.discover_native_grid`
    for ``dataset_kind``: M4Raw groups ``<subject>_<contrast><rep>.h5`` repetitions
    into one linked ``(subject, contrast)`` content; fastMRI brain keeps one file per
    exam and is never stem-grouped. ``--contrasts`` / ``--max-contrasts`` are applied
    by the discovery itself, before any subject cap.

    Args:
        input_dir: Directory of H5 files.
        max_subjects: Distinct subjects (M4Raw) or exams per contrast (brain).
        max_contrasts: Contrasts per subject.
        contrasts: Optional ordered allow-list; every entry must be present.
        dataset_kind: ``m4raw`` or ``fastmri_brain``.
        allow_incomplete: M4Raw: drop subjects lacking a grid contrast.
        grid_out: When given, receives the grid's provenance for the summary.

    Returns:
        ``[(content_id, tensor), ...]`` with ``content_id`` = ``"<subject>_<contrast>"``.
    """
    import torch

    from spectramr.data.index.native_grid import discover_native_grid
    from spectramr.data.pseudo_gt_reference import synthesize_pseudo_gt
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import NEX_REDUCTION

    grid = discover_native_grid(
        dataset_kind,
        input_dir,
        contrasts=list(contrasts) if contrasts else None,
        max_subjects=max_subjects,
        max_contrasts=max_contrasts,
        allow_incomplete=allow_incomplete,
    )

    # ESPIRiT inside synthesize_pseudo_gt is the heavy step; running it on
    # CUDA saves the bulk of the per-subject cost. We pass ``device`` so the
    # pseudo-GT pipeline does the SVD on the GPU rather than copying around.
    pseudo_gt_device = device if device is not None else torch.device("cpu")

    volumes = []
    # Recorded per content and turned into a non-zero exit by the caller: a ranking
    # over fewer contents, or over synthetic coil assets, is not the one requested.
    load_failures: dict[str, str] = {}
    asset_failures: dict[str, str] = {}
    for key in grid.keys:
        group, tag = key.paths, key.content_id
        try:
            coil_images, smaps, x_gt_mag, p99 = synthesize_pseudo_gt(group, device=pseudo_gt_device)
        except Exception as exc:
            load_failures[tag] = f"{type(exc).__name__}: {exc}"
            logger.error("Pseudo-GT failed for group %s: %s — content skipped.", tag, exc)
            continue
        # x_gt_mag: (1, 1, H, W) → drop batch axis, keep (1, H, W).
        # Stay on ``device`` if requested — keeps the simulator/metric work
        # on the same accelerator without per-sample host↔device copies.
        clean = x_gt_mag.squeeze(0).float()
        if device is not None:  # noqa: SIM108
            clean = clean.to(device)
        else:
            clean = clean.cpu()
        volumes.append((tag, clean))
        # Prepare the REAL acquisition assets from the multi-coil reference the
        # pseudo-GT already produced, so the NR/physics metric battery is graded
        # on the true measurement rather than a synthetic birdcage stand-in.
        if assets_out is not None:
            try:
                from spectramr.infrastructure.physics.asset_preparation import (
                    prepare_metric_context,
                )

                assets_out[tag] = prepare_metric_context(
                    coil_images=coil_images, smaps=smaps, p99=p99
                )
            except Exception as exc:
                asset_failures[tag] = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Asset prep failed for %s: %s — graded on synthetic coil assets.", tag, exc
                )
    if grid_out is None and (load_failures or asset_failures):
        raise RuntimeError(
            f"pseudo-GT failed for {sorted(load_failures)} and asset preparation for "
            f"{sorted(asset_failures)}, with no summary to record them in"
        )
    if grid_out is not None:
        loaded = {tag for tag, _ in volumes}
        grid_out.update(
            {
                "dataset_kind": dataset_kind,
                "grid_linked": grid.linked,
                "row_label": grid.row_label,
                "contrasts": list(grid.contrasts),
                "dropped_subjects": list(grid.dropped_subjects),
                "min_reps": grid.min_reps,
                "nex_reduction": NEX_REDUCTION,
                "contents": [r for r in grid.provenance() if r["content_id"] in loaded],
                "skipped_content_ids": [
                    k.content_id for k in grid.keys if k.content_id not in loaded
                ],
                "load_failures": load_failures,
                "asset_failures": asset_failures,
            }
        )
    return volumes
