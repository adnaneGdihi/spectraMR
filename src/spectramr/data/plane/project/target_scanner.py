"""``target_scanner``: the input becomes the target image as another scanner would show it. SIMULATED.

The voxels, blur and noise are those of a low-field protocol, by the function the offline converter
runs (``infrastructure/physics/low_field/inplane.py``). The tissue contrast stays that of the
source scanner: changing it takes both contrasts and a label map, which a loader item does not
have. A sample's noise follows from the run seed, its file and its slice, so every pass sees one
converted dataset. It is drawn on the CPU and moved, so both devices give the same image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, cast

import torch

from spectramr.core.seed_hash import derive_seed
from spectramr.core.voxel_spacing import NATIVE_MATRIX_KEY, VOXEL_SPACING_KEY, batch_voxel_spacing
from spectramr.data.chain.registry import register_transform
from spectramr.data.index.paired_partition import base_contrast
from spectramr.data.plane.transform import Transform
from spectramr.infrastructure.physics.low_field.inplane import scanner_grid, show_on_scanner
from spectramr.infrastructure.physics.low_field.noise import white_noise
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

__all__ = ["TargetScanner"]

#: The name a protocol gives a contrast, by the loader's.
_CONTRASTS = {"T1": "T1w", "T1W": "T1w", "T2": "T2w", "T2W": "T2w"}
#: Largest relative difference between the source's slice thickness and the protocol's.
_SLICE_TOLERANCE = 0.1


@register_transform(
    "target_scanner",
    randomness="per_sample_seeded",
    placement="declared",
    requires=("target", "file_id"),
    modifies=("input",),
)
class TargetScanner(Transform):
    #: The contrast is what the loader serves, never a second declaration of it.
    CHAIN_CONFIG_KWARGS: ClassVar[dict[str, tuple[str, str]]] = {
        "source_contrasts": ("served_contrasts", "data.pairing.contrasts"),
    }

    def __init__(
        self,
        protocol: str,
        tissue_contrast: str,
        slice_mm: float,
        source_contrasts: Sequence[str],
        run_seed: int | None = None,
        apodization: float = 0.6,
        noise_scale: float = 1.0,
        voxel_spacing_mm: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.protocol = low_field_protocol(protocol)
        if tissue_contrast != "keep":
            raise ValueError(
                f"target_scanner: tissue_contrast must be 'keep', got {tissue_contrast!r}: the "
                "contrast of another field needs T1w, T2w and labels (scripts/data/scanner_twin)"
            )
        known = {_CONTRASTS.get(base_contrast(c)) for c in source_contrasts}
        if len(known) != 1 or None in known:
            raise ValueError(
                f"target_scanner: data.pairing.contrasts {list(source_contrasts)} must be one "
                f"contrast of {sorted(_CONTRASTS)}: an item does not say which one it is, and "
                "blur and noise are known for those only"
            )
        self.contrast = cast(str, known.pop())
        self.fit = self.protocol.contrast(self.contrast)
        own_mm = self.protocol.spacing_mm[0]
        if not abs(slice_mm - own_mm) <= _SLICE_TOLERANCE * own_mm:
            raise ValueError(
                f"target_scanner: slices of {slice_mm} mm, {protocol} has {own_mm} mm; slices are "
                "not resampled"
            )
        if not 0.0 <= apodization <= 1.0:
            raise ValueError(f"target_scanner: apodization must be in [0, 1], got {apodization}")
        if not 0.0 <= noise_scale < float("inf"):
            raise ValueError(f"target_scanner: noise_scale must be >= 0, got {noise_scale}")
        if voxel_spacing_mm is not None and (
            len(voxel_spacing_mm) != 2 or not all(v > 0 for v in voxel_spacing_mm)
        ):
            raise ValueError(
                "target_scanner: voxel_spacing_mm is [row, column] in mm, both positive, got "
                f"{voxel_spacing_mm}"
            )
        self.slice_mm, self.run_seed = float(slice_mm), run_seed
        self.apodization, self.noise_scale = float(apodization), float(noise_scale)
        self.voxel_spacing_mm = None if voxel_spacing_mm is None else tuple(voxel_spacing_mm)

    def applied_record(self) -> dict[str, Any]:
        """What the step did, and what of the scanner it leaves out."""
        return {
            "status": "SIMULATED",
            "protocol": self.protocol.name,
            "field_t": self.protocol.field_t,
            "contrast": self.contrast,
            "tissue_contrast": "kept from the source scanner",
            "blur_mm": self.fit.blur_mm,
            "noise": {"variance": self.fit.noise.variance, "law": self.fit.noise.law},
            "slice_mm": self.slice_mm,
            "apodization": self.apodization,
            "noise_scale": self.noise_scale,
            "declared_voxel_spacing_mm": self.voxel_spacing_mm,
            "not_modelled": ["tissue contrast", "distortion", *self.fit.not_measured],
        }

    def apply_transform(self, subject: Any) -> Any:
        image, target = subject["input"], subject["target"]
        out = self._converted(
            target.data[None], self._spacings(subject, target.affine[None]), self._seeds(subject, 1)
        )
        if out.shape[1:] != image.data.shape:
            raise ValueError(
                f"target_scanner: input {tuple(image.data.shape)} and target "
                f"{tuple(target.data.shape)} are not on one grid"
            )
        image.set_data(out[0])
        return subject

    def apply_device_batch(self, batch: Mapping[str, Any], source: Any) -> dict[str, Any]:
        """The step on a collated batch; ``source`` holds the host values its stamps came from."""
        target, stamps = batch["target"], {**batch}
        if VOXEL_SPACING_KEY in batch:
            stamps[VOXEL_SPACING_KEY] = source[VOXEL_SPACING_KEY]
        data = target["data"]
        spacings = self._spacings(stamps, target["affine"])
        out = self._converted(data, spacings, self._seeds(stamps, data.shape[0]))
        if out.shape != batch["input"]["data"].shape:
            raise ValueError("target_scanner: input and target are not on one grid")
        return {**batch, "input": {**batch["input"], "data": out}}

    def _spacings(self, stamps: Any, affines: Any) -> list[tuple[float, float]]:
        """``(row, column)`` in mm of each item, from the one source that states it."""
        if NATIVE_MATRIX_KEY in stamps:
            raise ValueError("target_scanner: data.sampling.kspace_truncation changes the voxels")
        columns = torch.as_tensor(affines, dtype=torch.float64)[:, :3, :2].norm(dim=1)
        unit = bool(torch.allclose(columns, torch.ones_like(columns), atol=1e-6))
        rows = batch_voxel_spacing(stamps)
        stated = {
            f"the stamp {VOXEL_SPACING_KEY}": rows is not None,
            "the affine": not unit,
            "the kwarg voxel_spacing_mm": self.voxel_spacing_mm is not None,
        }
        by = [name for name, holds in stated.items() if holds]
        if len(by) != 1:
            raise ValueError(
                f"target_scanner: the in-plane voxel size must have one source; stated by "
                f"{by or 'nothing (a unit affine): declare voxel_spacing_mm: [row, column]'}"
            )
        if self.voxel_spacing_mm is not None:
            return [self.voxel_spacing_mm] * columns.shape[0]
        return [(r, c) for r, c in (columns if rows is None else rows).tolist()]

    def _seeds(self, stamps: Any, n: int) -> list[int]:
        if self.run_seed is None:
            raise RuntimeError("target_scanner draws noise and no SeedPlan gave it a run_seed")
        ids, at = stamps["file_id"], stamps.get("slice_index")
        ids = [ids] if isinstance(ids, str) else list(ids)
        at = ["volume"] * n if at is None else torch.as_tensor(at).reshape(-1).tolist()
        return [
            derive_seed(self.run_seed, "data_sample", (f"target_scanner|{f}|{s}",))
            for f, s in zip(ids, at, strict=True)
        ]

    def _converted(
        self, data: torch.Tensor, spacings: list[tuple[float, float]], seeds: list[int]
    ) -> torch.Tensor:
        """``[B, 1, H, W, S]`` target magnitudes as the scanner's, items of one voxel size at once."""
        if data.shape[1] != 1 or not data.is_floating_point():
            raise ValueError(
                f"target_scanner takes one real channel, got {tuple(data.shape)} {data.dtype}"
            )
        volumes = data[:, 0].permute(0, 3, 1, 2)
        out = torch.empty_like(volumes)
        for spacing in dict.fromkeys(spacings):
            rows = [i for i, s in enumerate(spacings) if s == spacing]
            grid = scanner_grid(self.protocol, data.shape[2:4], spacing)
            shape = (data.shape[4], *grid)
            white = torch.stack([white_noise(shape, seeds[i], torch.device("cpu")) for i in rows])
            part = (
                volumes if len(rows) == len(spacings) else torch.stack([volumes[i] for i in rows])
            )
            made = show_on_scanner(
                part.float(), self.protocol, self.contrast, spacing, white.to(data.device),
                apodization=self.apodization, noise_scale=self.noise_scale,
            ).to(data.dtype)  # fmt: skip
            if len(rows) == len(spacings):
                out = made
            else:
                for i, one in zip(rows, made, strict=True):
                    out[i] = one
        return out.permute(0, 2, 3, 1)[:, None].contiguous()
