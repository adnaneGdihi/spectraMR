"""Patients of ``brain/measured*``: the measured T1, T2 and M0 of a real volunteer as tissue maps,
healthy or with a tumour grown by a PDE. What the twin scans of them is SIMULATED."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import torch
from scipy import ndimage

from spectramr.core.native_extension import extension_submodule
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._growth_grid import growth_grid, on_object_grid
from spectramr.data.plane.datasets._measured_images import head_and_brain, resample
from spectramr.data.plane.datasets._measured_layouts import Slab, measured_layout
from spectramr.data.plane.datasets._twin_generators import DEFAULT_DAYS, growth_library

__all__ = ["MEASURED_CLASSES", "MeasuredPatients"]

#: Class name to (anatomy, pathology, stage), as ``patient_twin.list_patients`` spells its rows.
MEASURED_CLASSES = {
    "brain/measured": ("brain", "measured", None),
    "brain/measured/tumour": ("brain", "measured", "tumour"),
}
#: Source slices grown through on each side of the partitions of a volume, mm.
_THROUGH_MM = 30.0
#: A tumour starts at least this far inside white matter.
_SITE_DEPTH_MM = 3.0
#: Keeps the draw of a patient's scan apart from the draws of its slice and tumour.
_SCAN_STREAM = 0x5CA9


def _slab_of(layers: list[Any]) -> Any:
    """The layers as one thick slice, which ``scan`` images by adding their signals."""
    if len(layers) == 1:
        return layers[0]
    user = "data.scanner_twin.measured.layers needs a spectramr_io with tissue_maps.slab"
    return extension_submodule(user, "tissue_maps", ("slab",)).slab(layers)


class MeasuredPatients:
    """Renders ``config.measured`` on the twin's object grid; keeps each volunteer's slab."""

    def __init__(self, config: Any, generators: Any, oversample: int = 2) -> None:
        self.maps_library = extension_submodule(
            "data.scanner_twin.measured needs a spectramr_io with measured_maps",
            "measured_maps", ("measured_brain",),
        )  # fmt: skip
        self.growth_library = growth_library()
        self.config, self.measured, self.oversample = config, config.measured, oversample
        self.generators = generators
        self.layout = measured_layout(config.measured)
        self._slabs: dict[tuple[str, str], Slab] = {}
        self._last: tuple[Any, list[Any]] = (None, [])

    def grower(self, seed: int) -> Any:
        """The generator of this patient's tumour."""
        return self.generators.choose("brain/measured/tumour", seed) or self.generators.default

    def _grow_through(
        self, slices: Any, site: tuple[int, int, int], day: float, params: Any, seed: int
    ) -> list[Any]:
        """One tumour in three dimensions through ``slices`` (a thick slice, or the layers one
        slice thickness apart), seeded at ``site``."""
        stacking = extension_submodule(
            "a thick slice needs a spectramr_io with tissue_ops.stack", "tissue_ops", ("stack",)
        )
        volume, restore = stacking.stack(slices, "scanner_twin.generators")
        grower = self.grower(seed)
        (density,), record = grower.densities(volume, site, (day,), params, seed, None)
        grown = self.growth_library.with_tumour(
            volume, density, visible=grower.choice.visible_density
        )
        grown = replace(grown, record={**grown.record, **record})
        if not grown.lesion.any():
            raise ValueError("the tumour is invisible: raise the generator's days")
        out = restore(grown, lambda record: {**record, **grown.record})
        return list(getattr(out, "layers", out))

    def scan_of(self, volunteer: str, seed: int) -> str:
        """Which of the layout's scans of ``volunteer`` the patient of ``seed`` is."""
        names = self.layout.scans
        if len(names) == 1:
            return names[0]
        # Its own generator: the draws of the slice and the tumour stay those of one scan.
        gen = generator_from_seed((seed + _SCAN_STREAM) % 2**62)
        return names[int(torch.randint(len(names), (1,), generator=gen))]

    def identity(self, volunteer: str, seed: int) -> dict[str, str]:
        """Who a patient is, whatever is grown in them and whichever scanner measured them."""
        scan = self.scan_of(volunteer, seed)
        return {"subject_id": volunteer} | ({"measured_scan": scan} if scan else {})

    def _slab(self, volunteer: str, seed: int) -> Slab:
        key = (volunteer, self.scan_of(volunteer, seed))
        if key not in self._slabs:
            self._slabs[key] = self.layout.slab(*key)
        return self._slabs[key]

    def render(
        self,
        stage: str | None,
        seed: int,
        volunteer: str,
        device: torch.device | str = "cpu",
        *,
        disease: bool = False,
    ) -> Any:
        """The slice is read and segmented on the host; the maps and the growth are on ``device``.

        With ``config.growth_grid_mm`` a grown slice is built on that grid and averaged back onto
        the object grid; ``disease`` keeps it on the growth grid, for a course applied next."""
        if stage not in (known := [row[2] for row in MEASURED_CLASSES.values()]):
            raise ValueError(f"a measured patient has no stage {stage!r}; known: {known}")
        if self.config.item == "stack":  # the middle one of the slices the stack reads
            k, mm = self.config.neighbor_slices, self.measured.slice_mm
            return self.partitions(stage, seed, volunteer, 2 * k + 1, mm, device)[k]
        gen = generator_from_seed(seed)
        slab, voxel, _ = self._slab(volunteer, seed)
        starts = slab.shape[1] - self.measured.layers + 1
        first = int(torch.randint(starts, (1,), generator=gen))
        grid = self.config.growth_grid_mm
        fine = grid is not None and (stage is not None or disease)
        cells = (
            growth_grid().grid_cells(self.config.fov_mm["brain"], grid)
            if fine
            else self.config.matrix * self.oversample
        )
        layers = [
            self._layer(volunteer, slab[:, first + i], voxel, device, cells)
            for i in range(self.measured.layers)
        ]
        if stage is not None:
            cell_mm = self.config.fov_mm["brain"] / layers[0].pd.shape[0]
            layers = self._grow(layers, gen, cell_mm, seed)
        out = _slab_of(layers)
        if fine and not disease:
            out = on_object_grid(out, self.config.matrix, self.oversample)
        return out

    def _layer(
        self,
        volunteer: str,
        planes: torch.Tensor,
        voxel: tuple[float, float],
        device: torch.device | str,
        cells: int,
    ) -> Any:
        t1, t2, m0, *adc = planes
        if float(t1.max()) > 2e4:
            raise ValueError(f"the T1 map of {volunteer} is not in seconds")
        head, brain = head_and_brain(t1, t2, m0, self.layout.margin, self.layout.one_piece)
        pd = (m0 / torch.quantile(m0[brain], 0.99)).clamp(0.05, 1.2)
        n, fov = cells, self.config.fov_mm["brain"]
        t1, t2, pd = (resample(a, voxel, n, fov, "bilinear") for a in (t1, t2, pd))
        head, brain = (resample(a.float(), voxel, n, fov, "nearest") > 0.5 for a in (head, brain))
        t1, t2, pd, head, brain = (a.to(device) for a in (t1, t2, pd, head, brain))
        maps = self.maps_library.measured_brain(
            t1.clamp_min(50.0), t2.clamp_min(5.0), pd * head, brain & head,
            field_t=self.config.field_t, fov_mm=(fov, fov), slice_mm=self.measured.slice_mm,
            oversample=self.oversample,
        )  # fmt: skip
        if not adc:
            return maps
        measured = resample(adc[0], voxel, n, fov, "bilinear").to(device).clamp(0.0, 3.5e-3)
        tissue = maps.adc > 0  # the tissue classes that have a sourced ADC
        # Where the diffusion scan has no value, the class's own stays.
        return replace(maps, adc=torch.where(tissue & (measured > 0), measured, maps.adc))

    def _draw_tumour(
        self, maps: Any, gen: torch.Generator, cell_mm: float, choice: Any
    ) -> tuple[tuple[int, int], float, float]:
        """The ``(site, day, rho)`` of a tumour seeded deep in the white matter of ``maps``."""
        white = (maps.labels == maps.label_names.index("white_matter")).cpu().numpy()
        parts, count = ndimage.label(
            ndimage.distance_transform_edt(white) * cell_mm >= _SITE_DEPTH_MM
        )
        if not count:
            raise ValueError("no white matter is deep enough to seed a tumour in this slice")
        # Smaller parts can be muscle beside the skull, whose T1 is close to white matter's.
        sizes = ndimage.sum_labels(parts > 0, parts, range(1, count + 1))
        sites = torch.from_numpy(parts == 1 + int(sizes.argmax())).nonzero()
        picked = sites[int(torch.randint(len(sites), (1,), generator=gen))]
        site = cast("tuple[int, int]", tuple(picked.tolist()))
        a, b = torch.rand(2, generator=gen).tolist()
        days = choice.days or DEFAULT_DAYS
        day = days[0] + a * (days[1] - days[0])
        rho = choice.rho_per_day[0] + b * (choice.rho_per_day[1] - choice.rho_per_day[0])
        return site, day, rho

    def partitions(
        self, stage: str | None, seed: int, volunteer: str, count: int, slice_mm: float,
        device: torch.device | str,
    ) -> list[Any]:  # fmt: skip
        """``count`` consecutive source slices of a volunteer as layers ``slice_mm`` thick. A
        tumour is grown through them and the source slices within reach of them, seeded in the
        middle one. The last call is kept: a stack reads it twice."""
        key = (stage, seed, volunteer, count, slice_mm, str(device))
        if self._last[0] != key:
            self._last = (key, self._partitions(stage, seed, volunteer, count, slice_mm, device))
        return self._last[1]

    def _partitions(
        self, stage: str | None, seed: int, volunteer: str, count: int, slice_mm: float,
        device: torch.device | str,
    ) -> list[Any]:  # fmt: skip
        slab, voxel, thick = self._slab(volunteer, seed)
        if abs(thick - slice_mm) > 0.01 * slice_mm or slab.shape[1] < count:
            raise ValueError(
                f"scanner_twin: {count} slices of {slice_mm:g} mm need that many source "
                f"slices of that thickness in measured.slices; {volunteer} has {slab.shape[1]} of "
                f"{thick:g} mm"
            )
        gen = generator_from_seed(seed)
        first = int(torch.randint(slab.shape[1] - count + 1, (1,), generator=gen))
        grid = self.config.growth_grid_mm if stage is not None else None
        fov = self.config.fov_mm["brain"]
        cells = self.config.matrix * self.oversample
        if grid is not None:
            cells = growth_grid().grid_cells(fov, grid)
        margin = 0 if stage is None else math.ceil(_THROUGH_MM / thick)
        low = max(first - margin, 0)
        layers = [
            replace(self._layer(volunteer, slab[:, i], voxel, device, cells), slice_mm=slice_mm)
            for i in range(low, min(first + count + margin, slab.shape[1]))
        ]
        if stage is None:
            return layers
        middle = first - low + count // 2
        grower = self.grower(seed)
        site, day, rho = self._draw_tumour(layers[middle], gen, fov / cells, grower.choice)
        params = grower.params(seed, rho)
        grown = self._grow_through(layers, (middle, *site), day, params, seed)
        grown = grown[first - low : first - low + count]
        if grid is None:
            return grown
        return [on_object_grid(m, self.config.matrix, self.oversample) for m in grown]

    def _grow(
        self, layers: list[Any], gen: torch.Generator, cell_mm: float, seed: int
    ) -> list[Any]:
        """The tumour grown in the middle layer, through every layer."""
        maps = layers[len(layers) // 2]
        grower = self.grower(seed)
        choice = grower.choice
        site, day, rho = self._draw_tumour(maps, gen, cell_mm, choice)
        params = grower.params(seed, rho)
        thick = len(layers) > 1
        if thick and (self.config.growth_grid_mm is not None or grower.name != "fisher_kpp"):
            middle = len(layers) // 2
            return self._grow_through(_slab_of(layers), (middle, *site), day, params, seed)
        (density,), record = grower.densities(maps, site, (day,), params, seed, None)
        record = {**record, "generator": grower.name, "rho_per_day": rho}
        grown = [
            self.growth_library.with_tumour(m, density, visible=choice.visible_density)
            for m in layers
        ]
        grown = [replace(m, record={**m.record, **record}) for m in grown]
        if not grown[0].lesion.any():
            raise ValueError(
                f"the tumour is invisible on day {day:.0f} (peak density {float(density.max()):.3f}, "
                f"visible from {choice.visible_density}): raise the generator's days"
            )
        return grown
