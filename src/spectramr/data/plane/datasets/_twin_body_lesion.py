"""One patient's grown lesion as a body in three dimensions: grown once on a 3-D grid at rest, kept,
and cut into whatever slices an item draws, at any breathing or heartbeat phase. All SIMULATED."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_connected_body import BODY_CLASSES
from spectramr.data.plane.datasets._growth_grid import (
    crop_stack,
    growth_grid,
    on_object_grid,
    with_growth,
)
from spectramr.data.plane.datasets._scanner_twin_connected_body import BodyCut
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec, with_patient_options
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_rodent import is_rodent, rodent_slices
from spectramr.data.plane.datasets._twin_grown import (
    grow_to_size,
    host_maps,
    in_three_dimensions,
    lesion_style,
    render_grown,
)

__all__ = ["GrownBody", "LesionBodies"]

#: Reach of a growth grid from the reference slice, mm: the brain volume's, the smallest a lesion
#: has. The cell size and the slices of the first, coarse look for the analytic lesion, mm.
_REACH_MM, _COARSE_MM, _COARSE_SLICE_MM = 60.0, 2.0, 4.0
#: Least margin of the growth box around the analytic lesion, mm.
_MARGIN_MM = 20.0
_KEPT = 64
#: Loader threads share a scanner; of a module, because a scanner is pickled.
_KEEPING = threading.Lock()


@dataclass
class GrownBody:
    """The density ``(z, y, x)`` of the lesion at rest, whose cell 0 is at ``origin`` mm, and what
    paints it on a healthy slice."""

    healthy: Any
    density: torch.Tensor
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    paint: Callable[..., Any]
    hosts: tuple[str, ...]
    visible: float
    #: The healthy reference slice's record at rest, and what every slice adds to its own.
    rest: dict[str, Any]
    record: dict[str, Any]
    #: The anatomy's own slice thickness.
    slice_mm: float
    #: ``render_volume`` arguments of the in-plane grid; ``grid_mm``: its cells are averaged onto
    #: the object grid of ``matrix``.
    grid: dict[str, Any]
    matrix: int
    grid_mm: float | None
    #: The slices are given exchanging pools (:func:`on_object_grid`, :func:`with_growth`).
    pools: bool = False

    def layers(
        self, count: int, slice_mm: float, phase: tuple[float, float] = (0.0, 0.0)
    ) -> list[Any]:
        """``count`` slices ``slice_mm`` apart, the middle one at the reference height, of the
        patient at ``phase``: the slices of ``patient_volume.render_volume``."""
        volumes = part("generators", "patient_volume", ("render_volume",))
        carry = part(
            "generators", "lesion_carry", ("rest_points", "sample_density", "cell_positions")
        )
        stacking = part("generators", "tissue_ops", ("stack", "tissue_mask"))
        healthy = volumes.render_volume(
            self.healthy, slices=count, slice_mm=slice_mm, phase=phase, **self.grid
        )
        volume, restore = stacking.stack(list(healthy), "a grown lesion")
        ny, nx = volume.pd.shape[-2:]
        x = carry.cell_positions(nx, volume.fov_mm[1], volume.oversample, self.density)
        y = carry.cell_positions(ny, volume.fov_mm[0], volume.oversample, self.density)
        planes = []
        for layer in healthy:
            z = x.new_tensor(layer.record["volume"]["z_mm"])
            at = carry.rest_points(self.rest, layer.record, x[None, :], y[:, None], z)
            planes.append(carry.sample_density(self.density, self.origin, self.spacing, *at))
        host = stacking.tissue_mask(volume, *self.hosts)
        density = torch.where(host, torch.stack(planes), 0.0)
        out = self.paint(volume, density, host, self.visible)
        slices = list(restore(out, lambda row: {**row, **self.record}))
        if self.pools and "tumour" in out.record:
            rows = zip(slices, density, healthy, strict=True)
            slices = [with_growth(m, u, clean.labels) for m, u, clean in rows]
        if self.grid_mm is None:
            return slices
        return [on_object_grid(m, self.matrix, pools=self.pools) for m in slices]


class LesionBodies:
    """The grown bodies of a scanner's patients; each is grown once and kept."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self._kept: OrderedDict[str, GrownBody | BodyCut] = OrderedDict()

    def of(
        self, patients: Any, patient_class: str, row: tuple[str, str, str | None], seed: int,
        grower: Any, *, field_t: float, device: Any,
    ) -> tuple[str, GrownBody]:  # fmt: skip
        """``(key, body)`` of this patient, grown now if it is not kept."""
        key = f"{patient_class}|{seed}|{field_t:g}|{device}"
        grow = partial(self._grow, patients, key, row, seed, grower, field_t, device)
        return key, self._keep(key, grow)

    def rendered(
        self, scanner: Any, patient_class: str, seed: int, field_t: float, *, disease: bool
    ) -> Any:
        """The analytic patient of ``scanner``: a slice of its grown body, or the one slice grown
        in plane."""
        maps = self.slices(scanner, patient_class, seed, field_t)
        if maps is not None:
            return maps
        return render_grown(
            scanner.patient_library(), self.config, scanner.generators, patient_class,
            scanner.classes[patient_class], seed, field_t=field_t, device=scanner.device,
            disease=disease,
        )  # fmt: skip

    def slices(
        self, scanner: Any, patient_class: str, seed: int, field_t: float, count: int = 1,
        slice_mm: float | None = None,
    ) -> Any:  # fmt: skip
        """The slices of an analytic patient of ``scanner`` whose lesion is grown as a body; None
        for any other patient. Without ``slice_mm``, the one slice of the anatomy's own thickness."""
        if is_rodent(patient_class):
            asked = {"field_t": field_t, "device": scanner.device, "slice_mm": slice_mm}
            layers = rodent_slices(self.config, patient_class, seed, count=count, **asked)
            return layers[0] if slice_mm is None else layers
        if patient_class in BODY_CLASSES:
            key = f"{patient_class}|{seed}|{field_t:g}|{scanner.device}"
            who = (patient_class, seed, field_t, scanner.device)
            cut = self._keep(key, partial(BodyCut.of, self.config, key, *who))
            layers = cut.layers(count, slice_mm or cut.slice_mm)
            return layers[0] if slice_mm is None else layers
        grower = scanner.generators.choose(patient_class, seed)
        if not in_three_dimensions(self.config, patient_class, grower):
            return None
        patients = twin_library()[2]
        row = scanner.classes[patient_class]
        _, body = self.of(
            patients, patient_class, row, seed, grower, field_t=field_t, device=scanner.device
        )
        if slice_mm is not None:
            return body.layers(count, slice_mm)
        return body.layers(1, body.slice_mm)[0]

    def _keep(self, key: str, make: Callable[[], Any]) -> Any:
        """What is kept at ``key``, made now if it is not."""
        with _KEEPING:
            if (body := self._kept.get(key)) is not None:
                self._kept.move_to_end(key)
        if body is None:
            body = make()
            with _KEEPING:
                while len(self._kept) >= _KEPT:
                    self._kept.popitem(last=False)
                self._kept[key] = body
        return body

    def redraw(self, maps: Any, phase: tuple[float, float]) -> Any:
        """The slice ``maps`` of a grown body at ``phase``."""
        return self.redraw_slab([maps], phase)[0]

    def redraw_slab(self, layers: list[Any], phase: tuple[float, float]) -> list[Any]:
        """The slices ``layers`` of a grown body at ``phase``."""
        body = self._kept[layers[0].record["lesion_volume"]]
        return body.layers(len(layers), layers[0].slice_mm, phase)

    def _box(
        self, patients: Any, spec: Any, fov: float, grower: Any, field_t: float, device: Any
    ) -> list[tuple[float, float]]:
        """``(z, y, x)`` mm the lesion can reach, from where the analytic one is."""
        volumes = part("generators", "patient_volume", ("render_volume",))
        stacking = part("generators", "tissue_ops", ("stack",))
        cells = math.ceil(fov / _COARSE_MM)
        count = 2 * int(_REACH_MM // _COARSE_SLICE_MM) + 1
        coarse = volumes.render_volume(
            spec, matrix=cells, fov_mm=fov, slices=count, slice_mm=_COARSE_SLICE_MM,
            field_t=field_t, device=device, oversample=1,
        )  # fmt: skip
        lesion = stacking.stack(list(coarse), "a grown lesion")[0].lesion >= 0.5
        if not bool(lesion.any()):
            raise ValueError("this patient has no lesion to take a site from")
        pixel = fov / cells
        first = (-_REACH_MM, -(cells // 2) * pixel, -(cells // 2) * pixel)
        steps = (_COARSE_SLICE_MM, pixel, pixel)
        found = lesion.nonzero()
        extent = [
            (o + float(lo) * h, o + float(hi) * h)
            for lo, hi, o, h in zip(found.amin(0), found.amax(0), first, steps, strict=True)
        ]
        choice = grower.choice
        if choice.days is None:
            volume = int(lesion.sum()) * pixel * pixel * _COARSE_SLICE_MM
            margin = max(_MARGIN_MM, (0.75 * volume / math.pi) ** (1 / 3))
        else:  # the reach of the front on the last day a patient can be scanned
            d = choice.d_grey_mm2_per_day * max(choice.white_over_grey, 1.0)
            margin = _MARGIN_MM + 2 * math.sqrt(d * choice.rho_per_day[1]) * choice.days[1]
        return [(lo - margin, hi + margin) for lo, hi in extent]

    def _grow(
        self, patients: Any, key: str, row: tuple[str, str, str | None], seed: int, grower: Any,
        field_t: float, device: Any,
    ) -> GrownBody:  # fmt: skip
        anatomy, pathology, stage = row
        fov, matrix = self.config.fov_mm[anatomy], self.config.matrix
        spec = patients.PatientSpec(anatomy, pathology, seed, stage=stage)
        spec = with_patient_options(self.config, spec)
        healthy = healthy_spec(spec)
        box = self._box(patients, spec, fov, grower, field_t, device)
        grid_mm = self.config.growth_grid_mm
        step = grid_mm or growth_grid().GRID_MM
        cells = growth_grid().grid_cells(fov, step)
        pixel = fov / cells
        (zlo, zhi), *plane = box
        low = math.floor(max(zlo, -_REACH_MM) / step)
        count = math.ceil(min(zhi, _REACH_MM) / step) - low + 1
        rows, cols = (
            slice(max(math.floor(lo / pixel) + cells // 2, 0),
                  min(math.ceil(hi / pixel) + cells // 2, cells - 1) + 1)
            for lo, hi in plane
        )  # fmt: skip
        volumes = part("generators", "patient_volume", ("render_volume",))
        stacking = part("generators", "tissue_ops", ("stack",))
        grid = {
            "matrix": cells, "fov_mm": fov, "field_t": field_t, "device": device, "oversample": 1,
        }  # fmt: skip
        diseased, clean = (
            crop_stack(
                stacking.stack(
                    list(volumes.render_volume(
                        s, slices=count, slice_mm=step, offset=low + count // 2, **grid
                    )),
                    "a grown lesion",
                )[0],
                rows, cols,
            )
            for s in (spec, healthy)
        )  # fmt: skip
        lesion = diseased.lesion >= 0.5
        proxy, host = host_maps(clean, lesion)
        density, record = grow_to_size(proxy, host, lesion, grower, seed)
        hosts = tuple(clean.label_names[i] for i in clean.labels[host].unique().tolist())
        reference = patients.render_patient(
            healthy, matrix=matrix, fov_mm=fov, field_t=field_t, device=device
        )
        if grid_mm is None:
            grid = {**grid, "matrix": matrix, "oversample": 2}
        return GrownBody(
            healthy=healthy,
            density=torch.where(host, density, 0.0),
            origin=(
                low * step,
                (rows.start - cells // 2) * pixel,
                (cols.start - cells // 2) * pixel,
            ),
            spacing=(step, pixel, pixel),
            paint=lesion_style(diseased, lesion),
            hosts=hosts,
            visible=grower.choice.visible_density,
            rest=reference.record,
            slice_mm=reference.slice_mm,
            record={
                "pathology": pathology,
                "stage": diseased.record.get("stage"),
                **record,
                "grown_grid_mm": step,
                "lesion_volume": key,
            },
            grid=grid,
            matrix=matrix,
            grid_mm=grid_mm,
            pools=self.config.saturation is not None,
        )
