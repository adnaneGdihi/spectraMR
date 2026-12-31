"""An analytic patient whose lesion is regrown by a generator: the same person without the disease,
a seed at each analytic lesion, the pathology's own tissue values in the grown shape. SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.core.native_extension import extension_submodule
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._growth_grid import (
    heterogeneous_growth,
    on_object_grid,
    render_grid,
    with_growth,
)
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec, with_patient_options
from spectramr.data.plane.datasets._scanner_twin_heart import moves
from spectramr.data.plane.datasets._twin_generators import (
    derived_seed,
    growth_library,
)

__all__ = [
    "grow_to_size",
    "grown_patient",
    "host_maps",
    "lesion_sites",
    "lesion_style",
    "render_grown",
]

#: Days a lesion may be read at when its size is that of the analytic one.
_SIZE_DAYS = (1.0, 4.0, *(float(d) for d in range(10, 911, 20)))
_SEEDS = 8
_FLUID = ("background", "air", "csf", "ventricle")
_GREY = ("cortical_grey", "deep_grey", "cerebellar_grey")
_WHITE = ("white_matter", "cerebellar_white")


def host_maps(maps: Any, lesion: torch.Tensor) -> tuple[Any, torch.Tensor]:
    """``maps`` relabelled so that growth moves through the organ the lesion lies in, and its mask.

    The brain's parenchyma, and elsewhere the tissues of ``maps`` under at least a twentieth of the
    lesion; all but grey matter take white matter's diffusion (an assumption outside the brain).
    """
    names = maps.label_names
    under = torch.bincount(maps.labels[lesion].long(), minlength=len(names))
    host = [
        n for i, n in enumerate(names)
        if n not in _FLUID and (n in _GREY + _WHITE or int(under[i]) >= 0.05 * int(lesion.sum()))
    ]  # fmt: skip
    mask = torch.zeros_like(lesion)
    for name in host:
        mask |= maps.labels == names.index(name)
    grey = torch.zeros_like(lesion)
    for name in (n for n in _GREY if n in names):
        grey |= maps.labels == names.index(name)
    other = next(i for i, n in enumerate(names) if n not in _GREY + _WHITE)
    labels = torch.where(mask & ~grey, names.index("white_matter"), other)
    labels = torch.where(grey, maps.labels.long(), labels)
    return replace(maps, labels=labels.to(maps.labels.dtype)), mask


def lesion_sites(lesion: torch.Tensor, host: torch.Tensor) -> list[tuple[int, ...]]:
    """The deepest host cell of each of the largest lesions, at most eight. In a stack, cells as
    deep as the deepest are many (a thin wall): the one nearest the lesion's centre is taken."""
    inside = (lesion & host).cpu().numpy()
    parts, count = ndimage.label(inside)
    if not count:
        raise ValueError("the analytic lesion lies in no tissue a lesion can grow in")
    sizes = ndimage.sum_labels(inside, parts, range(1, count + 1))
    order = sorted(range(1, count + 1), key=lambda i: -sizes[i - 1])[:_SEEDS]
    depth = ndimage.distance_transform_edt(inside)
    if inside.ndim == 3:
        for i, centre in zip(order, ndimage.center_of_mass(inside, parts, order), strict=True):
            away = sum((g - c) ** 2 for g, c in zip(np.ogrid[tuple(map(slice, inside.shape))], centre, strict=True))
            depth = np.where(parts == i, depth - 0.05 * np.sqrt(away), depth)
    return [tuple(ndimage.maximum_position(depth, parts, i)) for i in order]


def seeds_density(maps: Any, sites: list[tuple[int, ...]]) -> torch.Tensor | None:
    """The initial density of several seeds (2 mm Gaussians cut at 6 mm) on a slice or a stack;
    ``None`` for one."""
    if len(sites) == 1:
        return None
    spacing = [f / n for f, n in zip(maps.fov_mm, maps.pd.shape[-2:], strict=True)]
    if maps.pd.ndim == 3:
        spacing = [maps.slice_mm, *spacing]
    at = maps.pd.new_tensor(sites) * maps.pd.new_tensor(spacing)
    return heterogeneous_growth().seed_density(maps.pd.shape, spacing, at, at.new_ones(len(at)))


def lesion_style(diseased: Any, lesion: torch.Tensor) -> Callable[..., Any]:
    """``paint(healthy, density, host, visible)``: ``healthy`` with the tissue values of the
    pathology of ``diseased``, read under ``lesion``, where ``density`` reaches ``visible``."""
    tissue = extension_submodule(
        "a grown lesion needs a spectramr_io with tissue_ops.fill", "tissue_ops", ("fill",)
    )
    library = growth_library()
    names = diseased.label_names
    if "tumour_rim" in names and bool((diseased.labels[lesion] == names.index("tumour_rim")).any()):

        def tumour(healthy: Any, density: torch.Tensor, host: torch.Tensor, visible: float) -> Any:
            out = library.with_tumour(healthy, density, visible=visible)
            out = library.label_compartments(out, density)
            return replace(out, lesion=(density >= visible).float())

        return tumour
    label = names[int(torch.bincount(diseased.labels[lesion].long()).argmax())]
    values = {q: getattr(diseased, q)[lesion].median() for q in ("t1_ms", "t2_ms", "pd", "adc")}

    def focal(healthy: Any, density: torch.Tensor, host: torch.Tensor, visible: float) -> Any:
        region = (density >= visible) & host
        return replace(tissue.fill(healthy, region, values, label), lesion=region.float())

    return focal


def grow_to_size(
    proxy: Any, host: torch.Tensor, lesion: torch.Tensor, grower: Any, seed: int
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The density of ``grower``'s lesion, seeded at the parts of ``lesion``, and what to record.

    The scan day is drawn from the generator's ``days``; without them it is the day on which the
    grown lesion is closest in size to ``lesion``.
    """
    sites = lesion_sites(lesion, host)
    choice = grower.choice
    if choice.days is None:
        days: tuple[float, ...] = _SIZE_DAYS
    else:
        a = float(torch.rand(1, generator=generator_from_seed(derived_seed(seed, "day"))))
        days = (choice.days[0] + a * (choice.days[1] - choice.days[0]),)
    params = grower.params(seed)
    densities, extra = grower.densities(
        proxy, sites[0], days, params, seed, seeds_density(proxy, sites)
    )
    visible = choice.visible_density
    sizes = torch.stack([(u >= visible).sum() for u in densities]).tolist()
    seen = [i for i, n in enumerate(sizes) if n]
    if not seen:
        raise ValueError(
            f"the grown lesion is invisible at {visible}: raise the generator's days or rho_per_day"
        )
    if lesion.ndim == 3:  # a day whose lesion reaches the slice it was seeded in, if any does
        seen = [i for i in seen if bool((densities[i][sites[0][0]] >= visible).any())] or seen
    target = int(lesion.sum())
    at = min(seen, key=lambda i: abs(sizes[i] - target))
    record = {
        "generator": grower.name, "day": days[at], "seeds": len(sites), "rho_per_day": params.rho,
        "size_over_analytic": sizes[at] / target, **extra,
    }  # fmt: skip
    return densities[at], record


def grown_patient(
    diseased: Any, healthy: Any, grower: Any, seed: int, *, keep_growth: bool = False
) -> Any:
    """``diseased`` with its lesion regrown by ``grower``, on the same grid. ``keep_growth``: the maps
    of a tumour hold its density, by which its tissue blends into the host."""
    lesion = diseased.lesion >= 0.5
    if not bool(lesion.any()):
        raise ValueError("this patient has no lesion to take a site from")
    proxy, host = host_maps(healthy, lesion)
    density, record = grow_to_size(proxy, host, lesion, grower, seed)
    record["area_over_analytic"] = record.pop("size_over_analytic")
    out = lesion_style(diseased, lesion)(healthy, density, host, grower.choice.visible_density)
    blends = keep_growth and "tumour" in out.record
    out = replace(out, record={**diseased.record, **record})
    return with_growth(out, density, healthy.labels) if blends else out


def render_grown(
    patients: Any, config: Any, generators: Any, patient_class: str,
    row: tuple[str, str, str | None], seed: int, *, field_t: float, device: Any, disease: bool,
) -> Any:  # fmt: skip
    """The patient of ``patient_class``, its lesion regrown where ``generators`` names a grower."""
    anatomy, pathology, stage = row
    grower = generators.choose(patient_class, seed)
    grid = config.growth_grid_mm if disease or grower is not None else None
    fov = config.fov_mm[anatomy]
    kwargs = {
        **render_grid(config.matrix, fov, grid),
        "fov_mm": fov,
        "field_t": field_t,
        "device": device,
    }
    spec = patients.PatientSpec(anatomy, pathology, seed, stage=stage)
    spec = with_patient_options(config, spec, patient_class)
    maps = patients.render_patient(spec, **kwargs)
    if grower is not None:
        healthy = patients.render_patient(healthy_spec(spec), **kwargs)
        maps = grown_patient(maps, healthy, grower, seed, keep_growth=config.saturation is not None)
    if grower is None or grid is None or disease:
        return maps
    return on_object_grid(maps, config.matrix, pools=config.saturation is not None)


def in_three_dimensions(config: Any, patient_class: str, grower: Any) -> bool:
    """Whether the lesion of ``grower`` is grown as a body: the item cuts slices out of it, the
    organ moves through the slice, or its network draws 3-D fields."""
    if grower is None:
        return False
    if ITEM_KINDS[config.item].slab or getattr(grower.choice, "dimensions", 2) == 3:
        return True
    return any(moves(config, patient_class.split("/")[0]))
