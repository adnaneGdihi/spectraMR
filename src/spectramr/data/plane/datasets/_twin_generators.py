"""The lesion generators of ``data.scanner_twin.generators``, one registry. A generator grows cell
densities from a seed; the densities come back on the knots ``tumour_growth.with_tumour`` reads.
All shapes are SIMULATED."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_generators import (
    FisherKppGenerator,
    choice_key,
)
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.frozen_weights_port import frozen_loader
from spectramr.core.native_extension import extension_submodule
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._growth_grid import heterogeneous_growth
from spectramr.models.registry import get_model_class

__all__ = ["DEFAULT_DAYS", "GENERATOR_REGISTRY", "Generators", "derived_seed", "register_generator"]

#: ``learned.dimensions`` to the model its checkpoint is of.
_PRIORS = {2: "lesion_growth_prior", 3: "lesion_growth_prior_3d"}
#: Scan days of a patient whose size no analytic lesion gives.
DEFAULT_DAYS = (180.0, 480.0)
GENERATOR_REGISTRY: dict[str, type] = {}


def register_generator(name: str):
    def add(cls: type) -> type:
        GENERATOR_REGISTRY[name] = cls
        return cls

    return add


def derived_seed(seed: int, role: str) -> int:
    """A stream of a patient's seed for ``role``, apart from every draw made with the seed itself."""
    return int.from_bytes(hashlib.sha256(f"{role}:{seed}".encode()).digest()[:7], "big")


def growth_library() -> Any:
    user = "a grown lesion needs a spectramr_io with tumour_growth"
    names = ("grow_tumour", "with_tumour", "label_compartments", "DENSITY_KNOTS", "GrowthParams")
    return extension_submodule(user, "tumour_growth", names)


class _Grower:
    """One entry of a generators list; built once, its weights loaded once."""

    def __init__(self, choice: Any) -> None:
        self.choice, self.name, self.weights = choice, choice.name, None

    def params(self, seed: int, rho: float | None = None) -> Any:
        c = self.choice
        if rho is None:
            a = float(torch.rand(1, generator=generator_from_seed(derived_seed(seed, "rho"))))
            rho = c.rho_per_day[0] + a * (c.rho_per_day[1] - c.rho_per_day[0])
        return growth_library().GrowthParams(
            rho, c.d_grey_mm2_per_day, c.d_grey_mm2_per_day * c.white_over_grey
        )

    def densities(
        self, maps: Any, site: tuple[int, ...], days: Any, params: Any, seed: int, initial: Any
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """The density at each of ``days`` on the grid of ``maps``, and what to record."""
        raise NotImplementedError

    def course_params(self, maps: Any, seed: int) -> Any:
        """The rates the patient's lesion was grown with."""
        return self.params(seed, maps.record.get("rho_per_day"))

    def course_args(self, maps: Any, seed: int) -> dict[str, Any]:
        """What ``patient_course.course`` grows a tumour of this patient with."""
        return {"params": self.course_params(maps, seed)}

    def record(self) -> dict[str, Any]:
        out = stated(self.choice)
        if self.weights is not None:
            out["weights"] = self.weights.stamp()
        return out

    def load(self, model: str) -> Any:
        """``model`` with the frozen weights of the choice's checkpoint."""
        c = self.choice
        module = get_model_class(model)()
        self.weights = frozen_loader()(
            module, Path(c.checkpoint), "generator", torch.device("cpu"),
            training_people=c.training_people, sha256=c.sha256,
        )  # fmt: skip
        return module


@register_generator("fisher_kpp")
class _FisherKpp(_Grower):
    def densities(self, maps, site, days, params, seed, initial):
        grown = growth_library().grow_tumour(maps, site, days, params, initial=initial)
        return grown, {}


@register_generator("heterogeneous")
class _Heterogeneous(_Grower):
    def __init__(self, choice: Any) -> None:
        super().__init__(choice)
        own = choice.fields
        self.fields = heterogeneous_growth().HeterogeneousGrowth() if own is None else own.library()

    def densities(self, maps, site, days, params, seed, initial):
        library = heterogeneous_growth()

        grown: list[torch.Tensor] = []

        def grow(draw: int) -> list[torch.Tensor]:
            grown[:] = library.grow_heterogeneous(
                maps, site, days, params, self.fields,
                seed=seed, draw=draw, initial=initial,
            )  # fmt: skip
            # In a stack the lesion must show in its own slice, not only in a satellite's.
            return [u[site[0]] for u in grown] if maps.pd.ndim == 3 else grown

        _, draw = library.first_visible(grow, self.fields, self.choice.visible_density)
        return [library.tissue_density(u, self.fields) for u in grown], {"tumour_redraws": draw}

    def course_args(self, maps, seed):
        return {"params": self.course_params(maps, seed), "growth": self.fields}


@register_generator("kan")
class _Kan(_Grower):
    def __init__(self, choice: Any) -> None:
        super().__init__(choice)
        self.trained = None if choice.checkpoint is None else self.load("kan_growth_law")

    def law(self, device: Any, seed: int) -> Any:
        """The tables of the patient's law: the checkpoint's, or the coefficients of the config,
        drawn about them with ``coefficient_std``."""
        model = self.trained
        if model is None:
            model = get_model_class("kan_growth_law")()
            gen = generator_from_seed(derived_seed(seed, "kan"))
            rows = (self.choice.reaction_coefficients, self.choice.diffusion_coefficients)
            for curve, row in zip(model.curves(), rows, strict=True):
                values = torch.zeros(10) if row is None else torch.tensor(row)
                curve_values = values + self.choice.coefficient_std * torch.randn(10, generator=gen)
                model.set_coefficients(curve, curve_values)
        rate, diffusion = model.tables()
        library = extension_submodule(
            "generator kan needs a spectramr_io with a tabulated growth law",
            "tumour_growth",
            ("GrowthLaw",),
        )
        return library.GrowthLaw(rate.detach().to(device), diffusion.detach().to(device))

    def densities(self, maps, site, days, params, seed, initial):
        law = self.law(maps.pd.device, seed)
        grown = growth_library().grow_tumour(maps, site, days, params, initial=initial, law=law)
        return grown, {}

    def course_args(self, maps, seed):
        return {"params": self.course_params(maps, seed), "law": self.law(maps.pd.device, seed)}


@register_generator("learned")
class _Learned(_Grower):
    def __init__(self, choice: Any) -> None:
        super().__init__(choice)
        self.prior = self.load(_PRIORS[choice.dimensions])

    def densities(self, maps, site, days, params, seed, initial):
        cell = maps.fov_mm[0] / maps.pd.shape[-2]
        if self.choice.dimensions == 3:
            fields, levels = self._body_fields(maps, site, params, seed)
            return self._grown(maps, site, days, params, initial, fields, levels), {}
        if abs(cell - self.prior.cell_mm) > 0.01 * self.prior.cell_mm:
            raise ValueError(
                f"generator learned draws fields on a {self.prior.cell_mm:g} mm grid, got {cell:g} mm"
            )
        fields, levels = self._fields(maps, site[-2:], params, seed)
        return self._grown(maps, site, days, params, initial, fields, levels), {}

    def _grown(self, maps, site, days, params, initial, fields, levels) -> list[torch.Tensor]:
        grown = growth_library().grow_tumour(
            maps, site, days, params, initial=initial, fields=fields
        )
        levels = SimpleNamespace(rim=float(levels[1]), core=float(levels[2]))
        library = heterogeneous_growth()
        return [library.tissue_density(u, levels) for u in grown]

    def _anatomy(self, maps: Any, params: Any) -> torch.Tensor:
        """``D / d_white`` of the tissues of ``maps``: 1 in white matter, 0 where no cell goes."""
        d = torch.zeros(maps.pd.shape, device=maps.pd.device)
        ratio = params.d_grey / params.d_white
        for index, label in enumerate(maps.label_names):
            if label in ("white_matter", "cerebellar_white"):
                d[maps.labels == index] = 1.0
            elif label in ("cortical_grey", "deep_grey", "cerebellar_grey"):
                d[maps.labels == index] = ratio
        return d

    def _latent_noise(self, model: Any, seed: int, device: Any) -> torch.Tensor:
        gen = generator_from_seed(derived_seed(seed, "z"))
        return torch.randn(1, model.latent, generator=gen).to(device)

    def _body_fields(self, maps: Any, site: tuple[int, ...], params: Any, seed: int) -> tuple:
        """The 3-D prior's fields around ``site`` of the stack ``maps``."""
        if maps.pd.ndim != 3:
            raise ValueError("generator learned with dimensions: 3 grows a stack of slices")
        anatomy = maps.record.get("anatomy", "brain")
        trained = None if self.weights is None else self.weights.about.get("anatomy")
        if trained is not None and trained != anatomy:
            raise ValueError(f"generator learned: a prior of {trained!r} cannot shape {anatomy!r}")
        device = maps.pd.device
        model = self.prior.to(device)
        spacing = (maps.slice_mm, maps.fov_mm[0] / maps.pd.shape[-2], maps.fov_mm[1] / maps.pd.shape[-1])
        d_scale, r0, r1 = model.fields_on(
            self._anatomy(maps, params), spacing, site, self._latent_noise(model, seed, device)
        )
        fields_of = extension_submodule(
            "generator learned needs a spectramr_io with growth coefficient fields",
            "tumour_growth",
            ("GrowthFields",),
        ).GrowthFields
        return fields_of(d_scale, params.rho * r0, params.rho * r1), model.levels()

    @torch.no_grad()
    def _fields(self, maps: Any, site: tuple[int, int], params: Any, seed: int) -> tuple:
        """Fields from a latent of the prior in a crop round ``site``; published rates outside."""
        fields_of = extension_submodule(
            "generator learned needs a spectramr_io with growth coefficient fields",
            "tumour_growth",
            ("GrowthFields",),
        ).GrowthFields
        device = maps.pd.device
        model = self.prior.to(device)
        size, half = model.anatomy_grid, model.anatomy_grid // 2
        d = self._anatomy(maps, params)
        window = (..., slice(site[0], site[0] + size), slice(site[1], site[1] + size))
        anatomy = torch.nn.functional.pad(d, (half,) * 4)[window][None, None]
        noise = self._latent_noise(model, seed, device)
        d_scale, r0, r1 = model.fields(model.draw(noise), anatomy)
        # As differences from neutral: zero padding then leaves the published rates outside.
        crop = torch.cat([d_scale.log(), r0 / model.rate - 1, r1 / model.rate])
        full = torch.nn.functional.pad(torch.zeros_like(d), (half,) * 4).expand(3, -1, -1).clone()
        full[window] = crop
        back = full[:, half:-half, half:-half]
        fields = fields_of(back[0].exp(), params.rho * (1 + back[1]), params.rho * back[2])
        return fields, model.levels()

    def course_args(self, maps, seed):
        raise ValueError("generator learned has no time course")


class Generators:
    """The growers of ``config.generators``; :meth:`choose` draws one per patient."""

    def __init__(self, config: Any) -> None:
        #: Per key, each entry with its grower; ``None`` for the analytic shape.
        self.growers = {
            key: [(row, cls(row) if (cls := GENERATOR_REGISTRY.get(row.name)) else None) for row in rows]
            for key, rows in config.generators.items()
        }  # fmt: skip
        #: A measured tumour with no entry is grown by Fisher-KPP.
        self.default = _FisherKpp(FisherKppGenerator(name="fisher_kpp"))

    def choose(self, patient_class: str, seed: int) -> _Grower | None:
        """The grower of this patient; ``None`` for the analytic shape and classes with no entry."""
        key = choice_key(list(self.growers), patient_class)
        if key is None:
            return None
        rows = self.growers[key]
        weights = torch.tensor([row.weight for row, _ in rows])
        gen = generator_from_seed(derived_seed(seed, "generator"))
        at = 0 if len(rows) == 1 else int(torch.multinomial(weights, 1, generator=gen))
        return rows[at][1]

    def refuse_measured(self, measured: Any, classes: Any) -> None:
        """Raise when a checkpoint was trained on a volunteer a measured class would use it on."""
        everyone = [*measured.train, *measured.probe, *measured.heldout]
        for patient_class in (c for c in classes if c.startswith("brain/measured")):
            key = choice_key(list(self.growers), patient_class)
            for _, grower in self.growers.get(key, []):
                if grower is not None and grower.weights is not None:
                    grower.weights.refuse_people(everyone, use="used")

    def record(self) -> dict[str, Any]:
        return {
            key: [
                grower.record() if grower is not None else stated(row)
                for row, grower in rows
            ]
            for key, rows in self.growers.items()
        }
