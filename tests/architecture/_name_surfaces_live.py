"""Live half of the one-name-per-class gate: what the populated registries resolve.

Classes are read out of the registries and compared by identity (``is``); nothing is
instantiated and no model is built. Every lookup raises on failure -- a surface that
silently measured zero would pass the ratchet while covering nothing.

Entry shapes, one baseline line per membership:

* ``alias <registry>[<spelling>] -> <canonical>`` -- a runtime-populated alias table.
* ``m2o <surface>: <module.Class> <- <name>`` -- ``name`` is one of several names that
  resolve to that same object.
* ``differs model_factory[<name>]: <built> != <MODEL_REGISTRY class>`` -- the factory
  bucket overwrote the class MODEL_REGISTRY reports for ``name``.
* ``factory_only <bucket>[<name>]`` / ``registry_only [<name>]`` -- a model name only one
  of the two tables knows.
* ``two_banks degradation[<name>]`` -- a degradation name both the registry and the
  digital twin's native axes answer to.

Not a test module (underscore-prefixed).
"""

from __future__ import annotations

import importlib
import logging
from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import Any

# The partial-import size of MODEL_REGISTRY (tests/architecture/
# test_registered_models_are_modules.py); a count at or below it means the census ran
# against a half-populated registry and would read plausible and green.
PARTIAL_MODEL_REGISTRY = 269


def qualname(obj: Any) -> str:
    return (
        f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', type(obj).__qualname__)}"
    )


def many_to_one(surface: str, mapping: Mapping[str, Any], target: Callable[[Any], Any]) -> set[str]:
    """``m2o`` entries for every name that shares its resolved object with another name."""
    if not mapping:
        raise AssertionError(
            f"one-name gate: surface {surface!r} is empty -- the census covers nothing"
        )
    groups: dict[Any, list[str]] = defaultdict(list)
    objects: dict[Any, Any] = {}
    for name, value in mapping.items():
        obj = target(value)
        if obj is None or obj == ():
            raise AssertionError(f"one-name gate: {surface}[{name!r}] resolves to nothing")
        # A tuple target is a set of callables: two names share it only if all are shared.
        key = tuple(id(o) for o in obj) if isinstance(obj, tuple) else id(obj)
        groups[key].append(name)
        objects[key] = obj[0] if isinstance(obj, tuple) else obj
    return {
        f"m2o {surface}: {qualname(objects[key])} <- {name}"
        for key, names in groups.items()
        if len(names) > 1
        for name in names
    }


def alias_entries(registry: str, aliases: Mapping[str, str]) -> set[str]:
    return {f"alias {registry}[{k}] -> {v}" for k, v in aliases.items() if k != v}


def model_registry_aliases(model_registry: Mapping[str, dict]) -> set[str]:
    """``register_model(aliases=...)`` stores one metadata dict under several keys."""
    first: dict[int, str] = {}
    out: set[str] = set()
    for name, meta in model_registry.items():
        owner = first.setdefault(id(meta), name)
        if owner != name:
            out.add(f"alias model_registry[{name}] -> {owner}")
    return out


def factory_entries(
    generators: Mapping[str, Any],
    discriminators: Mapping[str, Any],
    model_registry: Mapping[str, dict],
) -> set[str]:
    """Divergence and one-sided names between the factory and MODEL_REGISTRY."""
    out: set[str] = set()
    for bucket, table in (("generator", generators), ("discriminator", discriminators)):
        for name, cls in table.items():
            meta = model_registry.get(name)
            if meta is None:
                out.add(f"factory_only {bucket}[{name}]")
            elif cls is not meta["class"]:
                out.add(
                    f"differs model_factory[{name}]: {qualname(cls)} != {qualname(meta['class'])}"
                )
    for name in model_registry:
        if name not in generators and name not in discriminators:
            out.add(f"registry_only [{name}]")
    return out


def _attr(module: str, path: str) -> Any:
    obj: Any = importlib.import_module(module)
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _strategy_class(dotted: str) -> type:
    module, name = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def _same(value: Any) -> Any:
    return value


# (surface, module, attribute, module to import first so decorators have run, target)
_REGISTRIES: tuple[tuple[str, str, str, str | None, Callable[[Any], Any]], ...] = (
    (
        "loss",
        "spectramr.models.losses.registry",
        "LossRegistry._custom_losses",
        "spectramr.models.losses",
        _same,
    ),
    (
        "metric",
        "spectramr.core.metrics.registry",
        "MetricsRegistry._metrics",
        "spectramr.core.metrics",
        _same,
    ),
    (
        "sampler",
        "spectramr.models.diffusion.samplers.registry",
        "SamplerRegistry._samplers",
        "spectramr.models.diffusion.samplers",
        _same,
    ),
    (
        "optimizer",
        "spectramr.infrastructure.training.optimizer_registry",
        "OptimizerRegistry._registry",
        None,
        _same,
    ),
    (
        "scheduler",
        "spectramr.infrastructure.training.scheduler_system",
        "SCHEDULER_REGISTRY",
        None,
        _same,
    ),
    (
        "sampling_pattern",
        "spectramr.infrastructure.physics.sampling.registry",
        "_ACCELERATOR_REGISTRY",
        None,
        _same,
    ),
    (
        "degradation",
        "spectramr.infrastructure.physics.degradations.registry",
        "DEGRADATION_REGISTRY",
        None,
        lambda spec: tuple(spec.implementations[m] for m in sorted(spec.implementations)),
    ),
    ("block", "spectramr.models.blocks.block_registry", "BLOCK_REGISTRY", None, _same),
    ("backbone", "spectramr.models.generators.backbone_builders", "BACKBONE_BUILDERS", None, _same),
    ("conditioner", "spectramr.models.conditioning.encoders", "_CONDITIONER_REGISTRY", None, _same),
    ("hypernet", "spectramr.models.blocks.hypernet_api", "_HYPERNET_REGISTRY", None, _same),
    ("init_scheme", "spectramr.models.initialization.schemes", "INIT_SCHEME_REGISTRY", None, _same),
    (
        "calibration_score",
        "spectramr.infrastructure.calibration.score_registry",
        "CALIBRATION_SCORE_REGISTRY",
        None,
        _same,
    ),
    (
        "transform",
        "spectramr.data.chain.registry",
        "TRANSFORM_REGISTRY",
        "spectramr.data.plane.project",
        lambda reg: reg.cls,
    ),
    (
        "adapter",
        "spectramr.data.adapters.registry",
        "ADAPTER_REGISTRY",
        "spectramr.data.adapters",
        lambda reg: reg["class"],
    ),
    (
        "dataset",
        "spectramr.data.builders.dataset_routes",
        "DATASET_REGISTRY",
        "spectramr.data.builders.dataset_instantiator",
        lambda reg: reg.fn,
    ),
)
# Tables filled by decorators at import time; literal alias tables are the static scan's.
_LIVE_ALIAS_TABLES: tuple[tuple[str, str, str], ...] = (
    # LossRegistry._aliases and MetricsRegistry._aliases were deleted with the 2026-11-26
    # canonical-names-only decision, as SamplerRegistry._aliases was before them; the static
    # scan still flags any alias table reintroduced by name.
)


def live_inputs() -> dict[str, Any]:
    """Every live table the census reads, imported and populated, as plain mappings."""
    logging.disable(logging.CRITICAL)
    try:
        from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
        from spectramr.models.factories.model_factory import ModelFactory
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        if len(MODEL_REGISTRY) <= PARTIAL_MODEL_REGISTRY:
            raise AssertionError(
                f"MODEL_REGISTRY holds {len(MODEL_REGISTRY)} names: populated only partially"
            )
        factory = ModelFactory()
        registries = {}
        for surface, module, attr, pre, target in _REGISTRIES:
            if pre:
                importlib.import_module(pre)
            registries[surface] = (dict(_attr(module, attr)), target)
        return {
            "model_registry": dict(MODEL_REGISTRY),
            "generators": dict(factory._registry._generators),
            "discriminators": dict(factory._registry._discriminators),
            "strategies": dict(TrainingStrategyFactory.STRATEGY_CLASS_PATHS),
            "native_degradations": frozenset(NATIVE_DEGRADATION_AXES),
            "registries": registries,
            "alias_tables": {
                name: dict(_attr(mod, attr)) for name, mod, attr in _LIVE_ALIAS_TABLES
            },
        }
    finally:
        logging.disable(logging.NOTSET)


def live_entries(inputs: Mapping[str, Any]) -> set[str]:
    """All live-surface entries for one set of :func:`live_inputs`."""
    models = inputs["model_registry"]
    out = model_registry_aliases(models)
    out |= many_to_one("model_registry", models, lambda meta: meta["class"])
    out |= many_to_one("model_factory.generator", inputs["generators"], _same)
    out |= many_to_one("model_factory.discriminator", inputs["discriminators"], _same)
    out |= factory_entries(inputs["generators"], inputs["discriminators"], models)
    out |= many_to_one("strategy", inputs["strategies"], _strategy_class)
    for surface, (mapping, target) in inputs["registries"].items():
        out |= many_to_one(surface, mapping, target)
    for name, table in inputs["alias_tables"].items():
        out |= alias_entries(name, table)
    degradations = inputs["registries"]["degradation"][0]
    out |= {
        f"two_banks degradation[{n}]"
        for n in sorted(inputs["native_degradations"] & set(degradations))
    }
    return out
