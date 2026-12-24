"""Planted violations for the constructor-owner gate (non-negotiable 15).

``tests/architecture/test_constructor_owners.py`` claims every SSOT component is
constructed only by the sites in its owner table. Each rule is planted once as a
direct call in a non-owner module, each call shape the scanner claims to resolve is
planted on one rule, and the ratchet's edges (stale owner site, stale or raised
baseline count, malformed baseline, unparseable file) are planted against the real
gate functions. Compliant code, including the owner sites themselves, must stay green.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.architecture._constructor_owner_table import RULES
from tests.architecture.test_constructor_owners import (
    parse_baseline,
    scan_tree,
    stale_sites,
    violations,
)

PLANT = "src/spectramr/plant/site.py"
_EMA = "from spectramr.infrastructure.optimization.ema import ModelEma\n"
# Stub defining modules, so re-export and subclass shapes resolve inside the tree.
_STUBS = {
    "src/spectramr/infrastructure/optimization/ema.py": "class ModelEma:\n    pass\n",
    "src/spectramr/infrastructure/accelerator/device_manager.py": "class DeviceManager:\n    pass\n",
}


def _red(tmp_path: Path, body: str, extra: dict[str, str] | None = None) -> list[str]:
    """Gate violations that name the plant, with no baseline debt."""
    for rel, text in {**_STUBS, **(extra or {}), PLANT: body}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return [v for v in violations(scan_tree(tmp_path), {}) if PLANT in v]


# One direct call per rule in a non-owner module.
PER_RULE = {
    "training_settings": "from spectramr.config.settings import TrainingSettings\n"
    "def f(p):\n    return TrainingSettings.from_yaml(p)\n",
    "data_pipeline_director": "from spectramr.infrastructure.builders.directors."
    "data_pipeline_director import DataPipelineDirector\ndef f(c):\n    return DataPipelineDirector(c)\n",
    "build_container": "from spectramr import bootstrap\ndef f(c):\n    return bootstrap.build_container(c)\n",
    "init_container": "from spectramr.infrastructure.di.di_container import init_container\n"
    "def f():\n    return init_container()\n",
    "model_ema": _EMA + "def f(m):\n    return ModelEma(m)\n",
    "metrics_tracker": "from spectramr.infrastructure.services.metrics_tracker import MetricsTracker\n"
    "def f():\n    return MetricsTracker()\n",
    "logging_service_factory_create": "from spectramr.infrastructure.services.logging_service "
    "import LoggingServiceFactory\ndef f(c):\n    return LoggingServiceFactory.create(c)\n",
    "checkpoint_store": "from spectramr.infrastructure.checkpointing.facade import CheckpointStore\n"
    "def f():\n    return CheckpointStore()\n",
    "device_manager": "from spectramr.infrastructure.services.device_manager import DeviceManager\n"
    "def f():\n    return DeviceManager()\n",
    "open_tensorboard": "def f(svc):\n    return svc.open_tensorboard('x')\n",
    "model_factory": "from spectramr.models.factories.model_factory import ModelFactory\n"
    "def f():\n    return ModelFactory()\n",
}
# Run-scoped components (``_constructor_owner_table_run.py``): one direct call each.
_TB = "spectramr.infrastructure.training.builders."
_M4 = "spectramr.data.m4raw."
PER_RULE.update(
    {
        "training_environment_director": f"from {_TB}director import TrainingEnvironmentDirector\n"
        "def f(c):\n    return TrainingEnvironmentDirector(c)\n",
        "model_builder": f"from {_TB}model_builder import ModelBuilder\n"
        "def f(c, d):\n    return ModelBuilder(c, d)\n",
        "generator_builder": "from spectramr.infrastructure.builders.leaf.model_builders "
        "import GeneratorBuilder\ndef f(c, d):\n    return GeneratorBuilder(c, d)\n",
        "loss_builder": f"from {_TB}loss_builder import LossBuilder\n"
        "def f(c, d):\n    return LossBuilder(c, d)\n",
        "data_builder": f"from {_TB}data_builder import DataBuilder\ndef f(c):\n    return DataBuilder(c)\n",
        "optimization_builder": f"from {_TB}optimization_builder import OptimizationBuilder\n"
        "def f(c):\n    return OptimizationBuilder(c)\n",
        "loss_computer": "from spectramr.models.losses.computers.base import BaseLossComputer\n"
        "def f(c, d):\n    return BaseLossComputer(c, d)\n",
        "validation_metrics_factory": "from spectramr.core.metrics.computer import "
        "create_validation_metrics_computer\ndef f(m):\n    return create_validation_metrics_computer(m)\n",
        "validation_metrics_computer": "from spectramr.core.metrics.computer import "
        "ValidationMetricsComputer\ndef f(m):\n    return ValidationMetricsComputer(m)\n",
        "kspace_undersampling_process": "from spectramr.models.diffusion.kspace_process.process import "
        "KSpaceUndersamplingProcess\ndef f():\n    return KSpaceUndersamplingProcess()\n",
        "forward_process": "from spectramr.models.diffusion.forward_process_registry import "
        "build_forward_process\ndef f():\n    return build_forward_process('cartesian')\n",
        "kspace_accelerator": "from spectramr.infrastructure.physics.sampling.factory import "
        "create_kspace_accelerator\ndef f():\n    return create_kspace_accelerator('random')\n",
        "noise_covariance_store": f"from {_M4}noise_covariance_store import "
        "NoiseCovarianceStore\ndef f(r):\n    return NoiseCovarianceStore.declared(r, 'raise')\n",
        "nex_shift_store": f"from {_M4}nex_shift_store import NexShiftStore\n"
        "def f(r):\n    return NexShiftStore.declared(r, 'raise')\n",
        "coil_map_source": f"from {_M4}coil_map_source import CoilMapSource\n"
        "def f(r):\n    return CoilMapSource(r)\n",
    }
)


# Per-call and per-process components (``_constructor_owner_table_runtime.py``).
_WC = "spectramr.infrastructure.validation.witness.checks."
PER_RULE.update(
    {
        "audit_twin_process": f"from {_WC}schedule_certification_common import "
        "build_process_from_config\ndef f(d):\n    return build_process_from_config(d)\n",
        "kspace_mask_generator": "from spectramr.infrastructure.training.utils.kspace_masks "
        "import KSpaceMaskGenerator\ndef f(n):\n    return KSpaceMaskGenerator(n)\n",
        "reverse_sampler": "from spectramr.models.diffusion.samplers.registry import get_sampler\n"
        "def f(m):\n    return get_sampler('cold_mri', model=m)\n",
        "sampler_registry_get": "from spectramr.models.diffusion.samplers.registry import "
        "SamplerRegistry\ndef f():\n    return SamplerRegistry.get('dds')\n",
        "cold_mri_sampler": "from spectramr.models.diffusion.cold_mri_sampler import "
        "ColdMRISampler\ndef f(m):\n    return ColdMRISampler(m, 8, kspace_log_scaled=False)\n",
        "cold_mri_reverse_process": "from spectramr.models.diffusion.kspace_process.sampler import "
        "PhysicsInformedColdDiffusion\ndef f(m):\n    return PhysicsInformedColdDiffusion(m, 8)\n",
        "deepspeed_engine": "from spectramr.infrastructure.distributed.deepspeed_backend.runtime "
        "import initialize_deepspeed_engine\ndef f(m):\n    return initialize_deepspeed_engine(m)\n",
        "plane_patch_queue": "from spectramr.data.plane.queue import Queue\n"
        "def f(d):\n    return Queue(d)\n",
        "plane_spec": "from spectramr.data.plane_spec.spec import build_plane_spec\n"
        "def f(s):\n    return build_plane_spec(s)\n",
    }
)
_SCOPED = {"get_metric_in_training_builders", "ema_shadow_copy"}


def test_every_rule_has_a_plant() -> None:
    assert set(PER_RULE) | _SCOPED == {r.key for r in RULES}


@pytest.mark.parametrize("key", sorted(PER_RULE))
def test_direct_call_outside_owner_is_red(tmp_path: Path, key: str) -> None:
    red = _red(tmp_path, PER_RULE[key])
    assert len(red) == 1 and red[0].startswith(f"[{key}] ")


def test_get_metric_inside_training_builders_is_red(tmp_path: Path) -> None:
    rel = "src/spectramr/infrastructure/training/builders/plant.py"
    body = "from spectramr.core.metrics.registry import get_metric\ndef f():\n    return get_metric('psnr')\n"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(body, encoding="utf-8")
    red = violations(scan_tree(tmp_path), {})
    assert [v for v in red if v.startswith("[get_metric_in_training_builders] ") and rel in v]


SHAPES = {
    "aliased_from_import": "from spectramr.infrastructure.optimization.ema import ModelEma as E\n"
    "def f(m):\n    return E(m)\n",
    "module_alias_attribute": "import spectramr.infrastructure.optimization.ema as em\n"
    "def f(m):\n    return em.ModelEma(m)\n",
    "from_package_import_module": "from spectramr.infrastructure.optimization import ema\n"
    "def f(m):\n    return ema.ModelEma(m)\n",
    "function_local_import": "def f(m):\n    " + _EMA + "    return ModelEma(m)\n",
    "relative_import": "from ..infrastructure.optimization.ema import ModelEma\ndef f(m):\n    return ModelEma(m)\n",
    "comprehension": _EMA + "def f(ms):\n    return [ModelEma(m) for m in ms]\n",
    "lambda": _EMA + "make = lambda m: ModelEma(m)\n",
    "getattr_string": "from spectramr.infrastructure.optimization import ema\n"
    "def f(m):\n    return getattr(ema, 'ModelEma')(m)\n",
    "rebound_alias": _EMA + "Factory = ModelEma\ndef f(m):\n    return Factory(m)\n",
    "subclass": _EMA + "class MyEma(ModelEma):\n    pass\ndef f(m):\n    return MyEma(m)\n",
    "unresolvable_head": "def f(self, m):\n    return self.ema_mod.ModelEma(m)\n",
    "aliased_class_method": "from spectramr.config.settings import TrainingSettings as TS\n"
    "def f(d):\n    return TS.model_validate(d)\n",
    "getattr_method": "from spectramr.config.settings import TrainingSettings\n"
    "def f(p):\n    return getattr(TrainingSettings, 'from_yaml')(p)\n",
    "direct_class_call": "from spectramr.config.settings import TrainingSettings\n"
    "def f(d):\n    return TrainingSettings(**d)\n",
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_call_shape_is_red(tmp_path: Path, shape: str) -> None:
    assert len(_red(tmp_path, SHAPES[shape])) == 1


REEXPORTS = {
    "package_reexport": "from .ema import ModelEma\n",
    # Renamed, so only re-export following (not the name fallback) can attribute it.
    "renamed_reexport": "from .ema import ModelEma as Ema\n",
    "lazy_getattr_import": "def __getattr__(name):\n    from .ema import ModelEma\n    return ModelEma\n",
    "lazy_table": "import importlib\n_LAZY = {'ModelEma': '.ema'}\n"
    "def __getattr__(name):\n    return getattr(importlib.import_module(_LAZY[name], __name__), name)\n",
}


@pytest.mark.parametrize("form", sorted(REEXPORTS))
def test_reexported_name_is_red(tmp_path: Path, form: str) -> None:
    init = {"src/spectramr/infrastructure/optimization/__init__.py": REEXPORTS[form]}
    name = "Ema" if form == "renamed_reexport" else "ModelEma"
    body = f"from spectramr.infrastructure.optimization import {name}\ndef f(m):\n    return {name}(m)\n"
    assert len(_red(tmp_path, body, init)) == 1


GREEN = {
    "local_same_named_class": "class ModelEma:\n    pass\ndef f():\n    return ModelEma()\n",
    "other_device_manager": "from spectramr.infrastructure.accelerator.device_manager import DeviceManager\n"
    "def f():\n    return DeviceManager()\n",
    "other_from_yaml": "from spectramr.config.schemas.campaign import CampaignConfigSchema\n"
    "def f(p):\n    return CampaignConfigSchema.from_yaml(p)\n",
    "other_factory_method": "from spectramr.infrastructure.services.logging_service "
    "import LoggingServiceFactory\ndef f():\n    return LoggingServiceFactory.create_unconfigured()\n",
    "reference_not_call": _EMA + "def f(x):\n    return isinstance(x, ModelEma)\n",
    "docstring_mention": '"""Built by ModelEma(model) and TrainingSettings.from_yaml(p)."""\n',
    "get_metric_outside_builders": "from spectramr.core.metrics.registry import get_metric\n"
    "def f():\n    return get_metric('psnr')\n",
}


@pytest.mark.parametrize("case", sorted(GREEN))
def test_compliant_code_is_green(tmp_path: Path, case: str) -> None:
    assert _red(tmp_path, GREEN[case]) == []


def test_owner_site_is_green_and_stale_owner_is_red(tmp_path: Path) -> None:
    rel = "src/spectramr/infrastructure/training/builders/model_builder.py"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(
        _EMA + "class ModelBuilder:\n    def build_ema(self, m):\n        return ModelEma(m)\n",
        encoding="utf-8",
    )
    scanner = scan_tree(tmp_path)
    assert violations(scanner, {}) == []
    stale = stale_sites(scanner)
    assert not [s for s in stale if "ModelBuilder.build_ema" in s]
    assert [s for s in stale if "[model_ema]" in s] == []
    assert any("bootstrap.py::build_container" in s for s in stale)  # absent owners are stale


def _debt_case(tmp_path: Path, count: int) -> list[str]:
    _red(tmp_path, PER_RULE["model_ema"])
    return violations(scan_tree(tmp_path), {"model_ema": {PLANT: count}})


def test_baseline_covers_recorded_debt(tmp_path: Path) -> None:
    assert _debt_case(tmp_path, 1) == []


def test_baseline_above_current_is_red(tmp_path: Path) -> None:
    assert [v for v in _debt_case(tmp_path, 2) if "lower the entry to 1" in v]


def test_stale_baseline_entry_is_red(tmp_path: Path) -> None:
    red = violations(scan_tree(tmp_path), {"model_ema": {PLANT: 1}})
    assert [v for v in red if "remove the entry" in v]


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[]",
        json.dumps({"debt": {}, "extra": 1}),
        json.dumps({"debt": {"no_such_rule": {PLANT: 1}}}),
        json.dumps({"debt": {"model_ema": {PLANT: 0}}}),
        json.dumps({"debt": {"model_ema": {PLANT: True}}}),
        json.dumps({"debt": {"model_ema": {"scripts/x.py": 1}}}),
        json.dumps({"debt": {"model_ema": {}}}),
    ],
)
def test_malformed_baseline_is_red(text: str) -> None:
    with pytest.raises(ValueError):
        parse_baseline(text)


# A second construction of a run-scoped component, one plant per shape the
# extension relies on; each must name the component's rule.
_LB = f"from {_TB}loss_builder import LossBuilder"
RUN_SHAPES = {
    "loss_builder/alias_import": (
        "loss_builder",
        f"{_LB} as LB\ndef f(c, d):\n    return LB(c, d).build()\n",
    ),
    "loss_builder/subclass": (
        "loss_builder",
        f"{_LB}\nclass Mine(LossBuilder):\n    pass\ndef f(c, d):\n    return Mine(c, d)\n",
    ),
    "loss_builder/function_local_import": (
        "loss_builder",
        f"class S:\n    def step(self, c, d):\n        {_LB}\n        return LossBuilder(c, d)\n",
    ),
    "model_builder/module_alias": (
        "model_builder",
        f"import {_TB}model_builder as mb\ndef f(c, d):\n    return mb.ModelBuilder(c, d)\n",
    ),
    "noise_covariance_store/aliased_classmethod": (
        "noise_covariance_store",
        f"from {_M4}noise_covariance_store import NoiseCovarianceStore as N\n"
        "def f(r):\n    return N.declared(r, 'raise')\n",
    ),
    "kspace_mask_generator/per_call_in_a_method": (
        "kspace_mask_generator",
        "class R:\n    def step(self, n):\n        from spectramr.infrastructure.training.utils."
        "kspace_masks import KSpaceMaskGenerator\n        return KSpaceMaskGenerator(n)\n",
    ),
}


@pytest.mark.parametrize("shape", sorted(RUN_SHAPES))
def test_second_run_scoped_construction_is_red(tmp_path: Path, shape: str) -> None:
    key, body = RUN_SHAPES[shape]
    red = _red(tmp_path, body)
    assert len(red) == 1 and red[0].startswith(f"[{key}] ")


def test_unrelated_declared_classmethod_is_green(tmp_path: Path) -> None:
    body = "class NoiseCovarianceStoreLike:\n    @classmethod\n    def declared(cls, r):\n"
    body += "        return cls()\ndef f(r):\n    return NoiseCovarianceStoreLike.declared(r)\n"
    assert _red(tmp_path, body) == []


def test_stale_extra_site_entry_is_red(tmp_path: Path) -> None:
    """Only the owner exists: every extra site of its rule must be reported stale."""
    rel = "src/spectramr/infrastructure/training/builders/director.py"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(
        f"{_LB}\nclass TrainingEnvironmentDirector:\n    def build_environment(self, c, d):\n"
        "        return LossBuilder(c, d)\n",
        encoding="utf-8",
    )
    stale = [s for s in stale_sites(scan_tree(tmp_path)) if s.startswith("[loss_builder] ")]
    assert not [s for s in stale if "build_environment" in s]  # the owner matched
    assert any("MultiTrainingStrategy._build_stage_losses" in s for s in stale)


def test_unparseable_file_is_red(tmp_path: Path) -> None:
    (tmp_path / PLANT).parent.mkdir(parents=True)
    (tmp_path / PLANT).write_text("def f(:\n", encoding="utf-8")
    assert [v for v in violations(scan_tree(tmp_path), {}) if "could not parse" in v]


_SAMPLING = "src/spectramr/infrastructure/physics/sampling"


@pytest.mark.parametrize(
    ("module", "red"),
    [("sampling", True), ("sampling.moved_away", True), ("sampling.factory", False)],
    ids=["reexporting_package_is_red", "missing_module_is_red", "defining_module_is_green"],
)
def test_a_rule_target_must_name_the_defining_module(
    tmp_path: Path, module: str, red: bool
) -> None:
    import dataclasses

    from tests.architecture.test_constructor_owners import undefined_targets

    for rel, text in {
        f"{_SAMPLING}/__init__.py": "from .factory import create_kspace_accelerator\n",
        f"{_SAMPLING}/factory.py": "def create_kspace_accelerator(**kw):\n    return kw\n",
        PLANT: "from spectramr.infrastructure.physics.sampling import create_kspace_accelerator\n"
        "def f():\n    return create_kspace_accelerator()\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    base = next(r for r in RULES if r.key == "kspace_accelerator")
    target = (f"spectramr.infrastructure.physics.{module}", "create_kspace_accelerator")
    rule = dataclasses.replace(base, target=target)
    assert bool(undefined_targets(tmp_path, (rule,))) is red
    # The blindness this closes: with a re-export target the scanner sees no call at all.
    assert bool(scan_tree(tmp_path, (rule,)).sites()["kspace_accelerator"]) is not red
