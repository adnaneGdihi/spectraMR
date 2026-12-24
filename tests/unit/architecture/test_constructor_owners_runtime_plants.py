"""Planted violations for the per-call constructor-owner rules (non-negotiable 15).

The shapes ``test_constructor_owners_plants.py`` does not already cover for
``_constructor_owner_table_runtime.py`` and the registry-built components: the
route a registry-built component's violation names, a deep copy reached through a
stdlib target outside the tree (scoped to ``infrastructure/optimization/``), a
package re-export of the DeepSpeed entry point, a new in-process caller of the
audit twin, and the plane queue and spec built through the ``plane`` package or an
alias. Compliant deep copies outside the scope, the stdlib ``Queue`` and the plane
owner sites must stay green.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture.test_constructor_owners import scan_tree, violations

PLANT = "src/spectramr/plant/site.py"
_WC = "spectramr.infrastructure.validation.witness.checks."
_BODY = {
    "kspace_undersampling_process": "from spectramr.models.diffusion.kspace_process.process import "
    "KSpaceUndersamplingProcess\ndef f():\n    return KSpaceUndersamplingProcess()\n",
    "cold_mri_sampler": "from spectramr.models.diffusion.cold_mri_sampler import "
    "ColdMRISampler\ndef f(m):\n    return ColdMRISampler(m, 8, kspace_log_scaled=False)\n",
}


def _red(tmp_path: Path, body: str, extra: dict[str, str] | None = None) -> list[str]:
    """Gate violations that name the plant, with no baseline debt."""
    for rel, text in {**(extra or {}), PLANT: body}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return [v for v in violations(scan_tree(tmp_path), {}) if PLANT in v]


_ROUTED = {
    "kspace_undersampling_process": "forward_process_registry.py::build_forward_process",
    "cold_mri_sampler": "samplers/registry.py::get_sampler",
}


@pytest.mark.parametrize("key", sorted(_ROUTED))
def test_registry_built_component_names_its_registry(tmp_path: Path, key: str) -> None:
    """No owner site exists to name, so the violation names the registry that builds it."""
    (red,) = _red(tmp_path, _BODY[key])
    assert f"Route through models/diffusion/{_ROUTED[key]}." in red


_EMA_SITE = "src/spectramr/infrastructure/optimization/swa.py"
EMA_COPY_SHAPES = {
    "module_attribute": "import copy\ndef f(m):\n    return copy.deepcopy(m)\n",
    "from_import": "from copy import deepcopy\ndef f(m):\n    return deepcopy(m)\n",
    "aliased_from_import": "from copy import deepcopy as dc\ndef f(m):\n    return dc(m)\n",
    "comprehension": "import copy\ndef f(ms):\n    return [copy.deepcopy(m) for m in ms]\n",
}


@pytest.mark.parametrize("shape", sorted(EMA_COPY_SHAPES))
def test_second_shadow_copy_in_optimization_is_red(tmp_path: Path, shape: str) -> None:
    (tmp_path / _EMA_SITE).parent.mkdir(parents=True)
    (tmp_path / _EMA_SITE).write_text(EMA_COPY_SHAPES[shape], encoding="utf-8")
    red = [v for v in violations(scan_tree(tmp_path), {}) if _EMA_SITE in v]
    assert len(red) == 1 and red[0].startswith("[ema_shadow_copy] ")


def test_deepcopy_outside_optimization_and_the_shadow_copy_are_green(tmp_path: Path) -> None:
    """A teacher or target encoder elsewhere is a different object; the owner site is green."""
    ema = "src/spectramr/infrastructure/optimization/ema.py"
    for rel, body in {
        PLANT: "import copy\ndef f(m):\n    return copy.deepcopy(m)\n",
        ema: "from copy import deepcopy\nclass ModelEma:\n    def __init__(self, m):\n"
        "        self.module = deepcopy(m)\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(body, encoding="utf-8")
    assert not [v for v in violations(scan_tree(tmp_path), {}) if v.startswith("[ema_shadow_copy]")]


def test_deepspeed_engine_through_the_package_reexport_is_red(tmp_path: Path) -> None:
    init = {
        "src/spectramr/infrastructure/distributed/deepspeed_backend/__init__.py": (
            "from .runtime import initialize_deepspeed_engine\n"
        )
    }
    body = (
        "from spectramr.infrastructure.distributed.deepspeed_backend import "
        "initialize_deepspeed_engine as init\ndef f(m):\n    return init(m)\n"
    )
    red = _red(tmp_path, body, init)
    assert len(red) == 1 and red[0].startswith("[deepspeed_engine] ")


_PLANE_INIT = {
    "src/spectramr/data/plane/__init__.py": "from spectramr.data.plane.queue import Queue\n"
}
_PS = "spectramr.data.plane_spec.spec"
PLANE_SHAPES = {
    # ``import spectramr.data.plane as tio`` is the package's documented spelling.
    "plane_patch_queue/package_alias": "import spectramr.data.plane as tio\n"
    "def f(d):\n    return tio.Queue(d)\n",
    "plane_patch_queue/package_module_function_local": "def f(d):\n"
    "    from spectramr.data import plane\n    return plane.Queue(d)\n",
    "plane_patch_queue/aliased_reexport": "from spectramr.data.plane import Queue as Q\n"
    "def f(d):\n    return Q(d)\n",
    "plane_patch_queue/subclass": "from spectramr.data.plane.queue import Queue\n"
    "class MyQueue(Queue):\n    pass\ndef f(d):\n    return MyQueue(d)\n",
    "plane_spec/aliased_from_import": f"from {_PS} import build_plane_spec as bps\n"
    "def f(s):\n    return bps(s)\n",
    "plane_spec/module_alias": f"import {_PS} as sp\ndef f(s):\n    return sp.build_plane_spec(s)\n",
    "plane_spec/function_local_in_a_method": "class D:\n    def build(self, s):\n"
    f"        from {_PS} import build_plane_spec\n        return build_plane_spec(s)\n",
}


@pytest.mark.parametrize("shape", sorted(PLANE_SHAPES))
def test_second_plane_construction_is_red(tmp_path: Path, shape: str) -> None:
    red = _red(tmp_path, PLANE_SHAPES[shape], _PLANE_INIT)
    assert len(red) == 1 and red[0].startswith(f"[{shape.split('/')[0]}] ")


_DIRECTOR = "src/spectramr/data/plane/director_build.py"


def test_plane_owners_are_green_and_a_sibling_in_their_module_is_red(tmp_path: Path) -> None:
    """The owner functions build through the package re-export; any other function there is red."""
    owners = (
        "def _queue(request, plan):\n    from spectramr.data import plane\n"
        "    return plane.Queue(request.dataset)\n"
        "def validated_plane_spec(settings, *, patch_plan, chain_steps, loader_plan):\n"
        f"    from {_PS} import build_plane_spec\n    return build_plane_spec(settings)\n"
    )
    sibling = "def _whole_items(request, plan):\n    from spectramr.data import plane\n"
    sibling += "    return plane.Queue(request.dataset)\n"
    for rel, text in {**_PLANE_INIT, _DIRECTOR: owners}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    assert violations(scan_tree(tmp_path), {}) == []
    (tmp_path / _DIRECTOR).write_text(owners + sibling, encoding="utf-8")
    red = violations(scan_tree(tmp_path), {})
    assert len(red) == 1 and red[0].startswith("[plane_patch_queue] ") and "_whole_items" in red[0]


def test_stdlib_queue_is_green(tmp_path: Path) -> None:
    assert _red(tmp_path, "from queue import Queue\ndef f():\n    return Queue()\n") == []


def test_audit_twin_called_inside_a_new_health_check_is_red(tmp_path: Path) -> None:
    """A new in-process caller of the twin must be listed with its reason."""
    body = (
        "class ConfigHealthChecker:\n    def check_new(self, c):\n"
        f"        from {_WC}schedule_certification_common import build_process_from_config\n"
        "        return build_process_from_config(c.model_dump(), c)\n"
    )
    red = _red(tmp_path, body)
    assert len(red) == 1 and red[0].startswith("[audit_twin_process] ")
