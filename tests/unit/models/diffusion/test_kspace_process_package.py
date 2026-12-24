"""The ``kspace_process`` package keeps one import path, no relative-import traps and its size ceiling."""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

import spectramr.models.diffusion.kspace_process as kp

ROOT = pathlib.Path(kp.__file__).parent
MODULES = sorted(p for p in ROOT.glob("*.py"))
SIBLINGS = {p.stem for p in MODULES}

#: Every name the package is imported for from src, tests and scripts.
SURFACE = [
    "KSpaceUndersamplingProcess",
    "PhysicsInformedColdDiffusion",
    "resolve_undersampling_kwargs",
    "SamplingSurfaces",
    "SAMPLING_FIELDS",
    "SAMPLING_KWARG_KEYS",
    "sampling_kwargs",
    "resolve_sampling_field",
    "build_accelerator_kwargs",
    "accelerator_kwargs_from_config",
    "VALID_REVERSE_MODES",
    "TERMINAL_OVERWRITE_REVERSE_MODES",
    "VALID_CLIP_REFERENCES",
    "DEFAULT_SAMPLING_STEPS",
    "resolve_sampling_steps",
    "validate_sampler_determinism",
    "validate_forward_noise",
    "validate_forward_noise_exclusive",
    "FORWARD_NOISE_SCHEDULES",
    "forward_noise_levels",
    "hot_noise_increment",
    "inject_reverse_step_noise",
    "member_generator",
    "terminal_floor_defect",
    "reverse_mode_defect",
    "PROCESS_BOUND_REVERSE_MODES",
    "UNDECLARED_DENSITY_POWER",
    "undeclared_density_power",
    "inert_density_power",
    "paired_magnitude",
    "paired_squared_magnitude",
    "paired_complex",
    "clamp_to_magnitude_ceiling",
    "ceiling_bind_mask",
    "ceiling_binding_stats",
    "binding_stats_from_mask",
    "measured_bin_bound",
    "measured_write_ceiling",
    "apply_ceiling_ratio",
    "band_local_magnitude_ceiling",
    "UNCONSTRAINED_WRITER",
    "reverse_loop_key",
    "terminal_overwrite",
    "step_is_inert",
    "call_operators",
    "plan_reveals",
]


def relative_import_defects(source: str) -> list[str]:
    """Relative imports whose target is not a sibling module of the package."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level:
            targets = [node.module] if node.module else [a.name for a in node.names]
            if node.level != 1 or any(t.split(".")[0] not in SIBLINGS for t in targets):
                found.append(ast.unparse(node))
    return found


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_no_relative_import_leaves_the_package(path: pathlib.Path) -> None:
    assert relative_import_defects(path.read_text()) == []


def test_the_relative_import_check_goes_red_on_a_planted_import() -> None:
    assert relative_import_defects("def f():\n    from .reverse_hooks import x\n")
    assert relative_import_defects("def f():\n    from ..reverse_hooks import x\n")
    assert not relative_import_defects("def f():\n    from .paired import x\n")


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_every_module_stays_under_the_size_ceiling(path: pathlib.Path) -> None:
    assert len(path.read_text().splitlines()) < 300


@pytest.mark.parametrize("name", SURFACE)
def test_the_package_re_exports_the_name(name: str) -> None:
    assert hasattr(kp, name)


def _cold(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", "import spectramr.infrastructure.training\n" + code],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().splitlines()[-1]


def test_a_module_level_importer_reached_first_finds_paired_complex() -> None:
    """``reveal_attribution`` imports ``paired_complex`` from the package at module level."""
    code = (
        "import spectramr.models.diffusion.reveal_attribution as r\n"
        "import spectramr.models.diffusion.kspace_process as k\n"
        "print(r.paired_complex is k.paired_complex)"
    )
    assert _cold(code) == "True"


def test_the_two_planted_bend_targets_import_standalone() -> None:
    code = (
        "import spectramr.models.diffusion.kspace_process.reverse_rules as a\n"
        "import spectramr.models.diffusion.kspace_process.magnitude_ceiling as b\n"
        "print(callable(a.step_is_inert) and callable(b.measured_bin_bound))"
    )
    assert _cold(code) == "True"


def test_models_diffusion_imports_in_a_clean_interpreter():
    import subprocess
    import sys

    code = "import spectramr.models.diffusion, spectramr.models.diffusion.kspace_process.sampler"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]
