"""``coil_basis_refusals`` refuses exactly the routes the proven model refuses.

Two layers, one ``bend`` run. All 256 flag vectors, each realised by declared values;
then seeded cases drawn from live values (the schema's ``processing_mode`` and
``noise_sigma_source`` literals, the implemented scoring transforms, the coil-agnostic
set, and the ``model_type``/``backbone_type`` values the experiment corpus declares)
built through the production fact builders. On the second layer the model's inputs are
classified from each case's declarations, the noise source through its infrastructure
owner ``dc_settings.noise_sigma_source``, so a builder that drifts from it disagrees.
"""

from __future__ import annotations

import itertools
import json
import random
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest
from bend_toolchain import BEND_ROOT, REPO, bend_bool, cases_program

import spectramr.config.schemas.coil_basis_rules as rules
from spectramr.config.schemas.data import (
    CoilDropoutConfigSchema,
    CoilsConfigSchema,
    CoilWhiteningConfigSchema,
)
from spectramr.config.schemas.model import (
    COIL_AGNOSTIC_BACKBONES,
    is_coil_agnostic_backbone,
    is_kspace_cold_diffusion,
)
from spectramr.config.schemas.physics import DataConsistencyConfig
from spectramr.infrastructure.physics.dc_settings import noise_sigma_source
from spectramr.infrastructure.training.utils.metric_transform import (
    IMPLEMENTED_METRIC_TRANSFORMS,
)
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "coil_basis_admissibility" / "model.bend"
VECTORS = list(itertools.product((True, False), repeat=len(rules.FLAGS)))


def _bend_program() -> str:
    rows = []
    for v in VECTORS:
        f = dict(zip(rules.FLAGS, v, strict=True))
        block = ", ".join(bend_bool(f[k]) for k in ("sub", "wh", "pn"))
        run = ", ".join(bend_bool(f[k]) for k in ("sub", "wh", "src", "kcd", "ag", "ekf", "sa"))
        every = ", ".join(bend_bool(b) for b in v)
        rows += [f"M.block_refusals({block})", f"M.run_refusals({run})", f"[M.admit({every})]"]
    return cases_program(rows, returns="List<List<Bool>>")


@pytest.fixture(scope="module")
def bend_rows(bend_cases) -> dict[tuple[bool, ...], tuple[tuple[str, ...], bool]]:
    """Each flag vector -> (the routes the model refuses in ``ROUTES`` order, ``M.admit``)."""
    flat = bend_cases(
        "coil_basis",
        _bend_program(),
        model=MODEL,
        parse=lambda last: json.loads(last.replace("True{}", "true").replace("False{}", "false")),
    )
    rows = [b + r for b, r in zip(flat[::3], flat[1::3], strict=True)]
    assert all(len(r) == len(rules.ROUTES) for r in rows)
    return {
        v: (tuple(r for r, hit in zip(rules.ROUTES, row, strict=True) if hit), admit)
        for v, row, (admit,) in zip(VECTORS, rows, flat[2::3], strict=True)
    }


@pytest.fixture(scope="module")
def bend_side(bend_rows) -> dict[tuple[bool, ...], tuple[str, ...]]:
    return {v: routes for v, (routes, _) in bend_rows.items()}


def test_the_planned_admission_is_exactly_no_python_refusal(bend_rows) -> None:
    """``M.admit`` is what the PLAN intent proves; it must agree with the function that runs."""
    for v, (_, admit) in bend_rows.items():
        assert admit == (rules.coil_basis_refusals(_realise(rules, v)) == ()), v


def _realise(mod: types.ModuleType, v: tuple[bool, ...]):
    """Declared values whose flags are ``v``."""
    f = dict(zip(rules.FLAGS, v, strict=True))
    run = mod.RunDeclarations(
        noise_sigma_source="whitened" if f["src"] else "estimate",
        model_type="kspace_cold_diffusion" if f["kcd"] else "unet",
        backbone_type=sorted(COIL_AGNOSTIC_BACKBONES)[0] if f["ag"] else None,
        eval_keep_full=f["ekf"],
        output_transform="ifft_sense_adjoint" if f["sa"] else None,
    )
    return mod.CoilBasisFacts(f["sub"], f["wh"], "none" if f["pn"] else "flatten", run)


def _declared(pattern: str) -> list[str]:
    found = set()
    for p in tracked_yamls(REPO / "experiments" / "inprogress"):
        found |= set(re.findall(pattern, p.read_text(errors="ignore"), re.M))
    return sorted(found)


MODEL_TYPES = [None, "KSpace_Cold_Diffusion", *_declared(r"^\s*model_type:\s*['\"]?(\w+)")]
BACKBONES = [None, "not_a_backbone", *COIL_AGNOSTIC_BACKBONES]
BACKBONES += _declared(r"^\s*backbone_type:\s*['\"]?(\w+)")
BACKBONES += _declared(r"^\s*backbone:\s*\n\s*type:\s*['\"]?(\w+)")
AXES = {
    "p": [0.0, 0.3],
    "keep": [None, [0, 1]],
    "ref": [None, "full", "subset"],  # None: the schema default
    "wh": [True, False],
    "mode": list(get_args(CoilsConfigSchema.model_fields["processing_mode"].annotation)),
    "physics": [
        None,
        *get_args(DataConsistencyConfig.model_fields["noise_sigma_source"].annotation),
    ],
    "kw_source": [None, "whitened", "committed"],  # None: not declared in model_kwargs
    "model_type": MODEL_TYPES,
    "backbone": BACKBONES,
    "transform": [None, *sorted(IMPLEMENTED_METRIC_TRANSFORMS)],
}
_rng = random.Random(0)
RAW = [{k: _rng.choice(v) for k, v in AXES.items()} for _ in range(3000)]


def _settings(c: dict) -> SimpleNamespace:
    coils = {
        "processing_mode": c["mode"],
        "whitening": CoilWhiteningConfigSchema.model_construct(enabled=c["wh"]),
        "dropout": CoilDropoutConfigSchema.model_construct(probability=c["p"]),
        "eval_keep": c["keep"],
    }
    if c["ref"] is not None:
        coils["eval_keep_reference"] = c["ref"]
    kwargs = {} if c["backbone"] is None else {"backbone": {"type": c["backbone"]}}
    if c["kw_source"] is not None:
        kwargs["dc_noise_sigma_source"] = c["kw_source"]
    dc = DataConsistencyConfig.model_construct(noise_sigma_source=c["physics"])
    return SimpleNamespace(
        data=SimpleNamespace(coils=CoilsConfigSchema.model_construct(**coils)),
        model=SimpleNamespace(model_type=c["model_type"], model_kwargs=kwargs),
        physics=None if c["physics"] is None else SimpleNamespace(data_consistency=dc),
        validation=SimpleNamespace(scoring=SimpleNamespace(output_transform=c["transform"])),
    )


def _flags(c: dict, s: SimpleNamespace) -> tuple[bool, ...]:
    """The model's inputs from the case's declarations, never from the code under test."""
    coils = s.data.coils
    return (
        c["p"] > 0 or c["keep"] is not None,
        c["wh"],
        noise_sigma_source(s) == "whitened",
        is_kspace_cold_diffusion(c["model_type"]),
        is_coil_agnostic_backbone(c["backbone"]),
        c["mode"] == "none",
        c["keep"] is not None and coils.eval_keep_reference == "full",
        c["transform"] == "ifft_sense_adjoint",
    )


def _mismatches(mod: types.ModuleType, bend_side) -> list[tuple]:
    bad = []
    for v in VECTORS:
        facts = _realise(mod, v)
        got = mod.coil_basis_refusals(facts)
        if tuple(facts.flags()[k] for k in rules.FLAGS) != v or got != bend_side[v]:
            bad.append(("vector", v, got, bend_side[v]))
    for c in RAW:
        s = _settings(c)
        got = mod.coil_basis_refusals(mod.coil_basis_facts(s))
        want = bend_side[_flags(c, s)]
        if got != want:
            bad.append(("raw", c, got, want))
    return bad


def test_python_matches_the_proven_model(bend_side) -> None:
    bad = _mismatches(rules, bend_side)
    assert not bad, bad[:3]


def test_cases_cover_every_route(bend_side) -> None:
    raw = [bend_side[_flags(c, _settings(c))] for c in RAW]
    for layer in (list(bend_side.values()), raw):
        for route in rules.ROUTES:
            assert any(route in r for r in layer) and any(route not in r for r in layer), route
        assert any(not r for r in layer) and any(r for r in layer)
    assert len({_flags(c, _settings(c)) for c in RAW}) >= 64
    assert any(is_kspace_cold_diffusion(m) for m in MODEL_TYPES)
    assert any(m is not None and not is_kspace_cold_diffusion(m) for m in MODEL_TYPES)


def test_the_data_block_decides_only_its_own_routes() -> None:
    for v in VECTORS:
        facts = _realise(rules, v)
        block = rules.CoilBasisFacts(facts.subsets, facts.whitening, facts.processing_mode)
        full = rules.coil_basis_refusals(facts)
        assert rules.coil_basis_refusals(block) == tuple(r for r in full if r in rules.BLOCK_ROUTES)


_SRC = Path(rules.__file__).read_text()
_ROUTE_LINES = (
    'f["sub"] and not f["pn"],',
    'f["wh"] and not f["pn"],',
    'f["src"] and not f["wh"],',
    'f["wh"] and not f["src"],',
    'f["wh"] and not f["kcd"],',
    'f["sub"] and not f["wh"],',
    'f["sub"] and not f["ag"],',
    'f["ekf"] and not f["sa"],',
)
# One mutant per route (the route never refuses), and one per default or classification.
MUTANTS = {
    f"{r}_dropped": (line, "False,") for r, line in zip(rules.ROUTES, _ROUTE_LINES, strict=True)
}
MUTANTS |= {
    "absent_backbone_is_agnostic": (
        'child_type(kwargs, "backbone", "")',
        'child_type(kwargs, "backbone", "sense_combined_unet")',
    ),
    "undeclared_source_is_whitened": (
        'kwargs.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE)',
        'kwargs.get("dc_noise_sigma_source", "whitened")',
    ),
    "reference_ignored": (
        'coils.eval_keep is not None and coils.eval_keep_reference == "full"',
        "coils.eval_keep is not None",
    ),
    "combined_mode_counts_as_physical": (
        'self.processing_mode == "none"',
        'self.processing_mode in ("none", "flatten")',
    ),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side) -> None:
    old, new = MUTANTS[name]
    assert _SRC.count(old) == 1, name
    mod = types.ModuleType(f"coil_basis_rules_{name}")
    sys.modules[mod.__name__] = mod  # dataclasses resolve annotations through it
    try:
        exec(compile(_SRC.replace(old, new), f"<{name}>", "exec"), mod.__dict__)
        assert _mismatches(mod, bend_side), name
    finally:
        del sys.modules[mod.__name__]
