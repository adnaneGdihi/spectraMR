"""T5: every tiny cohort build survives every non-default scheme.

Each backbone arm is built through ``ModelBuilder.build_generator``; complex_unet is also
built with each attention block it reads. ``cross_contrast_olmpa`` needs paired reference
data, so its block is covered in ``test_protection_sites.py`` instead.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.targets import INIT_TARGETS
from tests.fixtures.tiny_kspace_settings import TINY_ARMS, tiny_settings
from tests.unit.models.initialization.kan_classes import KAN_LAYERS

KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")
SCHEMES = [
    KAIMING,
    InitializationConfigSchema(scheme="kaiming_uniform", nonlinearity="relu", mode="fan_out"),
    InitializationConfigSchema(scheme="xavier_normal", nonlinearity="linear"),
    InitializationConfigSchema(scheme="xavier_uniform", nonlinearity="linear", bias="keep"),
    InitializationConfigSchema(scheme="orthogonal", nonlinearity="relu"),
    InitializationConfigSchema(scheme="trunc_normal"),
]


COHORT = [(b, "none") for b in TINY_ARMS] + [
    ("complex_unet", "dual_domain"),
    ("complex_unet", "kan_dual_domain"),
]


@pytest.fixture(scope="module")
def cohort_builds(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], nn.Module]:
    from spectramr.core import seeding

    tmp = tmp_path_factory.mktemp("cohort")
    previous = seeding.active_plan()
    seeding.install_plan(seeding.SeedPlan(master=0))  # ModelBuilder draws its init seed from the installed plan
    try:
        return {
            (backbone, attention): ModelBuilder(
                tiny_settings(tmp, backbone, attention_type=attention), torch.device("cpu")
            ).build_generator().build()["generator"]
            for backbone, attention in COHORT
        }
    finally:
        seeding._ACTIVE = previous


def _kan_layer_types(model: nn.Module) -> set[type]:
    """Module types whose MRO holds a class listed in KAN_LAYERS (not the marker registry)."""
    return {
        type(m)
        for m in model.modules()
        if any(
            f"{k.__module__.removeprefix('spectramr.models.')}.{k.__qualname__}" in KAN_LAYERS
            for k in type(m).__mro__
        )
    }


def _inside_kan_layer(name: str, modules: dict[str, nn.Module], kan: set[type]) -> bool:
    parts = name.split(".")[:-1]
    return any(type(modules[".".join(parts[:i])]) in kan for i in range(1, len(parts) + 1))


def _deliberate(t: torch.Tensor) -> bool:
    """The test's own reading of a hand-set tensor: scalar, constant, per-channel, identity."""
    t = t.detach()
    flat = t.reshape(-1)
    if flat.numel() <= 1 or bool((flat == flat[0]).all()):
        return True
    if t.ndim < 2:
        return False
    for axis in (0, 1):
        rows = t.movedim(axis, 0).reshape(t.shape[axis], -1)
        if rows.shape[1] > 1 and bool((rows == rows[:, :1]).all()):
            return True
    nz = t.nonzero()
    if len(nz) == 0 or not bool((t[t != 0] == t[t != 0][0]).all()):
        return False
    centre = [k // 2 for k in t.shape[2:]]
    diagonal = all(
        list(i[2:]) == centre and (int(i[0]) == int(i[1]) or t.shape[1] == 1) for i in nz.tolist()
    )
    return diagonal and len(nz) in {min(t.shape[0], t.shape[1]), t.shape[0]}


@pytest.mark.parametrize("case", COHORT, ids=lambda c: "-".join(c))
def test_cohort_sweep_touches_only_handler_tensors(
    case: tuple[str, str], cohort_builds: dict[tuple[str, str], nn.Module]
) -> None:
    """Against the default build: only target-layer tensors move, none hand-set, none in a KAN layer."""
    built = cohort_builds[case]
    owner = {
        f"{mod_name}.{p_name}".lstrip("."): mod
        for mod_name, mod in built.named_modules()
        for p_name, _ in mod.named_parameters(recurse=False)
    }
    before = {n: p.detach().clone() for n, p in built.named_parameters()}
    hand_set = {n for n, t in before.items() if _deliberate(t)}
    modules = dict(built.named_modules())
    kan = _kan_layer_types(built)
    for cfg in SCHEMES:
        model = copy.deepcopy(built)
        report = initialize_weights(model, cfg, seed=3)
        assert report.reinitialised_numel > 0
        changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
        assert not changed & hand_set, (cfg.scheme, sorted(changed & hand_set))
        stray = {n for n in changed if type(owner[n]) not in INIT_TARGETS}
        assert not stray, (cfg.scheme, sorted(stray))
        in_kan = {n for n in changed if _inside_kan_layer(n, modules, kan)}
        assert not in_kan, (cfg.scheme, sorted(in_kan))


def test_the_sweep_sees_kan_layers_in_the_kan_arms(
    cohort_builds: dict[tuple[str, str], nn.Module],
) -> None:
    """The KAN check above is not vacuous: the KAN arms do contain listed KAN layers."""
    assert _kan_layer_types(cohort_builds["complex_unet", "kan_dual_domain"])
    assert _kan_layer_types(cohort_builds["swin_diff_rec_kan", "none"])


def test_dropping_the_kan_declarations_turns_the_sweep_red(
    cohort_builds: dict[tuple[str, str], nn.Module], monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.models.initialization import protection

    monkeypatch.setattr(protection, "_PROTECTED_TYPES", {})
    built = cohort_builds["swin_diff_rec_kan", "none"]  # its KAN layers hold Conv2d children
    model = copy.deepcopy(built)
    before = dict(built.named_parameters())
    initialize_weights(model, KAIMING, seed=3)
    modules, kan = dict(built.named_modules()), _kan_layer_types(built)
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert {n for n in changed if _inside_kan_layer(n, modules, kan)}


@pytest.mark.parametrize(
    ("planted", "expected"),
    [
        (torch.eye(4), True),
        (torch.nn.init.dirac_(torch.empty(4, 4, 3, 3)), True),
        (torch.nn.init.dirac_(torch.empty(4, 1, 3, 3), groups=4), True),
        (torch.arange(4.0).view(4, 1, 1, 1).expand(4, 3, 3, 3), True),
        (torch.ones(1, 1), True),
        (torch.randn(4, 4, 3, 3), False),
        (torch.randn(8, 1), False),
    ],
)
def test_the_sweeps_own_hand_set_reading(planted: torch.Tensor, expected: bool) -> None:
    assert _deliberate(planted) is expected


def test_unwritten_tensor_names_are_reported(tmp_path: Path) -> None:
    """The complex_unet arm re-initialises its ComplexConv2d trunk and keeps its gates."""
    settings = tiny_settings(tmp_path, "complex_unet")
    gen = ModelBuilder(settings, torch.device("cpu")).build_generator().build()["generator"]
    report = initialize_weights(gen, KAIMING, seed=1)
    assert report.reinitialised.get("ComplexConv2d", 0) > 0
    assert any("time_gain" in name or "time_projs" in name for name in report.protected)
