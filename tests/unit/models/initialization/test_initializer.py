"""``initialize_weights``: default is a no-op, the global RNG is untouched, skips are reported.

T1 builds through the real ``ModelBuilder.build_generator`` on tiny cohort arms; the rest
use hand-made modules.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrizations

from spectramr.accelerator import seed_everything
from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.core.seeding import SeedPlan, SeedStream
from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
from spectramr.infrastructure.training.builders import model_builder as mb
from spectramr.models.initialization import mark_init_protected
from spectramr.models.initialization.initializer import (
    InitializationConflict,
    initialize_weights,
)
from spectramr.models.layers.complex_conv import ComplexConv2d
from spectramr.models.layers.kan.fastkanconv import SplineConv2D
from tests.fixtures.tiny_kspace_settings import tiny_settings

CPU = torch.device("cpu")
KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")
NON_DEFAULT = [
    KAIMING,
    InitializationConfigSchema(
        scheme="kaiming_uniform", nonlinearity="leaky_relu", negative_slope=0.01
    ),
    InitializationConfigSchema(scheme="xavier_normal", nonlinearity="linear"),
    InitializationConfigSchema(scheme="xavier_uniform", nonlinearity="tanh"),
    InitializationConfigSchema(scheme="orthogonal", nonlinearity="relu"),
    InitializationConfigSchema(scheme="trunc_normal", std=0.05),
]


def _build(settings) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    seed_everything(42, deterministic=False)
    builder = mb.ModelBuilder(settings, CPU).build_generator()
    return builder.build()["generator"].state_dict(), torch.get_rng_state()


@pytest.mark.parametrize("backbone", ["complex_unet", "dit"])
def test_default_is_bit_identical_to_a_build_without_the_feature(
    backbone: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absent = tiny_settings(tmp_path, backbone)
    declared = tiny_settings(tmp_path, backbone, initialization={"scheme": "default"})
    runs = {"absent": _build(absent), "declared": _build(declared)}
    # The baseline runs with the call removed, so a default that drew from the global RNG
    # would show up here rather than perturbing both builds alike.
    monkeypatch.setattr(mb, "initialize_weights", lambda *a, **k: None)
    base_sd, base_rng = _build(absent)
    for label, (sd, rng) in runs.items():
        assert sd.keys() == base_sd.keys(), label
        for key, value in base_sd.items():
            assert torch.equal(sd[key], value), f"{label}: {key}"
        assert torch.equal(rng, base_rng), label
    assert "initialization" not in resolve_generator_kwargs(absent, device=CPU)


def _fixture_model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Module()
    model.conv = nn.Conv2d(2, 4, 3)
    model.lin = nn.Linear(4, 4)
    model.cconv = ComplexConv2d(2, 2, 3)
    model.scalar = nn.Parameter(torch.tensor(0.25))
    model.cplx = nn.Parameter(torch.randn(3, dtype=torch.complex64))
    model.wide = nn.Parameter(torch.randn(3).to(torch.bfloat16))
    return model


@pytest.mark.parametrize("cfg", NON_DEFAULT, ids=lambda c: c.scheme)
def test_global_rng_untouched(cfg: InitializationConfigSchema) -> None:
    model = _fixture_model()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    initialize_weights(model, cfg, seed=42)
    assert torch.equal(torch.get_rng_state(), cpu_state)
    if cuda_state is not None:
        after = torch.cuda.get_rng_state_all()
        assert all(torch.equal(a, b) for a, b in zip(after, cuda_state, strict=True))


def test_default_writes_nothing_and_still_hashes() -> None:
    model = _fixture_model()
    before = copy.deepcopy(model.state_dict())
    report = initialize_weights(model, InitializationConfigSchema(), seed=42)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert report.scheme == "default" and report.stream_seed is None
    assert report.reinitialised == {} and report.skipped == {} and report.reinitialised_numel == 0
    assert len(report.initial_weights_sha256) == 16


def test_determinism_seed_sensitivity_and_rank_identity() -> None:
    a, b, c, d = (_fixture_model() for _ in range(4))
    ra = initialize_weights(a, KAIMING, seed=42)
    rb = initialize_weights(b, KAIMING, seed=42)
    rc = initialize_weights(c, KAIMING, seed=43)
    seed_everything(42, deterministic=False, rank=1)
    rd = initialize_weights(d, KAIMING, seed=42)
    assert ra.initial_weights_sha256 == rb.initial_weights_sha256 == rd.initial_weights_sha256
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    assert rc.initial_weights_sha256 != ra.initial_weights_sha256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_device_does_not_change_the_draw() -> None:
    on_cpu = initialize_weights(_fixture_model(), KAIMING, seed=42)
    on_gpu = initialize_weights(_fixture_model().to("cuda"), KAIMING, seed=42)
    assert on_cpu.initial_weights_sha256 == on_gpu.initial_weights_sha256


class _OwnConv(nn.Conv2d):
    """A subclass of a registered layer that is not registered itself."""


def test_parametrised_frozen_unregistered_and_kan_skips() -> None:
    torch.manual_seed(0)
    model = nn.Module()
    model.plain = nn.Linear(4, 4)
    model.ortho = parametrizations.orthogonal(nn.Linear(4, 4))
    model.wnorm = nn.utils.weight_norm(nn.Conv2d(2, 2, 3))
    model.snorm = nn.utils.spectral_norm(nn.Conv2d(2, 2, 3))
    model.sub = _OwnConv(2, 2, 3)
    model.spline = SplineConv2D(2, 2, 3)
    with torch.no_grad():
        model.spline.weight.normal_()
        model.spline.bias.normal_()
    model.frozen = nn.Conv2d(2, 2, 3)
    model.frozen.weight.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    report = initialize_weights(model, KAIMING, seed=1)

    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"plain.weight", "plain.bias", "frozen.bias"}
    assert set(report.skipped["parametrized"]) >= {"wnorm.weight_g", "wnorm.weight_v"}
    assert "snorm.weight_orig" in report.skipped["parametrized"]
    assert any(n.startswith("ortho.") for n in report.skipped["parametrized"])
    assert set(report.skipped["unregistered_subclass"]) == {"sub.weight", "sub.bias"}
    assert set(report.skipped["frozen"]) == {"frozen.weight"}
    # F2: a KAN layer is protected whole, never re-initialised as an unregistered conv.
    assert report.protected["spline"].startswith("KAN layer")


def test_a_non_default_scheme_that_writes_nothing_raises() -> None:
    model = nn.Sequential(nn.BatchNorm2d(2), nn.LayerNorm(4))
    with pytest.raises(ValueError, match="re-initialised nothing on Sequential"):
        initialize_weights(model, KAIMING, seed=1)
    with pytest.raises(ValueError, match="re-initialised nothing"):
        initialize_weights(
            nn.Sequential(nn.Linear(2, 2)),
            InitializationConfigSchema(**{**KAIMING.model_dump(), "targets": ["conv"]}),
            seed=1,
        )


@pytest.mark.parametrize(
    "plant",
    [
        lambda m: nn.init.zeros_(m.weight),
        lambda m: nn.init.constant_(m.weight, 0.3),
        lambda m: nn.init.ones_(m.bias),
        lambda m: nn.init.constant_(m.bias, 0.9),
        lambda m: m.bias.copy_(torch.linspace(-1.0, 1.0, 16)),
    ],
    ids=["zero_weight", "constant_weight", "ones_bias", "constant_bias", "bias_off_support"],
)
def test_the_detector_raises_on_an_undeclared_deliberate_init(plant) -> None:
    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
    with torch.no_grad():
        plant(model[1])
    before = model[0].weight.clone()
    with pytest.raises(InitializationConflict, match=r"\['1\.(weight|bias)"):
        initialize_weights(model, KAIMING, seed=1)
    assert torch.equal(model[0].weight, before), "the detector must run before any write"


def test_a_declared_zero_layer_is_kept_and_listed() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    nn.init.zeros_(model[1].weight)
    nn.init.zeros_(model[1].bias)
    mark_init_protected(model[1], "zero gate")
    report = initialize_weights(model, KAIMING, seed=1)
    assert torch.count_nonzero(model[1].weight) == 0
    assert report.protected == {"1": "zero gate"}
    assert set(report.skipped["protected"]) == {"1.weight", "1.bias"}


def test_subtree_protection_matches_whole_path_segments() -> None:
    model = nn.Module()
    model.a = nn.Module()
    model.a.b = nn.Linear(4, 4)
    model.a.bc = nn.Linear(4, 4)
    mark_init_protected(model.a.b, "kept")
    nn.init.zeros_(model.a.b.weight)
    report = initialize_weights(model, KAIMING, seed=1)
    assert "a.bc.weight" not in report.skipped.get("protected", ())
    assert report.reinitialised == {"Linear": 2}


def test_meta_and_lazy_parameters_are_refused() -> None:
    with torch.device("meta"):
        meta = nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="no materialised value"):
        initialize_weights(meta, KAIMING, seed=1)
    with pytest.raises(RuntimeError, match="no materialised value"):
        initialize_weights(nn.LazyLinear(2), KAIMING, seed=1)


def test_a_model_that_builds_layers_lazily_is_refused_under_a_scheme() -> None:
    from spectramr.models.initialization import builds_layers_lazily
    from spectramr.models.initialization.protection import _LAZY_TYPES

    @builds_layers_lazily("b is built on the first forward")
    class Lazy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Conv2d(1, 4, 3)
            self.b: nn.Module | None = None

    try:
        model = nn.Sequential(Lazy())
        with pytest.raises(ValueError, match=r"Lazy at '0' builds layers after construction"):
            initialize_weights(model, KAIMING, seed=1)
        assert initialize_weights(model, InitializationConfigSchema(), seed=1).scheme == "default"
    finally:
        _LAZY_TYPES.pop(Lazy, None)


def test_default_never_breaks_a_meta_or_lazy_build() -> None:
    with torch.device("meta"):
        meta = nn.Linear(2, 2)
    for model in (meta, nn.LazyLinear(2)):
        report = initialize_weights(model, InitializationConfigSchema(), seed=1)
        assert report.initial_weights_sha256 is None
        assert report.unhashed_reason and "weight" in report.unhashed_reason
        assert report.to_dict()["unhashed_reason"] == report.unhashed_reason


def test_init_weights_follow_the_model_init_stream_of_the_plan() -> None:
    def weights(master: int) -> str:
        stream = SeedPlan(master=master).stream(SeedStream.MODEL_INIT)
        report = initialize_weights(_fixture_model(), KAIMING, seed=stream)
        return report.initial_weights_sha256

    assert weights(42) == weights(42)
    assert weights(42) != weights(43)
