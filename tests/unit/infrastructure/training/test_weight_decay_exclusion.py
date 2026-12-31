"""``optimization.optimizer.weight_decay_exclude``: which parameters leave weight decay."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from spectramr.config.schemas.optimization import OptimizationConfigSchema  # noqa: E402
from spectramr.infrastructure.training.optimizer_resolution import (  # noqa: E402
    OptimizerConfigurationError,
    OptimizerSpec,
    build_optimizer_from_spec,
    resolve_optimizer_spec,
)
from spectramr.infrastructure.training.weight_decay_exclusion import (  # noqa: E402
    WEIGHT_DECAY_EXCLUDE_CATEGORIES,
    apply_weight_decay_exclusion,
    classify_parameters,
    exempt_from_weight_decay,
)
from spectramr.models.blocks.attention import IdentityAtInitAttention  # noqa: E402
from spectramr.models.generators.attention_gamma_groups import (  # noqa: E402
    split_attention_gamma_group,
)

ALL = ("gamma", "position", "bias", "norm")
WD = 1e-4
LR = 5e-5


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 3)
        self.norm = nn.LayerNorm(4)
        self.attn = IdentityAtInitAttention(nn.Identity())
        self.pos_embed = nn.Parameter(torch.zeros(1, 16, 4))
        self.proj = nn.Linear(4, 4, bias=False)


class _TinyWithGammaRatio(_Tiny):
    """Stands in for the k-space generator's group builder at attention_gamma_lr_ratio=10."""

    def get_differential_lr_param_groups(self, base_lr: float, weight_decay: float) -> list[dict]:
        groups = [{"params": list(self.parameters()), "lr": base_lr, "weight_decay": weight_decay}]
        return split_attention_gamma_group(groups, self, base_lr, 10.0)


def _spec(exclude: tuple[str, ...] = ()) -> OptimizerSpec:
    return OptimizerSpec(
        name="adamw",
        lr=LR,
        params={"weight_decay": WD, "eps": 1e-4},
        weight_decay_exclude=exclude,
    )


def _wd_by_param(optimizer: torch.optim.Optimizer) -> dict[int, float]:
    return {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}


def _signature(groups: list[dict]) -> list[tuple]:
    return [
        (
            tuple(id(p) for p in g["params"]),
            tuple(sorted((k, repr(v)) for k, v in g.items() if k != "params")),
        )
        for g in groups
    ]


def test_exactly_the_intended_params_land_at_zero_decay() -> None:
    model = _Tiny()
    opt = build_optimizer_from_spec(_spec(ALL), model)
    wd = _wd_by_param(opt)
    no_decay = {
        model.conv.bias,
        model.norm.weight,
        model.norm.bias,
        model.attn.gamma,
        model.pos_embed,
    }
    decayed = {model.conv.weight, model.proj.weight}
    assert {id(p) for p in no_decay} | {id(p) for p in decayed} == {
        id(p) for p in model.parameters()
    }
    assert all(wd[id(p)] == 0.0 for p in no_decay)
    assert all(wd[id(p)] == WD for p in decayed)


def test_categories_follow_the_documented_precedence() -> None:
    model = _Tiny()
    cat = classify_parameters(model)
    assert cat[id(model.attn.gamma)] == "gamma"
    assert cat[id(model.pos_embed)] == "position"
    assert cat[id(model.conv.bias)] == "bias"
    assert cat[id(model.norm.bias)] == "bias"
    assert cat[id(model.norm.weight)] == "norm_layer"
    assert id(model.conv.weight) not in cat and id(model.proj.weight) not in cat
    assert WEIGHT_DECAY_EXCLUDE_CATEGORIES == ALL


def test_a_subset_moves_only_its_categories() -> None:
    model = _Tiny()
    wd = _wd_by_param(build_optimizer_from_spec(_spec(("gamma",)), model))
    assert wd[id(model.attn.gamma)] == 0.0
    assert all(v == WD for k, v in wd.items() if k != id(model.attn.gamma))


def test_a_subset_takes_parameters_an_earlier_category_would_have_claimed() -> None:
    model = _Tiny()
    model.norm.position_scale = nn.Parameter(torch.ones(1))
    norm_only = _wd_by_param(build_optimizer_from_spec(_spec(("norm",)), model))
    assert norm_only[id(model.norm.weight)] == 0.0
    assert norm_only[id(model.norm.bias)] == 0.0
    assert norm_only[id(model.conv.bias)] == WD
    position_only = _wd_by_param(build_optimizer_from_spec(_spec(("position",)), model))
    assert position_only[id(model.norm.position_scale)] == 0.0
    assert position_only[id(model.pos_embed)] == 0.0
    assert position_only[id(model.attn.gamma)] == WD


def test_record_is_set_on_the_model() -> None:
    model = _Tiny()
    build_optimizer_from_spec(_spec(ALL), model)
    record = model.weight_decay_exclusion_record
    assert record["categories"] == list(ALL)
    assert record["moved_to_zero_decay_numel"] == {
        "gamma": 1,
        "position": 64,
        "bias": 8,
        "norm_layer": 4,
        "one_dim": 0,
    }


def test_one_dim_model_content_is_not_recorded_as_norm() -> None:
    model = _Tiny()
    model.mask_token = nn.Parameter(torch.zeros(4))
    build_optimizer_from_spec(_spec(("norm",)), model)
    moved = model.weight_decay_exclusion_record["moved_to_zero_decay_numel"]
    # one_dim: the 4-element mask token plus the 1-element attention gamma (gamma undeclared).
    assert moved == {"norm_layer": 8, "one_dim": 5}


def test_knob_absent_builds_the_groups_it_built_before() -> None:
    model = _Tiny()
    opt = build_optimizer_from_spec(_spec(), model)
    ref = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, eps=1e-4)
    assert _signature(opt.param_groups) == _signature(ref.param_groups)
    assert not hasattr(model, "weight_decay_exclusion_record")

    gamma_model = _TinyWithGammaRatio()
    opt = build_optimizer_from_spec(_spec(), gamma_model)
    ref = torch.optim.AdamW(
        gamma_model.get_differential_lr_param_groups(LR, WD), lr=LR, weight_decay=WD, eps=1e-4
    )
    assert _signature(opt.param_groups) == _signature(ref.param_groups)


def test_composes_with_attention_gamma_lr_ratio() -> None:
    model = _TinyWithGammaRatio()
    opt = build_optimizer_from_spec(_spec(ALL), model)
    by_param = {id(p): g for g in opt.param_groups for p in g["params"]}
    gamma_group = by_param[id(model.attn.gamma)]
    assert gamma_group["lr"] == pytest.approx(10 * LR)
    assert gamma_group["weight_decay"] == 0.0
    assert gamma_group["name"] == "attention_gamma"
    assert by_param[id(model.norm.weight)]["lr"] == LR
    assert by_param[id(model.norm.weight)]["weight_decay"] == 0.0
    assert by_param[id(model.conv.weight)]["weight_decay"] == WD


def test_split_groups_carry_no_new_keys() -> None:
    """The DeepSpeed CPU-Adam rebuild raises on a group key it does not map."""
    model = _Tiny()
    groups = apply_weight_decay_exclusion(list(model.parameters()), model, ALL, WD)
    assert all(set(g) <= {"params", "weight_decay"} for g in groups)


def test_categories_matching_nothing_raise() -> None:
    model = nn.Sequential(nn.Linear(4, 4, bias=False))
    with pytest.raises(ValueError, match="matches no"):
        build_optimizer_from_spec(_spec(("position",)), model)


def test_a_declaration_alone_satisfies_the_matches_nothing_guard() -> None:
    class _Table(nn.Module):
        weight_decay_category = "position"

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 4))

    model = nn.Sequential(_Table())
    optimizer = build_optimizer_from_spec(_spec(("position",)), model)
    assert set(_wd_by_param(optimizer).values()) == {0.0}


def test_bare_parameter_iterable_raises() -> None:
    with pytest.raises(OptimizerConfigurationError, match="bare parameter"):
        build_optimizer_from_spec(_spec(ALL), list(_Tiny().parameters()))


def test_resolver_reads_the_knob_for_the_generator_only() -> None:
    cfg = OptimizationConfigSchema(
        optimizer={"type": "adamw", "weight_decay": WD, "weight_decay_exclude": ["norm", "bias"]}
    )
    gen = resolve_optimizer_spec(cfg)
    assert gen.weight_decay_exclude == ("norm", "bias")
    assert gen.as_provenance()["weight_decay_exclude"] == ["norm", "bias"]
    assert resolve_optimizer_spec(cfg, role="discriminator").weight_decay_exclude == ()


def test_resolver_raises_for_an_optimizer_without_weight_decay() -> None:
    cfg = OptimizationConfigSchema(optimizer={"type": "lbfgs", "weight_decay_exclude": ["norm"]})
    with pytest.raises(OptimizerConfigurationError, match="takes no weight_decay"):
        resolve_optimizer_spec(cfg)


@pytest.mark.parametrize("name", ["adam", "adamw"])
def test_resolver_raises_when_there_is_no_decay_to_exclude(name: str) -> None:
    """Planted: at weight_decay 0 every group stays whole and the knob would be inert."""
    cfg = OptimizationConfigSchema(
        optimizer={"type": name, "weight_decay": 0.0, "weight_decay_exclude": ["norm"]}
    )
    with pytest.raises(OptimizerConfigurationError, match="no decay to exclude"):
        resolve_optimizer_spec(cfg)


def _c0_like(attention_type: str) -> nn.Module:
    """The relaunch_c0 arm's model_kwargs at small widths, plus what ModelBuilder injects."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=8,
        num_res_blocks=1,
        timesteps=35,
        timestep_embedding_scale="integer",
        sampling_steps=35,
        time_embedding_dim=16,
        num_physical_coils=4,
        force_pure_kspace=True,
        network_log_compress=True,
        backbone={"type": "complex_unet"},
        attention_type=attention_type,
        process_type="cold_diffusion",
        num_contrasts=3,
        reflect_padding_bottleneck_layers=0,
        dc_method="whitened_guard",
        reverse_sampling_mode="single_call_dc",
        reverse_decay_envelope="per_sample",
        reverse_clip_ratio=1.3,
        output_kspace_clip_ratio=1.3,
        output_kspace_clip_reference="band_local",
        kspace_feature_norm="rms",
        sampler_sigma=0.0,
        sampler_seed=42,
        selection_rule="fixed",
        kspace_log_scaled=False,
        dc_noise_sigma_source="committed",
        dc_guard_radius=3.0,
    )


@pytest.mark.parametrize("attention_type", ["none", "dual_domain"])
def test_c0_grouping_is_unchanged_by_the_position_module_rule(attention_type: str) -> None:
    """C0 has no position table or mask token, so ``position`` claims none of its parameters."""
    model = _c0_like(attention_type)
    assert classify_parameters(model, ALL) == classify_parameters(model, ("gamma", "bias", "norm"))


def _dit() -> nn.Module:
    from spectramr.models.generators.dit_backbone import DiTBackbone

    return DiTBackbone(
        in_channels=2, out_channels=2, image_size=16, dim=16, depth=1, heads=2, patch_size=4
    )


def _line_backbone(name: str) -> nn.Module:
    from spectramr.models.generators.kspace_ar_backbone import KSpaceARBackbone
    from spectramr.models.generators.kspace_masked_backbone import KSpaceMaskedBackbone

    cls = {"kspace_ar": KSpaceARBackbone, "kspace_masked": KSpaceMaskedBackbone}[name]
    return cls(in_channels=2, out_channels=2, image_size=16, dim=16, depth=1, heads=2)


def test_dit_position_table_lands_in_position() -> None:
    model = _dit()
    assert classify_parameters(model)[id(model.positions.table)] == "position"


@pytest.mark.parametrize("name", ["kspace_ar", "kspace_masked"])
def test_line_table_and_mask_token_land_in_position_at_zero_decay(name: str) -> None:
    """Planted: both leaves are named ``table`` / ``mask_token`` and are >= 2-D, so they decayed."""
    model = _line_backbone(name)
    cat = classify_parameters(model)
    assert cat[id(model.positions.table)] == "position"
    assert cat[id(model.mask_token)] == "position"
    wd = _wd_by_param(build_optimizer_from_spec(_spec(("position",)), model))
    assert wd[id(model.positions.table)] == 0.0
    assert wd[id(model.mask_token)] == 0.0


def test_an_undeclared_category_on_a_module_class_raises() -> None:
    class _Bad(nn.Module):
        weight_decay_category = "embedding"

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2, 2))

    with pytest.raises(ValueError, match="weight_decay_category='embedding'"):
        classify_parameters(_Bad())


class _Log(nn.Module):
    never_weight_decay = frozenset({"log_mu"})

    def __init__(self) -> None:
        super().__init__()
        self.log_mu = nn.Parameter(torch.tensor([-3.0]))
        self.weight = nn.Parameter(torch.ones(4, 4))


@pytest.mark.parametrize("exclude", [(), ("bias",), ("gamma",)])
def test_a_parameter_decay_would_change_the_meaning_of_never_decays(exclude) -> None:
    model = nn.Sequential(nn.Conv2d(2, 4, 3), _Log())
    decay = _wd_by_param(build_optimizer_from_spec(_spec(exclude), model))
    assert decay[id(model[1].log_mu)] == 0
    assert decay[id(model[1].weight)] == decay[id(model[0].weight)] == WD
    record = model.weight_decay_exclusion_record
    assert record["never_decayed"] == ["1.log_mu"] and ("categories" in record) == bool(exclude)  # ty: ignore[invalid-argument-type, not-subscriptable, unsupported-operator]
    assert len(decay) == len(list(model.parameters()))


def test_a_learned_mu_is_not_pulled_towards_one() -> None:
    from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer

    pytest.importorskip("spectramr_io.solvers")
    layer = solver_layer("cg_sense", mu=MuSpec(0.05, learnable=True))
    optimizer = build_optimizer_from_spec(_spec(), layer)
    layer.log_mu.grad = torch.zeros_like(layer.log_mu)  # ty: ignore[invalid-assignment]
    before = layer.log_mu.detach().clone()  # ty: ignore[missing-union-attribute]
    optimizer.step()
    assert torch.equal(layer.log_mu, before)


def test_a_model_without_such_a_parameter_keeps_its_groups() -> None:
    model = _Tiny()
    params = list(model.parameters())
    assert exempt_from_weight_decay(params, model, WD) is params
    assert not hasattr(model, "weight_decay_exclusion_record")
