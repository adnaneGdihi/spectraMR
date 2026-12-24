"""Planted violations for :func:`backbone_kwargs_defects` (#2047).

One minimal ``model_kwargs`` dict per rule and per shape the rule takes, each of
which the function must reject, plus legal configurations it must accept. The
function is pure, so nothing here builds a model; the constructor's delegation is
checked by reading the raise it emits on the same dict.
"""

from __future__ import annotations

import pytest

from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from tests.unit.models.generators._node_support import to_node

_IMAGE_DOMAIN = sorted(KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES)


@pytest.mark.parametrize("backbone_type", _IMAGE_DOMAIN)
def test_force_pure_kspace_on_an_image_domain_dc_backbone(backbone_type: str) -> None:
    defects = backbone_kwargs_defects({"backbone": {"type": backbone_type}, "force_pure_kspace": True})
    assert len(defects) == 1 and "wrong domain" in defects[0]


@pytest.mark.parametrize("backbone_type", ["diff_varnet", "nafnet", "swin_diff_rec"])
def test_kspace_feature_norm_off_complex_unet(backbone_type: str) -> None:
    defects = backbone_kwargs_defects(
        {"backbone": {"type": backbone_type}, "kspace_feature_norm": "rms"}
    )
    assert defects == [
        f"kspace_feature_norm='rms' applies only to backbone_type='complex_unet', "
        f"not {backbone_type!r}."
    ]


def test_kspace_feature_norm_with_the_default_backbone() -> None:
    """An arm that omits backbone_type gets the constructor's default, not complex_unet."""
    defects = backbone_kwargs_defects({"kspace_feature_norm": "rms"})
    assert len(defects) == 1 and "not 'unet'" in defects[0]


def test_radial_band_tokens_off_complex_unet() -> None:
    defects = backbone_kwargs_defects({"backbone": {"type": "nafnet"}, "radial_band_tokens_bands": 8})
    assert len(defects) == 1 and "per-up-step seam" in defects[0]


def test_radial_band_tokens_without_force_pure_kspace() -> None:
    defects = backbone_kwargs_defects(
        {"backbone": {"type": "complex_unet"}, "radial_band_tokens_bands": 8}
    )
    assert len(defects) == 1 and "needs force_pure_kspace: true" in defects[0]


def test_declared_radial_band_tokens_rungs() -> None:
    defects = backbone_kwargs_defects(
        {
            "backbone": {"type": "complex_unet"},
            "force_pure_kspace": True,
            "radial_band_tokens_bands": 8,
            "radial_band_tokens_rungs": 29,
        }
    )
    assert len(defects) == 1 and "derived from the process's timestep count" in defects[0]


def test_misspelled_radial_band_tokens_knob() -> None:
    defects = backbone_kwargs_defects(
        {"backbone": {"type": "complex_unet"}, "radial_band_tokens_bnads": 8}
    )
    assert len(defects) == 1 and "radial_band_tokens_bnads" in defects[0]


def test_every_defect_is_reported_not_just_the_first() -> None:
    defects = backbone_kwargs_defects(
        {"backbone": {"type": "diff_varnet"}, "force_pure_kspace": True, "kspace_feature_norm": "rms"}
    )
    assert len(defects) == 2
    assert "applies only to" in defects[0] and "wrong domain" in defects[1]


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {},
        None,
        {"backbone": {"type": "diff_varnet"}, "force_pure_kspace": False},
        {"backbone": {"type": "nafnet"}, "kspace_feature_norm": "none"},
        {
            "backbone": {"type": "complex_unet"},
            "force_pure_kspace": True,
            "kspace_feature_norm": "rms",
            "radial_band_tokens_bands": 8,
            "radial_band_tokens_dim": 16,
            "radial_band_tokens_max_log": 2.0,
        },
    ],
)
def test_legal_configurations_are_accepted(model_kwargs: dict | None) -> None:
    assert backbone_kwargs_defects(model_kwargs) == []


def test_the_constructor_raises_the_first_defect() -> None:
    """The generator delegates to the function rather than keeping its own copy."""
    kwargs = {"backbone": {"type": "diff_varnet"}, "force_pure_kspace": True}
    expected = backbone_kwargs_defects(kwargs)[0]
    with pytest.raises(ValueError) as excinfo:
        KSpaceColdDiffusionGenerator(
            in_channels=2,
            out_channels=2,
            base_channels=8,
            num_layers=2,
            attention_type="none",
            **kwargs,
        )
    assert str(excinfo.value) == expected


@pytest.mark.parametrize("bad", ["ky", ["ky", "ky"], ["kz"]])
def test_kspace_geometry_planes_with_an_illegal_value(bad: object) -> None:
    defects = backbone_kwargs_defects({"backbone": {"type": "complex_unet"}, "kspace_geometry_planes": bad})
    assert len(defects) == 1 and "kspace_geometry_planes" in defects[0]


def test_kspace_geometry_planes_on_a_backbone_without_planes() -> None:
    exempt = sorted(KSpaceColdDiffusionGenerator._GEOMETRY_EXEMPT_BACKBONES)[0]
    defects = backbone_kwargs_defects({"backbone": {"type": exempt}, "kspace_geometry_planes": ["ky"]})
    assert len(defects) == 1 and "applies only to backbones built with geometry" in defects[0]


def test_a_legal_kspace_geometry_planes_is_accepted() -> None:
    kw = {"backbone": {"type": "complex_unet"}, "kspace_geometry_planes": ["support", "acquired"]}
    assert backbone_kwargs_defects(kw) == []


@pytest.mark.parametrize(
    ("params_model", "typo"),
    [
        ("PatchTransformerParams", "patch_sise"),
        ("PatchTransformerParams", "window_size"),  # another backbone's knob
        ("HATParams", "cab_wieght"),
        ("HATParams", "patch_size"),
        ("KSpaceFormerParams", "head"),
        ("LineTransformerParams", "line_axis"),  # the acquisition's, not the node's
    ],
)
def test_a_misspelt_or_foreign_transformer_knob_is_refused_by_the_params_model(params_model, typo):
    """A migrated node declares exactly what its builder reads (the model forbids the rest)."""
    from pydantic import ValidationError

    from spectramr.models.generators import backbone_params

    with pytest.raises(ValidationError, match=typo):
        getattr(backbone_params, params_model).model_validate({typo: 4})


@pytest.mark.parametrize("backbone_type", ["dit", "uvit", "diffit", "hat"])
def test_declared_transformer_knobs_are_clean(backbone_type):
    kw = {"backbone": {"type": backbone_type}, "depth": 6, "heads": 6, "timesteps": 29}
    assert backbone_kwargs_defects(kw) == []


@pytest.mark.parametrize("backbone_type", ["dit", "uvit", "diffit", "hat"])
def test_resolver_supplied_kwargs_are_not_misspellings(backbone_type):
    """``resolve_generator_kwargs`` adds ``dc_weight``; it is within hat's ``cab_weight``
    cutoff, and refusing it killed sota_hat at build (job 8961744, task 93)."""
    kw = {"backbone": {"type": backbone_type}, "depth": 6, "heads": 6, "dc_weight": 1.0, "use_dc": True}
    assert backbone_kwargs_defects(kw) == []


def test_the_resolved_hat_arm_builds_past_the_knob_check():
    """Every key the resolver adds for the real arm is known, so the set cannot drift."""
    import torch

    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs

    config = TrainingSettings.from_yaml(
        "experiments/inprogress/kspace_filling/sota_backbones/experiment_11_sota_hat.yaml"
    )
    kw = resolve_generator_kwargs(config, device=torch.device("cpu"))
    assert backbone_kwargs_defects(kw) == []


def _residual_defects(**kw) -> list[str]:
    defects = backbone_kwargs_defects({"output_residual": "input", **kw})
    return [d for d in defects if "output_residual" in d]


def test_output_residual_unknown_value() -> None:
    defects = backbone_kwargs_defects({"backbone": {"type": "complex_unet"}, "output_residual": "bogus"})
    assert any("is unknown" in d for d in defects)


@pytest.mark.parametrize("backbone_type", _IMAGE_DOMAIN)
def test_output_residual_on_a_backbone_that_pins_measured_bins(backbone_type: str) -> None:
    assert "would double them" in _residual_defects(backbone={"type": backbone_type})[0]


def test_output_residual_on_the_solver_and_on_the_bridgeless_unet() -> None:
    assert "solver" in _residual_defects(backbone={"type": "classical_sense"})[0]
    assert "never reads it" in _residual_defects(backbone={"type": "unet"}, force_pure_kspace=True)[0]


@pytest.mark.parametrize(
    ("backbone_type", "own"),
    [("nafnet", {"global_residual": True})],
)
def test_output_residual_beside_a_backbone_own_input_residual(
    backbone_type: str, own: dict
) -> None:
    assert "added twice" in _residual_defects(backbone={"type": backbone_type}, **own)[0]


@pytest.mark.parametrize(
    "kw",
    [
        {"backbone": {"type": "complex_unet"}, "force_pure_kspace": True},
        {"backbone": {"type": "dit"}},
        {"backbone": {"type": "kspace_former"}},
        {"backbone": {"type": "nafnet"}},
    ],
)
def test_output_residual_is_legal_where_nothing_else_adds_the_input(kw: dict) -> None:
    assert _residual_defects(**kw) == []


@pytest.mark.parametrize("value", [True, False])
def test_the_removed_input_residual_names_output_residual(value: bool) -> None:
    defects = backbone_kwargs_defects({"backbone": {"type": "kspace_former"}, "input_residual": value})
    assert len(defects) == 1 and "output_residual: input" in defects[0]


_UNROLLED_SEAT = {
    "force_pure_kspace": False,
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
}
_UNROLLED = ["e2e_varnet", "modl"]
_ABSENT = object()


@pytest.mark.parametrize("backbone_type", _UNROLLED)
def test_the_declared_unrolled_seat_is_clean(backbone_type: str) -> None:
    assert backbone_kwargs_defects({"backbone": {"type": backbone_type}, **_UNROLLED_SEAT}) == []


@pytest.mark.parametrize("backbone_type", _UNROLLED)
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"force_pure_kspace": True}, "force_pure_kspace: false"),
        ({"condition_with_smaps": True}, "condition_with_smaps: false"),
        ({"condition_with_smaps": _ABSENT}, "condition_with_smaps: false"),
        ({"kspace_geometry_planes": _ABSENT}, "kspace_geometry_planes: []"),
        ({"kspace_geometry_planes": ["support"]}, "kspace_geometry_planes: []"),
        ({"output_residual": "input"}, "returns the coil field itself"),
    ],
)
def test_each_unrolled_seat_rule(backbone_type: str, change: dict, match: str) -> None:
    kw = {"backbone": {"type": backbone_type}, **_UNROLLED_SEAT, **change}
    kw = {k: v for k, v in kw.items() if v is not _ABSENT}
    assert any(match in d for d in backbone_kwargs_defects(kw))


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"backbone": {"type": "e2e_varnet"}, "e2e_varnet_num_cascade": 2}, "is not a knob"),
        ({"backbone": {"type": "modl"}, "modl_unrolls": 2}, "is not a knob"),
        (to_node({"backbone_type": "modl", "modl_layers": 1}), "an integer >= 2"),
        (to_node({"backbone_type": "modl", "modl_cg_iterations": True}), "an integer >= 1"),
        (to_node({"backbone_type": "modl", "modl_lambda_init": 0.0}), "a finite number > 0"),
        (to_node({"backbone_type": "e2e_varnet", "e2e_varnet_sens_maps": "espirit"}), "one of"),
        (
            to_node({"backbone_type": "e2e_varnet", "e2e_varnet_sens_maps": "provided", "e2e_varnet_sens_chans": 8}),
            "does not build",
        ),
    ],
)
def test_unknown_and_illegal_unrolled_knobs(kw: dict, match: str) -> None:
    assert any(match in d for d in backbone_kwargs_defects({**_UNROLLED_SEAT, **kw}))


@pytest.mark.parametrize(
    ("kw", "key"),
    [
        ({"backbone": {"type": "complex_unet"}, "reflect_padding_bottleneck_layers": 3}, "reflect"),
        ({"backbone": {"type": "unet"}, "reflect_padding_bottleneck_layers": 1}, "reflect"),
        ({"backbone": {"type": "dit"}, "num_res_blocks": 6}, "num_res_blocks"),
        ({"backbone": {"type": "kspace_masked"}, "num_res_blocks": 2}, "num_res_blocks"),
        ({"backbone": {"type": "complex_unet"}, "process_type": "cartesian_mask"}, "process_type"),
        ({"backbone": {"type": "complex_unet"}, "num_physical_coils": 8}, "num_physical_coils"),
        ({"backbone": {"type": "complex_unet"}, "mask_type": "radial"}, "mask_type"),
        ({"backbone": {"type": "dit"}, "mask_type": "variable_density"}, "mask_type"),
    ],
)
def test_a_branch_owned_knob_on_a_non_reader(kw: dict, key: str) -> None:
    defects = backbone_kwargs_defects(kw)
    assert any(key in d and "Remove the key" in d for d in defects), defects


@pytest.mark.parametrize(
    "kw",
    [
        {"backbone": {"type": "unet"}, "force_pure_kspace": True, "reflect_padding_bottleneck_layers": 3},
        {"backbone": {"type": "complex_unet"}, "reflect_padding_bottleneck_layers": 0},
        {"backbone": {"type": "complex_unet"}, "reflect_padding_bottleneck_layers": 2},
        {"backbone": {"type": "dit"}, "num_res_blocks": 4},
        {"backbone": {"type": "complex_unet"}, "num_res_blocks": 6},
        {"backbone": {"type": "complex_unet"}, "process_type": "cold_diffusion"},
        {"backbone": {"type": "complex_unet"}, "num_physical_coils": 4},
        {"backbone": {"type": "dit"}, "num_physical_coils": 1},
    ],
)
def test_a_branch_owned_knob_on_its_reader_or_at_the_inert_default(kw: dict) -> None:
    assert not any("Remove the key" in d for d in backbone_kwargs_defects(kw))


def test_num_physical_coils_is_read_beside_num_repetitions() -> None:
    kw = {"backbone": {"type": "complex_unet"}, "num_physical_coils": 8, "num_repetitions": 2}
    assert not any("model_kwargs.num_physical_coils" in d for d in backbone_kwargs_defects(kw))


def test_a_mask_family_on_model_kwargs_is_refused_not_silently_defaulted() -> None:
    """The resolver reads the family from acceleration_type only; mask_type built variable_density."""
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    kw = {"backbone": {"type": "complex_unet"}, "mask_type": "radial"}
    resolved = resolve_undersampling_kwargs(AccelerationConfigSchema(density_power=1.6), kw)
    assert resolved["mask_type"] == "variable_density"  # the silent default the refusal guards
    defects = [d for d in backbone_kwargs_defects(kw) if "model_kwargs.mask_type" in d]
    assert len(defects) == 1 and "undersampling.acceleration_type" in defects[0]


def test_each_refusal_names_the_keys_it_refuses() -> None:
    """The records behind the messages: a fixed-key rule, a named rule and the attention plan."""
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.backbone_refusals import (
        backbone_kwargs_refusals,
    )
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
        model_kwarg_refusals,
    )

    kw = {"backbone": {"type": "nafnet"}, "kspace_feature_norm": "rms", "classical_lambda": 0.1}
    assert [r.keys for r in backbone_kwargs_refusals(kw)] == [
        ("classical_lambda",),
        ("kspace_feature_norm",),
    ]
    assert [r.message for r in backbone_kwargs_refusals(kw)] == backbone_kwargs_defects(kw)
    refused = model_kwarg_refusals({"backbone": {"type": "swin_diff_rec"}, "attention_type": "self"}, out_channels=8)
    assert refused[-1].keys == ("attention_type",)


def test_a_rule_naming_no_declared_key_is_a_keyless_refusal() -> None:
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.backbone_refusals import (
        backbone_kwargs_refusals,
    )

    (refusal,) = backbone_kwargs_refusals({"backbone": {"type": "classical_sense"}})
    assert refusal.keys == () and "classical_regularization" in refusal.message


@pytest.mark.parametrize(
    ("kw", "keys"),
    [
        ({"backbone": {"type": "complex_unet"}, "token_stem": "patch"}, ("token_stem",)),
    ],
)
def test_the_backbone_named_as_context_is_not_refused(kw: dict, keys: tuple) -> None:
    """PLANTED: a knob rule names backbone_type to explain itself; only the knob is refused."""
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.backbone_refusals import (
        backbone_kwargs_refusals,
    )

    assert [r.keys for r in backbone_kwargs_refusals(kw)] == [keys]


def test_a_backbone_that_cannot_condition_refuses_the_backbone_choice() -> None:
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.backbone_refusals import (
        backbone_kwargs_refusals,
    )

    refused = backbone_kwargs_refusals({"backbone": {"type": "restormer"}})
    assert any("backbone" in r.keys for r in refused), [(r.keys, r.message) for r in refused]


@pytest.mark.parametrize(
    ("kwargs", "out", "expected"),
    [
        ({}, 8, ("unet", None, False, False, 8)),
        (
            {"backbone": {"type": "complex_unet"}, "attention_type": "self", "force_pure_kspace": 1},
            2,
            ("complex_unet", "self", True, False, 2),
        ),
        ({"backbone": {"type": "unet"}, "use_complex_conv": None}, None, ("unet", None, False, False, None)),
    ],
    ids=["defaults", "declared", "unset_conv"],
)
def test_attention_plan_args_reads_the_arguments_the_plan_decides_from(kwargs, out, expected) -> None:
    from spectramr.config.schemas.child_node import DEFAULT_BACKBONE_TYPE
    from spectramr.models.generators.kspace_cold_diffusion_generator import attention_plan_args

    args = attention_plan_args(kwargs, out)
    assert tuple(args.values()) == (
        expected if kwargs else (DEFAULT_BACKBONE_TYPE, *expected[1:])
    )
    assert list(args) == [
        "backbone_type", "declared", "force_pure_kspace", "use_complex_conv", "out_channels",
    ]  # fmt: skip
