"""A model-scoped rename is refused in authored YAML and lifted, loudly, from a run snapshot.

Planted: the scoped key under its own model_type and under another, a conflicting pair, an
unknown model_type in a scope, a misshapen scope, and a global entry left as it was.
"""

from __future__ import annotations

import logging

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    MODEL_KWARG_RELOCATIONS,
    Relocation,
    relocation_for,
    targets,
    validate_relocation_scopes,
)
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from tests.unit.infrastructure.builders.test_model_kwarg_relocations import _ARM
from tests.unit.infrastructure.builders.test_model_kwarg_relocations import (
    _authored as _kspace_authored,
)


def _authored(model_kwargs: dict, model_type: str) -> dict:
    """Only the k-space arm keeps its backbone keys; another class does not declare them."""
    data = _kspace_authored(model_kwargs, model_type=model_type)
    if model_type != "kspace_cold_diffusion":
        data["model"]["model_kwargs"] = {
            k: v for k, v in data["model"]["model_kwargs"].items() if k not in _ARM
        }
    return data

_SCOPED = "vqgan_generator"
_OTHER = "kspace_cold_diffusion"


def _declared(model_type: str, model_kwargs: dict) -> dict:
    data = _authored(model_kwargs, model_type=model_type)
    return TrainingSettings.settings_from_dict(data).model_dump(mode="json", exclude_unset=True)


def _lift(declared: dict) -> dict:
    return relocate_snapshot_model_kwargs(
        declared, TrainingSettings.model_validate(declared), "run"
    )


def test_a_scoped_key_is_refused_in_authored_yaml_naming_the_new_key() -> None:
    settings = TrainingSettings.settings_from_dict(
        _authored({"hiddein_channels": 64}, model_type=_SCOPED)
    )
    assert set(misplaced_model_kwargs(settings)) == {"hiddein_channels"}
    with pytest.raises(
        ValueError, match="renamed hidden_channels for model_type 'vqgan_generator'"
    ):
        refuse_misplaced_model_kwargs(settings)


def test_a_scoped_key_under_another_model_type_is_untouched() -> None:
    settings = TrainingSettings.settings_from_dict(
        _authored({"hiddein_channels": 64}, model_type=_OTHER)
    )
    # No relocation record applies; the closed generator refuses the key as undeclared instead.
    assert "never reaches" in misplaced_model_kwargs(settings)["hiddein_channels"]
    assert relocation_for("hiddein_channels", _OTHER) is None


def test_a_scoped_key_is_lifted_from_a_snapshot_with_a_warning(caplog) -> None:
    declared = _declared(_SCOPED, {"hiddein_channels": 64})
    with caplog.at_level(logging.WARNING):
        lifted = _lift(declared)
    assert lifted["model"]["model_kwargs"]["hidden_channels"] == 64
    assert "hiddein_channels" not in lifted["model"]["model_kwargs"]
    assert any("`hiddein_channels` -> `hidden_channels`" in r.getMessage() for r in caplog.records)


def test_a_snapshot_under_another_model_type_is_returned_unchanged() -> None:
    declared = _declared(_OTHER, {"hiddein_channels": 64})
    kept = _lift(declared)["model"]["model_kwargs"]
    assert "hidden_channels" not in kept and "hiddein_channels" not in kept  # dropped, not renamed


def test_old_and_new_names_with_different_values_raise_in_a_snapshot() -> None:
    declared = _declared(_SCOPED, {"hiddein_channels": 64, "hidden_channels": 32})
    with pytest.raises(ValueError, match="disagrees with hidden_channels=32"):
        _lift(declared)


def test_old_and_new_names_with_equal_values_collapse() -> None:
    lifted = _lift(_declared(_SCOPED, {"hiddein_channels": 64, "hidden_channels": 64}))
    assert lifted["model"]["model_kwargs"]["hidden_channels"] == 64
    assert "hiddein_channels" not in lifted["model"]["model_kwargs"]


def test_an_unknown_model_type_in_a_scope_raises_at_load() -> None:
    table = {"x": (Relocation("y", "renamed", "2026-11-23", "r", ("no_such_model",)),)}
    with pytest.raises(ValueError, match="unregistered model_types"):
        validate_relocation_scopes(table, {"vqgan_generator"})


@pytest.mark.parametrize(
    "rec",
    [
        Relocation("y", "renamed", "2026-11-23", "r"),
        Relocation("a.b", "ssot-copy", "2026-11-23", "r", ("vqgan_generator",)),
    ],
    ids=["unscoped_rename", "scoped_copy"],
)
def test_a_misshapen_scope_raises(rec: Relocation) -> None:
    with pytest.raises(ValueError, match="only a renamed, child, unbuilt or moved record"):
        validate_relocation_scopes({"x": (rec,)}, {"vqgan_generator"})


def _moved(*models: str) -> Relocation:
    return Relocation("a.b", "moved", "2026-11-23", "r", models)


@pytest.mark.parametrize(
    ("recs", "match"),
    [
        ((_moved("m1"), _moved("m1")), "scopes overlap"),
        ((_moved("m1"), _moved()), "none beside a scoped one"),
        ((_moved("nope"),), "unregistered model_types"),
    ],
    ids=["overlap", "beside_unscoped", "unregistered"],
)
def test_a_scoped_move_is_held_to_the_scope_rules(recs, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_relocation_scopes({"x": recs}, {"m1"})


def test_a_scoped_move_validates() -> None:
    validate_relocation_scopes({"x": (_moved("m1"),)}, {"m1"})


def test_the_shipped_table_validates_against_the_registry() -> None:
    assert relocation_for("hiddein_channels", _SCOPED) is not None  # runs the registry check


def test_a_global_entry_binds_every_model_type() -> None:
    for model_type in (_SCOPED, _OTHER):
        assert relocation_for("dc_method", model_type) is MODEL_KWARG_RELOCATIONS["dc_method"][0]


def _rn(new: str, *models: str) -> Relocation:
    return Relocation(new, "renamed", "2026-11-23", "r", models)


def test_overlapping_scopes_of_one_key_raise() -> None:
    table = {"x": (_rn("a", "m1", "m2"), _rn("b", "m2"))}
    with pytest.raises(ValueError, match=r"scopes overlap on \['m2'\]"):
        validate_relocation_scopes(table, {"m1", "m2"})


def test_a_global_record_beside_a_scoped_one_raises() -> None:
    table = {"x": (Relocation("model.in_channels", "ssot-copy", "2026-11-23", "r"), _rn("a", "m1"))}
    with pytest.raises(ValueError, match="none beside a scoped one"):
        validate_relocation_scopes(table, {"m1"})


def test_two_unscoped_records_of_one_key_raise() -> None:
    rec = Relocation("model.in_channels", "ssot-copy", "2026-11-23", "r")
    with pytest.raises(ValueError, match="at most one unscoped"):
        validate_relocation_scopes({"x": (rec, rec)}, set())


def test_disjoint_scoped_renames_each_resolve_to_their_own_name(monkeypatch) -> None:
    from spectramr.infrastructure.builders import model_kwarg_relocation_table as t

    table = {"x": (_rn("a", "m1"), _rn("b", "m2"))}
    validate_relocation_scopes(table, {"m1", "m2"})
    monkeypatch.setattr(t, "MODEL_KWARG_RELOCATIONS", table)
    assert relocation_for("x", "m1").canonical == "a"
    assert relocation_for("x", "m2").canonical == "b"
    assert relocation_for("x", "m3") is None


@pytest.mark.parametrize(
    ("old", "new"), [("base_dim", "base_channels"), ("n_steps", "num_timesteps")]
)
def test_tissue_diffusion_renames_are_scoped_to_that_model_type(old: str, new: str) -> None:
    rec = relocation_for(old, "tissue_diffusion_mri")
    assert rec is not None and rec.kind == "renamed" and rec.canonical == new
    assert relocation_for(old, _OTHER) is None


def test_n_layers_is_renamed_to_num_layers_where_the_constructor_renamed_it() -> None:
    for model_type in (
        "cs_mno_operator",
        "hs_mno_operator",
        "c_mno_operator",
        "s_mno_operator",
        "me_mno_operator",
    ):
        rec = relocation_for("n_layers", model_type)
        assert rec is not None and rec.kind == "renamed" and rec.canonical == "num_layers"
    assert relocation_for("n_layers", "standard_unet") is None


@pytest.mark.parametrize(
    ("old", "new", "model"),
    [("width", "hidden_channels", "q_fno"), ("embed_dim", "d_model", "kspace_gpt")],
)
def test_alias_renames_are_scoped_to_their_model_type(old: str, new: str, model: str) -> None:
    rec = relocation_for(old, model)
    assert rec is not None and rec.kind == "renamed" and rec.canonical == new
    assert relocation_for(old, _OTHER) is None


def _child(*paths: str, models: tuple[str, ...] = ("m1",)) -> Relocation:
    return Relocation(tuple(paths), "child", "2026-11-23", "r", models)


def test_a_child_record_fans_one_key_out_to_every_target() -> None:
    rec = _child("mean.params.features", "direction.params.features")
    assert targets(rec) == ("mean.params.features", "direction.params.features")
    assert targets(Relocation("num_layers", "renamed", "d", "r", ("m1",))) == ("num_layers",)
    validate_relocation_scopes({"features": (rec,)}, {"m1"})


@pytest.mark.parametrize(
    "rec",
    [
        Relocation(("mean.type",), "child", "d", "r"),
        _child("mean.params"),
        _child("mean.params.a.b"),
        _child("mean.weights.a"),
        Relocation(("a.b",), "moved", "d", "r"),
    ],
    ids=["unscoped", "empty_params", "nested_param", "other_member", "tuple_on_move"],
)
def test_a_child_record_outside_the_grammar_or_unscoped_raises(rec: Relocation) -> None:
    with pytest.raises(ValueError, match=r"child, unbuilt or moved record|not a valid target"):
        validate_relocation_scopes({"x": (rec,)}, {"m1"})


def test_a_bare_slot_target_reshapes_a_flat_mapping() -> None:
    validate_relocation_scopes({"x": (_child("mean"),)}, {"m1"})


def test_the_two_consumers_scope_one_key_to_their_own_targets() -> None:
    posterior = relocation_for("features", "posterior_direction_head")
    kernel = relocation_for("features", "kernel_prediction_denoiser")
    assert targets(posterior) == ("mean.params.features", "direction.params.features")
    assert targets(kernel) == ("kernel.params.features",)
    assert relocation_for("features", _OTHER) is None
    assert relocation_for("window", "kernel_prediction_denoiser").canonical == "window_size"


@pytest.mark.parametrize(
    "model_type", ["configurable_unet", "standard_unet", "enhanced_deep_unet", "enhanced_unet"]
)
@pytest.mark.parametrize(
    "key",
    [
        "num_res_blocks",
        "num_residual_blocks",
        "attention_resolutions",
        "feature_dim",
        "max_features",
    ],
)
def test_a_layer_the_unet_does_not_have_is_refused_with_the_old_meaning(
    model_type: str, key: str
) -> None:
    settings = TrainingSettings.settings_from_dict(_authored({key: 2}, model_type=model_type))
    assert set(misplaced_model_kwargs(settings)) == {key}
    with pytest.raises(ValueError, match=r"not honoured.*one block per level"):
        refuse_misplaced_model_kwargs(settings)


@pytest.mark.parametrize(
    "model_type", ["configurable_unet", "standard_unet", "enhanced_deep_unet", "enhanced_unet"]
)
@pytest.mark.parametrize("key", ["latent_dim", "z_dim"])
def test_a_unet_has_no_latent_so_latent_dim_and_the_old_z_dim_are_refused(
    model_type: str, key: str
) -> None:
    settings = TrainingSettings.settings_from_dict(_authored({key: 64}, model_type=model_type))
    assert set(misplaced_model_kwargs(settings)) == {key}
    with pytest.raises(ValueError, match=rf"model_kwargs\.{key} is not honoured.*{model_type}.*no latent"):
        refuse_misplaced_model_kwargs(settings)


def test_z_dim_still_renames_to_latent_dim_where_the_constructor_reads_it() -> None:
    assert relocation_for("z_dim", "stylegan").canonical == "latent_dim"
    assert relocation_for("z_dim", "standard_unet").kind == "unbuilt"


def test_the_unbuilt_refusal_is_scoped_to_the_unet_family() -> None:
    assert relocation_for("num_res_blocks", "complex_unet") is None
    settings = TrainingSettings.settings_from_dict(
        _authored({"num_res_blocks": 2}, model_type="complex_unet")
    )
    assert "num_res_blocks" not in misplaced_model_kwargs(settings)


def _bb(model: str, *backbones: str) -> Relocation:
    return Relocation("backbone.params.b", "child", "2026-11-24", "r", (model,), backbones=backbones)


@pytest.mark.parametrize(
    ("recs", "match"),
    [
        ((_bb("m1", "dit"), _bb("m1", "dit", "hat")), "scopes overlap"),
        ((_bb("m1", "dit"), _bb("m1")), "scopes overlap"),
        ((_bb("m1", "dit"), _bb("m1", "dit")), "scopes overlap"),
        ((Relocation("a.b", "moved", "2026-11-24", "r", (), backbones=("dit",)),), "needs its model"),
    ],
    ids=["shared_backbone", "backbone_beside_all", "same_backbone", "backbone_without_model"],
)
def test_overlapping_scopes_across_model_and_backbone_are_refused(recs, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_relocation_scopes({"x": recs}, {"m1", "m2"})


def test_one_key_may_bind_different_backbones_of_one_model_and_the_same_one_in_another() -> None:
    recs = (_bb("m1", "dit"), _bb("m1", "hat"), _bb("m2", "dit"))
    validate_relocation_scopes({"x": recs}, {"m1", "m2"})


def test_a_backbone_scoped_record_binds_only_its_backbone() -> None:
    from spectramr.infrastructure.builders import model_kwarg_relocation_table as table

    rec = _bb("kspace_cold_diffusion", "dit")
    saved = dict(table.MODEL_KWARG_RELOCATIONS)
    table.MODEL_KWARG_RELOCATIONS["planted_key"] = (rec,)
    try:
        assert relocation_for("planted_key", "kspace_cold_diffusion", backbone="dit") is rec
        assert relocation_for("planted_key", "kspace_cold_diffusion", backbone="hat") is None
        assert relocation_for("planted_key", "kspace_cold_diffusion", backbone=None) is None
    finally:
        table.MODEL_KWARG_RELOCATIONS.clear()
        table.MODEL_KWARG_RELOCATIONS.update(saved)
