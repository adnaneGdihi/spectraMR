"""Article 8.3: a key that left ``model.model_kwargs`` is refused, and a run snapshot is lifted.

Planted per key class: an SSOT copy equal to its owner, one that differs, a moved key, and
a key the constructor does not declare (step 2b), whether its schema or a readership row
strips it. A declared or renamed key, or the constructor's own refusal, is never misplaced.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders import model_kwarg_claims as claims_mod
from spectramr.infrastructure.builders.kwarg_fate import FateKind
from spectramr.infrastructure.builders.model_kwarg_claims import KeyClaims
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    MODEL_KWARG_RELOCATIONS,
    moved_model_kwargs,
    KwargClass,
    judge_model_kwargs,
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
    warn_swallowed_model_kwargs,
)
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from tests.utils.minimal_settings import _FIXTURE_DIR

_ARM = {"backbone": {"type": "complex_unet", "params": {}}, "force_pure_kspace": True}


def _authored(model_kwargs: dict, **model: object) -> dict:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {
        "model_type": "kspace_cold_diffusion",
        "model_kwargs": {**_ARM, **model_kwargs},
    }
    base["model"].update(model)
    base.setdefault("physics", {})["data_consistency"] = {"enabled": True, "method": "hard"}
    return base


def _settings(model_kwargs: dict, **model: object) -> TrainingSettings:
    return TrainingSettings.settings_from_dict(_authored(model_kwargs, **model))


def _declared(model_kwargs: dict, **model: object) -> dict:
    """A run snapshot's ``_declared`` block: the loaded settings, unset fields excluded."""
    return _settings(model_kwargs, **model).model_dump(mode="json", exclude_unset=True)


def test_the_table_covers_the_article_8_3_keys() -> None:
    copies = {k for k, (r, *_) in MODEL_KWARG_RELOCATIONS.items() if r.kind == "ssot-copy"}
    assert copies == {
        "num_contrasts", "timesteps", "num_timesteps", "sampling_steps",
        "dc_method", "dc_weight", "use_dc", "in_channels", "out_channels",
    }  # fmt: skip
    assert set(moved_model_kwargs("kspace_cold_diffusion", MODEL_KWARG_RELOCATIONS)) == {
        "kan_lr_ratio", "kan_weight_decay_ratio", "attention_gamma_lr_ratio",
        "vae_checkpoint_path", "freeze_vae", "backbone_checkpoint", "mean_checkpoint",
        "gain_mode", "contrast_dropout", "gain_ratio_prior", "series_gain",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("model_kwargs", "needle"),
    [
        ({"dc_method": "hard"}, "duplicates physics.data_consistency.method"),  # equal copy
        ({"dc_method": "soft"}, "duplicates physics.data_consistency.method"),  # differing
        ({"freeze_vae": False}, "moved to model.warm_start.freeze_vae"),
        ({"kan_lr_ratio": 0.1}, "category_groups.kan_spline.lr_multiplier"),
        ({"gain_mode": "projected"}, "moved to training.calibrated_qmap.gain_mode"),
    ],
)
def test_a_misplaced_key_raises_naming_its_new_path(model_kwargs: dict, needle: str) -> None:
    settings = _settings(model_kwargs)
    assert set(misplaced_model_kwargs(settings)) == set(model_kwargs)
    with pytest.raises(ValueError, match=r"Article 8\.3") as info:
        refuse_misplaced_model_kwargs(settings)
    assert needle in str(info.value)


@pytest.mark.parametrize("declared", [1, 3])
def test_a_channel_copy_is_refused_equal_or_not(declared: int) -> None:
    settings = _settings({"in_channels": declared}, in_channels=1)
    assert "duplicates model.in_channels" in misplaced_model_kwargs(settings)["in_channels"]


def test_a_buildable_arm_is_not_misplaced() -> None:
    assert misplaced_model_kwargs(_settings({})) == {}
    refuse_misplaced_model_kwargs(_settings({}))


class _VarKwargs:
    def __init__(self, depth: int = 4, **kwargs: object) -> None:
        pass


class _Strict:
    def __init__(self, depth: int = 4) -> None:
        pass


class _Named:
    def __init__(self, num_contrasts: int = 1) -> None:
        pass


def _plant(monkeypatch: pytest.MonkeyPatch, claims: dict[str, KeyClaims]) -> TrainingSettings:
    monkeypatch.setattr(claims_mod, "settings_kwarg_claims", lambda settings: claims)
    return _settings(dict.fromkeys(claims, 1))


def _judge(monkeypatch, cls: type, claims: dict[str, KeyClaims]) -> dict:
    import spectramr.models.registry as registry_mod

    monkeypatch.setattr(registry_mod, "get_model_class", lambda name: cls)
    return judge_model_kwargs(_plant(monkeypatch, claims))


def test_a_key_the_constructor_does_not_declare_is_misplaced(monkeypatch) -> None:
    """PLANTED: a strict class does not declare two keys (one relocated); a row strips a third."""
    strict = _judge(monkeypatch, _Strict, {"num_contrasts": KeyClaims(), "time_dim": KeyClaims()})
    row = KeyClaims(readership=("stripped", "drops it unread"))
    swallowing = _judge(monkeypatch, _VarKwargs, {"dropout": row})
    misplaced = {k: j.message for k, j in (strict | swallowing).items() if j.misplaced}
    assert set(misplaced) == {"num_contrasts", "time_dim", "dropout"}
    for key in ("time_dim", "dropout"):
        assert f"model.model_kwargs.{key}" in misplaced[key]
        assert "'kspace_cold_diffusion'" in misplaced[key]
    assert "duplicates data.multi_contrast" in misplaced["num_contrasts"]


@pytest.mark.parametrize(
    ("cls", "claims"),
    [
        (_Named, KeyClaims()),
        (_VarKwargs, KeyClaims(folded_into="num_timesteps")),
        (_VarKwargs, KeyClaims(refusal="the constructor raises")),
        (_VarKwargs, KeyClaims(readership=("refused", "G"))),
    ],
    ids=["declared", "renamed", "constructor_refusal", "refused_row"],
)
def test_a_key_the_constructor_takes_or_refuses_itself_is_not_misplaced(
    monkeypatch, cls, claims
) -> None:
    judged = _judge(monkeypatch, cls, {"num_contrasts": claims})
    assert not any(j.misplaced for j in judged.values())


# --- the snapshot lift ------------------------------------------------------------------


def _lift(declared: dict, path: str = "run") -> dict:
    settings = TrainingSettings.model_validate(declared)
    return relocate_snapshot_model_kwargs(declared, settings, path)


def test_an_equal_ssot_copy_is_dropped_from_a_snapshot() -> None:
    lifted = _lift(_declared({"dc_method": "hard"}), "run")
    assert "dc_method" not in lifted["model"]["model_kwargs"]
    assert lifted["model"]["model_kwargs"] == _ARM


def test_a_differing_ssot_copy_in_a_snapshot_raises() -> None:
    with pytest.raises(ValueError, match=r"disagrees with physics\.data_consistency\.method"):
        _lift(_declared({"dc_method": "soft"}), "run")


def test_a_moved_key_is_lifted_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        lifted = _lift(_declared({"freeze_vae": False}), "run")
    assert lifted["model"]["warm_start"] == {"freeze_vae": False}
    assert "freeze_vae" not in lifted["model"]["model_kwargs"]
    assert any(
        "`freeze_vae` -> `model.warm_start.freeze_vae`" in r.getMessage() for r in caplog.records
    )
    TrainingSettings.model_validate(lifted)


def test_a_moved_key_whose_home_is_declared_raises() -> None:
    declared = _declared({"freeze_vae": False}, warm_start={"freeze_vae": True})
    with pytest.raises(ValueError, match="both declare it"):
        _lift(declared)


def test_a_snapshot_without_misplaced_keys_is_returned_unchanged() -> None:
    declared = _declared({})
    assert _lift(declared) is declared


def test_settings_from_resolved_config_lifts_the_snapshot(tmp_path) -> None:
    from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    path = tmp_path / "resolved_config.json"
    declared = _declared({"dc_method": "hard", "freeze_vae": False})
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    rebuilt = settings_from_resolved_config(path)
    assert rebuilt.model.model_kwargs == _ARM
    assert rebuilt.model.warm_start.freeze_vae is False
    assert misplaced_model_kwargs(rebuilt) == {}


# --- child nodes: a flat snapshot is lifted to the nodes that own the keys -----------------

_N2N = Path(__file__).resolve().parents[4] / "experiments/inprogress/n2n_repetition"
_FEATURES = {"features": [32, 64, 128, 256], "attention_type": "dual_domain"}


def _flat_snapshot(arm: str, flat: dict, *, drop: tuple[str, ...] = ("warm_start",)) -> tuple[dict, dict]:
    """``(the arm's _declared block, the same run as the pre-node flat spelling)``."""
    declared = TrainingSettings.from_yaml(_N2N / arm).model_dump(mode="json", exclude_unset=True)
    legacy = json.loads(json.dumps(declared))
    legacy["model"]["model_kwargs"] = flat
    for key in drop:
        legacy["model"].pop(key, None)
    return declared, legacy


def test_a_flat_posterior_snapshot_lifts_to_two_nodes_and_the_warm_start(caplog) -> None:
    declared, legacy = _flat_snapshot(
        "n2n_p_posterior_directions_m4raw.yaml",
        {"rank": 4, "mean_checkpoint": "a.safetensors", "feature_domain": "kspace", **_FEATURES},
    )
    with caplog.at_level(logging.WARNING):
        lifted = _lift(legacy)
    nodes = lifted["model"]["model_kwargs"]
    want = declared["model"]["model_kwargs"]
    assert nodes["mean"] == nodes["direction"] == want["mean"] == want["direction"]
    assert lifted["model"]["warm_start"] == {"mean_checkpoint": "a.safetensors"}
    assert set(nodes) == {"rank", "mean", "direction"}
    assert any("`features` -> `mean.params.features, direction.params.features`" in r.getMessage() for r in caplog.records)


def test_a_flat_kernel_snapshot_lifts_the_rename_and_the_node() -> None:
    declared, legacy = _flat_snapshot(
        "n2n_k_rep_kernel_m4raw.yaml",
        {"window": 9, "kernel_model_type": "complex_unet", **_FEATURES},
    )
    lifted = _lift(legacy)
    assert lifted["model"]["model_kwargs"] == declared["model"]["model_kwargs"]


def test_a_flat_key_without_a_type_takes_the_constructors_default_type() -> None:
    _, legacy = _flat_snapshot("n2n_k_rep_kernel_m4raw.yaml", {"features": [8]})
    assert _lift(legacy)["model"]["model_kwargs"]["kernel"] == {
        "type": "complex_unet",
        "params": {"features": [8]},
    }


def test_a_flat_key_and_a_node_that_disagree_raise() -> None:
    _, legacy = _flat_snapshot("n2n_k_rep_kernel_m4raw.yaml", {"features": [8]})
    legacy["model"]["model_kwargs"]["kernel"] = {"type": "complex_unet", "params": {"features": [4]}}
    with pytest.raises(ValueError, match=r"kernel\.params\.features=\[4\]; the snapshot cannot say"):
        _lift(legacy)


def test_a_node_defect_in_a_snapshot_raises_with_its_own_message() -> None:
    _, legacy = _flat_snapshot("n2n_k_rep_kernel_m4raw.yaml", {"features": [8]})
    legacy["model"]["model_kwargs"]["kernel"] = {"type": "nope"}
    with pytest.raises(ValueError, match="type 'nope' is not a registered model") as err:
        _lift(legacy)
    assert "No relocation is recorded" not in str(err.value)


def test_a_current_snapshot_round_trips_through_the_resolved_config(tmp_path) -> None:
    from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    declared, legacy = _flat_snapshot(
        "n2n_p_posterior_directions_m4raw.yaml", {"mean_checkpoint": "a.safetensors", **_FEATURES}
    )
    for name, block in (("current", declared), ("legacy", legacy)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({DECLARED_KEY: block, "_ledger": {}}))
        rebuilt = settings_from_resolved_config(path)
        assert misplaced_model_kwargs(rebuilt) == {}
        assert rebuilt.model.model_kwargs["mean"]["params"]["features"] == [32, 64, 128, 256]


# --- the schema classification: declared / stripped / swallowed (step 1) -----------------


def test_a_key_a_var_kwargs_class_swallows_is_judged_and_warned_once(monkeypatch, caplog) -> None:
    """PLANTED: ``time_dim`` lands in ``**kwargs`` and nothing names it."""
    claims = {"time_dim": KeyClaims(), "depth": KeyClaims()}
    judged = _judge(monkeypatch, _VarKwargs, claims)
    assert {k: j.kind for k, j in judged.items()} == {
        "time_dim": KwargClass.SWALLOWED,
        "depth": KwargClass.DECLARED,
    }
    with caplog.at_level(logging.WARNING):
        assert warn_swallowed_model_kwargs("fake", judged) == ["time_dim"]
    (record,) = caplog.records
    assert "fake" in record.getMessage() and "time_dim" in record.getMessage()
    assert "depth" not in record.getMessage()


def test_an_undeclared_key_on_a_strict_class_is_refused_not_warned(monkeypatch, caplog) -> None:
    judged = _judge(monkeypatch, _Strict, {"time_dim": KeyClaims()})
    assert judged["time_dim"].kind is KwargClass.STRIPPED and judged["time_dim"].misplaced
    assert judged["time_dim"].fate.kind is FateKind.REFUSED
    with caplog.at_level(logging.WARNING):
        assert warn_swallowed_model_kwargs("fake", judged) == []
    assert not caplog.records


def test_a_declared_key_is_not_warned(monkeypatch, caplog) -> None:
    judged = _judge(monkeypatch, _VarKwargs, {"depth": KeyClaims()})
    assert judged["depth"].kind is KwargClass.DECLARED
    with caplog.at_level(logging.WARNING):
        warn_swallowed_model_kwargs("fake", judged)
    assert not caplog.records


def test_a_key_the_class_states_it_reads_through_kwargs_is_declared(monkeypatch) -> None:
    claims = {"time_dim": KeyClaims(readership=("read", "G"))}
    assert _judge(monkeypatch, _VarKwargs, claims)["time_dim"].kind is KwargClass.DECLARED


def test_a_stripped_relocated_key_raises_naming_its_owner(monkeypatch) -> None:
    import spectramr.models.registry as registry_mod

    monkeypatch.setattr(registry_mod, "get_model_class", lambda name: _Strict)
    settings = _plant(monkeypatch, {"num_contrasts": KeyClaims()})
    assert judge_model_kwargs(settings)["num_contrasts"].kind is KwargClass.STRIPPED
    with pytest.raises(ValueError, match=r"Article 8\.3.*duplicates data\.multi_contrast"):
        refuse_misplaced_model_kwargs(settings)


def test_an_authored_key_a_row_strips_is_refused_naming_model_type_and_key() -> None:
    """The real kspace_cold_diffusion readership: complex_unet drops ``dropout`` unread."""
    with pytest.raises(ValueError, match=r"model_kwargs\.dropout.*'kspace_cold_diffusion'"):
        refuse_misplaced_model_kwargs(_settings({"dropout": 0.1}))


def test_a_stripped_key_in_a_snapshot_is_dropped_with_a_warning(caplog) -> None:
    """The run that wrote the snapshot built without it, so the rebuilt run is unchanged."""
    with caplog.at_level(logging.WARNING):
        lifted = _lift(_declared({"dropout": 0.1}), "run")
    assert lifted["model"]["model_kwargs"] == _ARM
    assert any("`dropout`" in r.getMessage() for r in caplog.records)


_TABLE = ("table_key",)


class _ReadsByLiteral:
    def __init__(self, depth: int = 4, **kwargs: object) -> None:
        self.a = kwargs.pop("time_dim", None)
        self.b = kwargs["other"]
        self.c = {k: kwargs.get(k) for k in _TABLE}


def test_a_key_read_out_of_kwargs_by_literal_is_declared_and_not_warned(
    monkeypatch, caplog
) -> None:
    """PLANTED: a ``**kwargs`` class that pops, indexes and table-reads keys by literal."""
    names = ("time_dim", "other", "table_key", "unread")
    judged = _judge(monkeypatch, _ReadsByLiteral, {k: KeyClaims() for k in names})
    assert {k: j.kind for k, j in judged.items()} == {
        "time_dim": KwargClass.DECLARED,
        "other": KwargClass.DECLARED,
        "table_key": KwargClass.DECLARED,
        "unread": KwargClass.SWALLOWED,
    }
    with caplog.at_level(logging.WARNING):
        assert warn_swallowed_model_kwargs("fake", judged) == ["unread"]


# --- the keys a strategy reads: moved to its block, for its own model_type only -------------------

_STRATEGY_KEYS = [
    ("disentangled_mri", "enable_pcgrad", True, "training.disentangled.enable_pcgrad"),
    ("disentangled_mri", "dipole_pad_z", 24, "training.disentangled.dipole_pad_z"),
    ("disentangled_mri", "use_fno_epg", True, "training.disentangled.enable_fno_epg"),
    ("disentangled_mri", "learnable_flip_angle", False, "training.disentangled.learnable_flip_angle"),
    ("disentangled_mri", "reference_mode", "random_slab", "training.guided_sr.reference_mode"),
    ("disentangled_mri", "lambda_recon", 10.0, "training.guided_sr.lambda_recon"),
    ("tissue_diffusion_mri", "lambda_noise", 1.0, "training.disentangled_diffusion.lambda_noise"),
]


@pytest.mark.parametrize(("model_type", "key", "value", "home"), _STRATEGY_KEYS)
def test_a_strategy_key_in_model_kwargs_is_refused_naming_its_block(model_type, key, value, home):
    """PLANTED: the old placement of each strategy family raises with the new path."""
    settings = _settings({key: value}, model_type=model_type)
    assert key in misplaced_model_kwargs(settings)
    with pytest.raises(ValueError, match=r"Article 8\.3") as info:
        refuse_misplaced_model_kwargs(settings)
    assert f"moved to {home}" in str(info.value)


@pytest.mark.parametrize(
    ("model_type", "key", "value"),
    [
        ("beta_vae_gan", "lambda_adv", 0.2),
        ("mtf_deapodization", "lambda_noise", 0.05),
        ("bloch_parameter_bottleneck", "learnable_flip_angle", True),
    ],
)
def test_a_constructor_argument_of_the_same_name_is_not_moved(model_type, key, value):
    """The scope is the model_type: another model's constructor still takes the key."""
    assert moved_model_kwargs(model_type, [key]) == {}
    assert key not in misplaced_model_kwargs(_settings({key: value}, model_type=model_type))


def test_a_strategy_key_is_lifted_from_a_snapshot_with_a_warning(caplog) -> None:
    declared = _declared(
        {"enable_pcgrad": True, "dipole_pad_z": 24, "use_fno_epg": True, "fno_epg_weights": "w.pt"},
        model_type="disentangled_mri",
    )
    with caplog.at_level(logging.WARNING):
        lifted = _lift(declared)
    assert lifted["training"]["disentangled"] == {
        "enable_pcgrad": True,
        "dipole_pad_z": 24,
        "enable_fno_epg": True,
        "fno_epg_weights": "w.pt",
    }
    assert "enable_pcgrad" not in lifted["model"]["model_kwargs"]
    assert any("`enable_pcgrad` -> `training.disentangled.enable_pcgrad`" in r.getMessage() for r in caplog.records)
    TrainingSettings.model_validate(lifted)


_HAT = {"type": "hat", "params": {"num_layers": 6, "num_heads": 6}}


def _bare(model_kwargs: dict) -> TrainingSettings:
    """Settings whose ``model_kwargs`` is exactly ``model_kwargs`` (no ``_ARM`` defaults)."""
    raw = _authored({})
    raw["model"]["model_kwargs"] = model_kwargs
    return TrainingSettings.settings_from_dict(raw)


def test_a_hat_node_loads_and_its_flat_spelling_is_refused() -> None:
    assert misplaced_model_kwargs(_bare({"backbone": _HAT, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(_bare({"backbone_type": "hat", "depth": 6}))
    assert set(flat) == {"backbone_type", "depth"}
    assert "backbone.type" in flat["backbone_type"]


@pytest.mark.parametrize("backbone", ["hat", "dit", "unet", "gat_unet", "no_such_backbone"])
def test_an_authored_flat_backbone_type_is_refused_whatever_its_value(backbone: str) -> None:
    flat = misplaced_model_kwargs(_bare({"backbone_type": backbone}))
    assert set(flat) == {"backbone_type"}
    assert "backbone.type" in flat["backbone_type"]


def test_one_arm_never_mixes_the_node_with_a_flat_key_of_its_family() -> None:
    mixed = misplaced_model_kwargs(_bare({"backbone": _HAT, "heads": 6}))
    assert set(mixed) == {"heads"}


def test_a_node_of_an_unmigrated_backbone_is_refused() -> None:
    refused = misplaced_model_kwargs(_bare({"backbone": {"type": "mamba_unet", "params": {}}}))
    assert "backbone.type" in refused


def test_a_transformer_node_loads_and_its_flat_knobs_are_refused() -> None:
    node = {"type": "dit", "params": {"num_layers": 4, "token_stem": "overlap", "patch_size": 4}}
    assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(
        _bare({"backbone": {"type": "dit"}, "token_stem": "overlap", "heads": 4, "mlp_ratio": 4.0})
    )
    assert set(flat) == {"token_stem", "heads", "mlp_ratio"}
    assert "backbone.params.num_heads" in flat["heads"]


def test_the_line_axis_moved_to_the_acquisition_for_the_line_backbones_only() -> None:
    refused = misplaced_model_kwargs(_bare({"backbone": {"type": "kspace_masked"}, "line_axis": -1}))
    assert "data.acquisition.phase_encode_axis" in refused["line_axis"]
    # Another backbone never read it, so it is not this table's to move.
    other = misplaced_model_kwargs(_bare({"backbone": {"type": "complex_unet"}, "line_axis": -1}))
    assert "line_axis" not in other or "phase_encode_axis" not in other["line_axis"]


def test_a_backbone_scoped_move_is_popped_only_for_its_backbones() -> None:
    assert moved_model_kwargs("kspace_cold_diffusion", ["line_axis"], "kspace_ar") == {
        "line_axis": "data.acquisition.phase_encode_axis"
    }
    assert moved_model_kwargs("kspace_cold_diffusion", ["line_axis"], "complex_unet") == {}


_SCORE = {
    "sigma_min": 0.01, "sigma_max": 5.0, "num_steps": 2, "snr": 0.16,
    "corrector_steps": 1, "seed": 0, "channel_mult": [1, 2],
}  # fmt: skip


def test_a_score_mri_node_loads_and_its_flat_knobs_and_dc_weight_are_refused() -> None:
    node = {"type": "score_mri", "params": _SCORE}
    assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": True})) == {}
    flat = misplaced_model_kwargs(
        _bare({"backbone": {"type": "score_mri"}, "score_mri_snr": 0.16, "score_mri_dc_weight": 1.0})
    )
    assert set(flat) == {"score_mri_snr", "score_mri_dc_weight"}
    assert "physics.data_consistency.weight" in flat["score_mri_dc_weight"]
    assert "backbone.params.snr" in flat["score_mri_snr"]


def test_a_score_mri_node_missing_a_required_param_is_refused_at_build() -> None:
    from pydantic import ValidationError

    from spectramr.models.generators.backbone_params import ScoreMRIParams

    with pytest.raises(ValidationError, match="snr"):
        ScoreMRIParams.model_validate({k: v for k, v in _SCORE.items() if k != "snr"})


def test_a_varnet_node_loads_and_its_flat_knobs_are_refused() -> None:
    node = {"type": "diff_varnet", "params": {"num_cascades": 3, "physics_emb_dim": 64}}
    assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(
        _bare({"backbone": {"type": "diff_varnet"}, "num_unrolls": 3, "force_pure_kspace": False})
    )
    assert set(flat) == {"num_unrolls"}
    assert "backbone.params.num_cascades" in flat["num_unrolls"]
    # kan_type belongs to the KAN variant only.
    kan = misplaced_model_kwargs(_bare({"backbone": {"type": "diff_varnet"}, "kan_type": "RBF"}))
    assert "kan_type" not in kan or "backbone.params" not in kan["kan_type"]


def test_the_unrolled_and_solver_nodes_load_and_their_flat_knobs_are_refused() -> None:
    nodes = {
        "e2e_varnet": {"num_cascades": 2, "base_channels": 4, "depth": 2, "sens_maps": "provided"},
        "modl": {"num_cascades": 2, "num_layers": 3},
        "classical_sense": {"regularization": "none", "num_iterations": 30},
    }
    for name, params in nodes.items():
        node = {"type": name, "params": params}
        assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(
        _bare({"backbone": {"type": "classical_sense"}, "classical_levels": 3, "classical_lambda": 0.1})
    )
    assert "backbone.params.num_wavelet_levels" in flat["classical_levels"]
    assert "backbone.params.regularization_weight" in flat["classical_lambda"]
    modl = misplaced_model_kwargs(_bare({"backbone": {"type": "modl"}, "modl_features": 4}))
    assert "backbone.params.base_channels" in modl["modl_features"]


def test_the_image_domain_unet_nodes_load_and_their_flat_knobs_are_refused() -> None:
    ref = {"type": "reference_guided_unet", "params": {"depth": 2, "num_heads": 2}}
    assert misplaced_model_kwargs(_bare({"backbone": ref, "force_pure_kspace": False})) == {}
    sense = {"type": "sense_combined_unet", "params": {}}
    assert misplaced_model_kwargs(_bare({"backbone": sense, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(_bare({"backbone": {"type": "reference_guided_unet"}, "levels": 2}))
    assert "backbone.params.depth" in flat["levels"]


def test_the_swin_and_vit_nodes_load_and_their_flat_knobs_are_refused() -> None:
    nodes = {
        "swin_transformer": {"depths": [2, 2], "dropout": 0.1},
        "swinir": {"window_size": 8, "upscale": 1},
        "restormer": {"num_heads": 4},
        "vision_transformer": {"patch_size": 8},
    }
    for name, params in nodes.items():
        node = {"type": name, "params": params}
        assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(_bare({"backbone": {"type": "swinir"}, "drop_rate": 0.1, "heads": 2}))
    assert "backbone.params.dropout" in flat["drop_rate"]
    assert "heads" not in flat or "backbone.params" not in flat["heads"]  # restormer's, not swinir's
    assert "backbone.params.num_heads" in misplaced_model_kwargs(
        _bare({"backbone": {"type": "restormer"}, "heads": 2})
    )["heads"]


def test_the_conv_and_hybrid_nodes_load_and_their_flat_knobs_are_refused() -> None:
    nodes = {
        "swin_diff_rec": {"swin_depth": 2, "num_heads": 4, "window_size": 4},
        "swin_diff_rec_kan": {"kan_type": "RBF", "kan_num_grids": 4},
        "nafnet": {"enc_blk_nums": [1, 1], "middle_blk_num": 1, "dec_blk_nums": [1, 1]},
        "vision_mamba": {"hidden_dim": 64},
    }
    for name, params in nodes.items():
        node = {"type": name, "params": params}
        assert misplaced_model_kwargs(_bare({"backbone": node, "force_pure_kspace": False})) == {}
    flat = misplaced_model_kwargs(
        _bare({"backbone": {"type": "swin_diff_rec"}, "swin_heads": 4, "swin_window_size": 4})
    )
    assert "backbone.params.num_heads" in flat["swin_heads"]
    assert "backbone.params.window_size" in flat["swin_window_size"]


def test_a_dead_flat_key_is_refused_as_unbuilt_not_moved() -> None:
    refused = misplaced_model_kwargs(_bare({"backbone": {"type": "vision_mamba"}, "mamba_depth": 4}))
    assert "no depth parameter" in refused["mamba_depth"]


@pytest.mark.parametrize("key", ["modl_num_unrolls", "use_checkpoint", "e2e_varnet_chans"])
def test_a_flat_key_no_field_declares_is_refused_for_the_k_space_generator(key) -> None:
    judged = judge_model_kwargs(_settings({key: 5}))[key]
    assert judged.kind is KwargClass.STRIPPED and judged.misplaced  # a snapshot drops it
    with pytest.raises(ValueError, match=key):  # authored YAML refuses it
        refuse_misplaced_model_kwargs(_settings({key: 5}))


@pytest.mark.parametrize("key", ["reverse_decay_envelope", "kspace_feature_norm"])
def test_a_key_the_generator_declares_is_not_refused(key) -> None:
    assert judge_model_kwargs(_settings({key: "none"}))[key].kind is not KwargClass.REFUSED


@pytest.mark.parametrize(
    ("backbone", "stray", "owner"),
    [
        ("modl", "e2e_varnet_chans", "e2e_varnet"),
        ("e2e_varnet", "modl_layers", "modl"),
        ("complex_unet", "modl_layers", "modl"),
        ("complex_unet", "score_mri_sigma_min", "score_mri"),
    ],
)
def test_the_judge_names_the_backbone_that_reads_a_foreign_prefixed_key(
    backbone, stray, owner
) -> None:
    kwargs = {"backbone": {"type": backbone, "params": {}}, stray: 4}
    judged = judge_model_kwargs(_settings(kwargs))[stray]
    assert judged.kind is KwargClass.STRIPPED and judged.misplaced
    assert f"read only by backbone_type: {owner} (got {backbone!r})" in judged.message
    with pytest.raises(ValueError, match=f"read only by backbone_type: {owner}"):
        refuse_misplaced_model_kwargs(_settings(kwargs))


def test_a_dead_key_loads_from_a_snapshot_with_a_warning_but_authored_yaml_refuses_it(caplog) -> None:
    settings = _settings({"n_diffusion_steps": 4})
    with pytest.raises(ValueError, match=r"model_kwargs\.n_diffusion_steps never reaches"):
        refuse_misplaced_model_kwargs(settings)
    with caplog.at_level(logging.WARNING):
        lifted = _lift(_declared({"n_diffusion_steps": 4}), "run")
    assert lifted["model"]["model_kwargs"] == _ARM
    assert any("`n_diffusion_steps`" in r.getMessage() for r in caplog.records)
