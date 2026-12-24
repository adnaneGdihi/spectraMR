"""The judge reads child nodes through the one rule set: dotted keys, owners, and refusals."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.child_node_judge import judge_child_nodes
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    KwargClass,
    judge_model_kwargs,
    refuse_misplaced_model_kwargs,
    warn_swallowed_model_kwargs,
)
from tests.utils.tiny_children import register_tiny

ARMS = Path(__file__).resolve().parents[4] / "experiments/inprogress/n2n_repetition"
_KERNEL = "n2n_k_rep_kernel_m4raw.yaml"
_POSTERIOR = "n2n_p_posterior_directions_m4raw.yaml"


def _arm(name: str, **model_kwargs: object) -> TrainingSettings:
    settings = TrainingSettings.from_yaml(ARMS / name)
    merged = {**settings.model.model_kwargs, **model_kwargs}
    return settings.model_copy(
        update={"model": settings.model.model_copy(update={"model_kwargs": merged})}
    )


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def test_declared_params_are_judged_with_dotted_keys_and_the_childs_owner() -> None:
    judged = judge_child_nodes(
        "_tiny_parent",
        {"child": {"type": "_tiny_loose", "params": {"width": 2, "extra": 1}}},
    )
    assert judged["child.params.width"].kind is KwargClass.DECLARED
    swallowed = judged["child.params.extra"]
    assert swallowed.kind is KwargClass.SWALLOWED and swallowed.owner == "_tiny_loose"


@pytest.mark.parametrize(
    ("node", "key", "needle"),
    [
        ({"type": "_nope"}, "child.type", "not a registered model"),
        (
            {"type": "_tiny_strict", "params": {"nope": 1}},
            "child.params.nope",
            "declares no parameter",
        ),
        ({"type": "_tiny_needy"}, "child.params", "requires ['depth']"),
        ({"type": "_tiny_disc"}, "child.type", "registered as a discriminator"),
        (
            {"type": "_tiny_strict", "params": {"in_channels": 1}},
            "child.params.in_channels",
            "forced",
        ),
        ("_tiny_strict", "child", "must be {type, params}"),
    ],
)
def test_every_defect_shape_is_a_misplaced_refusal_at_its_dotted_key(node, key, needle) -> None:
    judged = judge_child_nodes("_tiny_parent", {"child": node})
    assert judged[key].kind is KwargClass.REFUSED and judged[key].misplaced
    assert needle in judged[key].message


def test_an_unregistered_parent_judges_nothing() -> None:
    assert judge_child_nodes("_not_registered", {"child": {"type": "x"}}) == {}


def test_a_real_arms_nodes_pass_the_build_refusal() -> None:
    judged = refuse_misplaced_model_kwargs(_arm(_KERNEL))
    assert judged["kernel.params.features"].owner == "complex_unet"
    assert judged["window_size"].kind is KwargClass.DECLARED


@pytest.mark.parametrize(
    ("arm", "model_kwargs", "needle"),
    [
        (
            _POSTERIOR,
            {"features": [8]},
            "moved into mean.params.features and direction.params.features",
        ),
        (_POSTERIOR, {"mean_model_type": "complex_unet"}, "moved into mean.type"),
        (
            _POSTERIOR,
            {"mean_checkpoint": "a.safetensors"},
            "moved to model.warm_start.mean_checkpoint",
        ),
        (_KERNEL, {"kernel_model_type": "complex_unet"}, "moved into kernel.type"),
        (_KERNEL, {"window": 7}, "renamed window_size"),
        (_KERNEL, {"attention_type": "none"}, "moved into kernel.params.attention_type"),
        (_KERNEL, {"kernel": {"type": "nope"}}, "kernel_prediction_denoiser.kernel: type 'nope'"),
        (
            _KERNEL,
            {"kernel": {"type": "complex_unet", "params": {"feature_domain": "kspace"}}},
            "kernel.params.feature_domain is set by the parent (forced)",
        ),
        (_POSTERIOR, {"mean": {"type": "complex_unet", "params": {"in_channels": 8}}}, "forced"),
    ],
)
def test_an_old_spelling_or_a_bad_node_in_authored_yaml_is_refused(
    arm, model_kwargs, needle
) -> None:
    with pytest.raises(ValueError, match=r"Article 8\.3") as err:
        refuse_misplaced_model_kwargs(_arm(arm, **model_kwargs))
    assert needle in str(err.value)


def test_a_missing_params_block_is_not_a_defect_and_a_swallowed_param_warns_once_per_owner(
    caplog,
) -> None:
    settings = _arm(_KERNEL, kernel={"type": "complex_unet", "params": {"not_read_anywhere": 1}})
    judged = judge_model_kwargs(settings)
    assert judged["kernel.params.not_read_anywhere"].kind is KwargClass.SWALLOWED
    with caplog.at_level(logging.WARNING):
        keys = warn_swallowed_model_kwargs("kernel_prediction_denoiser", judged)
    assert keys == ["kernel.params.not_read_anywhere"]
    (record,) = [r for r in caplog.records if "takes **kwargs" in r.getMessage()]
    assert "complex_unet" in record.getMessage()


def test_the_forward_process_node_refuses_a_forced_key_and_another_process_knob() -> None:
    from spectramr.infrastructure.builders.child_node_judge import judge_child_nodes
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    node = {"type": "cartesian_mask", "params": {"max_acceleration": 4, "num_spokes": 8}}
    judged = judge_child_nodes("kspace_cold_diffusion", {"process": node})
    assert set(judged) == {"process.params.max_acceleration", "process.params.num_spokes"}
    ok = {"type": "golden_angle_spokes", "params": {"num_spokes": 8}}
    assert judge_child_nodes("kspace_cold_diffusion", {"process": ok}) != {}
    assert all(j.kind.value != "refused" for j in judge_child_nodes("kspace_cold_diffusion", {"process": ok}).values())
