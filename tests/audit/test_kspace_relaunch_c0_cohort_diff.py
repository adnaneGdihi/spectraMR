"""The relaunch_c0 arms differ from their control only in the factor each declares.

``experiments/inprogress/kspace_filling/relaunch_c0/`` is the Phase 3 relaunch of the M4Raw
k-space cohort (campaign review, P3.3): one control, ``experiment_11_c0``, and one-factor arms read
against it across seeds. A key that drifts on one arm makes its comparison with C0 unattributable,
and no schema check sees it. This test resolves every arm through ``TrainingSettings`` (no model is
built), diffs it against the resolved C0 and requires the differing keys to equal the arm's
declared factor plus its run identity.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from tests.utils.corpus import tracked_yamls

_COHORT = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "inprogress"
    / "kspace_filling"
    / "relaunch_c0"
)
_CONTROL = "experiment_11_c0"
_SEED = re.compile(r"_seed(\d+)$")

#: Keys that name the run rather than configure it; they differ on every arm.
_IDENTITY = frozenset(
    {
        "logging.identity.experiment",
        "logging.sinks.dir",
        "loss_logging.output_dir",
        "metrics.output_dir",
        "training.output_dir",
        "reporting.method_name",
    }
)

#: The declared factor of each arm, as resolved config paths. A consequence of the factor that the
#: arm cannot run without is listed with it and named in the arm's YAML comment.
FACTORS: dict[str, frozenset[str]] = {
    _CONTROL: frozenset(),
    "experiment_11_c0_opt_eps8_lr2e5": frozenset({"optimization.optimizer.learning_rate"}),
    "experiment_11_c0_opt_eps6_lr5e5": frozenset({"optimization.optimizer.kwargs.eps"}),
    "experiment_11_c0_dc_hard": frozenset(
        {
            "physics.data_consistency.method",
            "physics.data_consistency.guard_radius",
            "physics.data_consistency.noise_sigma_source",
        }
    ),
    "experiment_11_c0_dc_wiener_fixed_beta": frozenset(
        {
            "model.model_kwargs.wiener_learnable_beta",
            "physics.data_consistency.method",
            "physics.data_consistency.guard_radius",
            "losses.reconstruction.lambda_pre_dc_acquired",
        }
    ),
    "experiment_11_c0_attn_dual_domain": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_attn_hermitian_null_space": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_attn_wavelet_freq": frozenset(
        {
            "model.model_kwargs.attention_type",
            "model.model_kwargs.kan_dual_domain_kwargs.num_levels",
        }
    ),
    "experiment_11_c0_attn_null_space_dual_domain": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_attn_sparse": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_attn_channel": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_attn_bridge_only": frozenset({"model.model_kwargs.attention_type"}),
    "experiment_11_c0_output_residual_input": frozenset({"model.model_kwargs.output_residual"}),
    "experiment_11_c0_mask_random": frozenset(
        {
            "undersampling.acceleration_type",
            "undersampling.allow_non_acquirable_mask",
            # random reads no density_power, so the arm declares none (the schema default dumps).
            "undersampling.density_power",
            "undersampling.mask_direction",
        }
    ),
}

_ARMS = tracked_yamls(_COHORT)


def _flat(node: object, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for key, value in node.items():
            out.update(_flat(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: node}


def _resolved(path: Path) -> dict[str, object]:
    return _flat(TrainingSettings.from_yaml(str(path)).model_dump(mode="json"))


def differing_keys(control: dict[str, object], arm: dict[str, object]) -> set[str]:
    """Configuration keys whose resolved value differs, run identity and metadata excluded."""
    keys = control.keys() | arm.keys()
    return {
        k
        for k in keys
        if control.get(k) != arm.get(k) and k not in _IDENTITY and not k.startswith("metadata.")
    }


def _declared(stem: str) -> frozenset[str]:
    base = _SEED.sub("", stem)
    assert base in FACTORS, f"{stem}: no declared factor; add {base!r} to FACTORS"
    return FACTORS[base] | ({"run.seed"} if _SEED.search(stem) else frozenset())


@pytest.fixture(scope="module")
def control() -> dict[str, object]:
    return _resolved(_COHORT / f"{_CONTROL}.yaml")


def test_every_declared_arm_exists() -> None:
    stems = {p.stem for p in _ARMS}
    assert set(FACTORS) <= stems, sorted(set(FACTORS) - stems)


@pytest.mark.parametrize("arm", _ARMS, ids=[p.stem for p in _ARMS])
def test_arm_differs_from_c0_only_in_its_factor(arm: Path, control: dict[str, object]) -> None:
    resolved = _resolved(arm)
    assert differing_keys(control, resolved) == _declared(arm.stem)
    seed = _SEED.search(arm.stem)
    assert resolved["run.seed"] == (int(seed.group(1)) if seed else 42)


def test_a_planted_extra_key_is_caught(control: dict[str, object]) -> None:
    planted = dict(control, **{"validation.loader.num_batches": 15})
    assert differing_keys(control, planted) == {"validation.loader.num_batches"}
    assert differing_keys(control, planted) != _declared(_CONTROL)
