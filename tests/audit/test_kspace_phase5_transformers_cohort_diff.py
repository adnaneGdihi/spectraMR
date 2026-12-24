"""The phase5_transformers arms differ from C5 only in their factor, and C5 from C0 only in the recipe.

``experiments/inprogress/kspace_filling/phase5_transformers/`` holds the Phase 5 transformer arms of
the M4Raw k-space cohort (``SPEC_PHASE5_TRANSFORMERS.md`` section 8): the control C5, which is C0
under the transformer optimiser recipe, at two learning rates, and the DiT-image and Line arms at
each. A key that drifts on one arm makes its comparison with C5 unattributable, and no schema check
sees it. Every arm is resolved through ``TrainingSettings`` (no model is built) and diffed against
the resolved C5; C5 itself is diffed against the resolved C0. The narrow C5 controls are width
variants of C5: compute-matched (``w16``, ``w7``) and about half that compute (``w5``); the DiT-image
controls ``w16_noise`` and ``w11_noise`` also read DiT-image's linear noise units. The units control
(``noise``) is a one-key variant of C5.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.audit.test_kspace_relaunch_c0_cohort_diff import _resolved, differing_keys
from tests.utils.corpus import tracked_yamls

_KSPACE = Path(__file__).resolve().parents[2] / "experiments" / "inprogress" / "kspace_filling"
_COHORT = _KSPACE / "phase5_transformers"
_C0 = _KSPACE / "relaunch_c0" / "experiment_11_c0.yaml"
_CONTROL = "experiment_11_c5"
_SEED = re.compile(r"_seed(\d+)$")

_LR = "optimization.optimizer.learning_rate"
_MK = "model.model_kwargs."
_WIDTH = f"{_MK}base_channels"
_UNITS = f"{_MK}network_kspace_units"

#: The transformer recipe that turns C0 into C5 (spec section 8).
RECIPE: frozenset[str] = frozenset(
    {
        "optimization.scheduler.warmup_steps",
        "optimization.optimizer.weight_decay",
        _LR,
        "optimization.gradient.clip.value",
        f"{_MK}network_log_compress",
        f"{_MK}network_kspace_units",
    }
)

# num_res_blocks: C5's complex_unet reads it; the dit and kspace_masked arms may not declare it.
_BACKBONE = f"{_MK}backbone."
_DIT = frozenset(
    {
        f"{_BACKBONE}type",
        f"{_BACKBONE}params.num_layers",
        f"{_BACKBONE}params.patch_size",
        f"{_BACKBONE}params.token_stem",
        f"{_BACKBONE}params.token_tail",
    }
    | {
        _MK + k
        for k in (
            "force_pure_kspace",
            "network_kspace_units",
            "base_channels",
            "kspace_feature_norm",
            "num_res_blocks",
        )
    }
)
_LINE = frozenset(
    {
        f"{_BACKBONE}type",
        f"{_BACKBONE}params.num_layers",
        f"{_BACKBONE}params.token_positions",
    }
    | {_MK + k for k in ("base_channels", "kspace_feature_norm", "num_res_blocks")}
)

#: The declared factor of each arm against C5 (lr 1e-4), as resolved config paths.
FACTORS: dict[str, frozenset[str]] = {
    _CONTROL: frozenset(),
    "experiment_11_c5_lr3e4": frozenset({_LR}),
    "experiment_11_c5_dit_image": _DIT,
    "experiment_11_c5_dit_image_lr3e4": _DIT | {_LR},
    "experiment_11_c5_line_masked": _LINE,
    "experiment_11_c5_line_masked_lr3e4": _LINE | {_LR},
    # FLOP-matched narrow controls (w16 ~ DiT-image, w7 ~ Line) and the units control.
    "experiment_11_c5_w16": frozenset({_WIDTH}),
    "experiment_11_c5_w16_lr3e4": frozenset({_WIDTH, _LR}),
    "experiment_11_c5_w7": frozenset({_WIDTH}),
    "experiment_11_c5_w7_lr3e4": frozenset({_WIDTH, _LR}),
    "experiment_11_c5_noise": frozenset({_UNITS}),
    # DiT-image's controls at its linear noise units: matched (w16_noise) and half compute (w11_noise);
    # Line's half-compute control at its units (w5).
    "experiment_11_c5_w16_noise": frozenset({_WIDTH, _UNITS}),
    "experiment_11_c5_w16_noise_lr3e4": frozenset({_WIDTH, _UNITS, _LR}),
    "experiment_11_c5_w11_noise": frozenset({_WIDTH, _UNITS}),
    "experiment_11_c5_w11_noise_lr3e4": frozenset({_WIDTH, _UNITS, _LR}),
    "experiment_11_c5_w5": frozenset({_WIDTH}),
    "experiment_11_c5_w5_lr3e4": frozenset({_WIDTH, _LR}),
}

_ARMS = tracked_yamls(_COHORT)


def _declared(stem: str) -> frozenset[str]:
    base = _SEED.sub("", stem)
    assert base in FACTORS, f"{stem}: no declared factor; add {base!r} to FACTORS"
    return FACTORS[base] | ({"run.seed"} if _SEED.search(stem) else frozenset())


@pytest.fixture(scope="module")
def control() -> dict[str, object]:
    return _resolved(_COHORT / f"{_CONTROL}.yaml")


def test_every_declared_arm_exists_with_three_seeds() -> None:
    stems = {p.stem for p in _ARMS}
    expected = {f"{arm}{s}" for arm in FACTORS for s in ("", "_seed43", "_seed44")}
    assert stems == expected, sorted(stems ^ expected)


def test_c5_differs_from_c0_only_in_the_recipe(control: dict[str, object]) -> None:
    assert differing_keys(_resolved(_C0), control) == RECIPE


@pytest.mark.parametrize("arm", _ARMS, ids=[p.stem for p in _ARMS])
def test_arm_differs_from_c5_only_in_its_factor(arm: Path, control: dict[str, object]) -> None:
    resolved = _resolved(arm)
    assert differing_keys(control, resolved) == _declared(arm.stem)
    seed = _SEED.search(arm.stem)
    assert resolved["run.seed"] == (int(seed.group(1)) if seed else 42)


@pytest.mark.parametrize(
    "kind", ["dit_image", "line_masked", "w16", "w7", "w16_noise", "w11_noise", "w5"]
)
def test_lr3e4_arm_differs_from_c5_lr3e4_only_in_its_backbone(kind: str) -> None:
    arm = _resolved(_COHORT / f"experiment_11_c5_{kind}_lr3e4.yaml")
    base = _resolved(_COHORT / "experiment_11_c5_lr3e4.yaml")
    assert differing_keys(base, arm) == FACTORS[f"experiment_11_c5_{kind}"]


@pytest.mark.parametrize("lr", ["", "_lr3e4"])
def test_w16_noise_differs_from_w16_only_in_the_units(lr: str) -> None:
    # The campaign reads w16 against w16_noise as the units effect at DiT-image's compute.
    w16 = _resolved(_COHORT / f"experiment_11_c5_w16{lr}.yaml")
    w16_noise = _resolved(_COHORT / f"experiment_11_c5_w16_noise{lr}.yaml")
    assert differing_keys(w16, w16_noise) == {_UNITS}


def test_a_planted_extra_key_is_caught(control: dict[str, object]) -> None:
    planted = dict(control, **{"data.loader.batch_size": 2})
    assert differing_keys(control, planted) == {"data.loader.batch_size"}
    assert differing_keys(control, planted) != _declared(_CONTROL)
