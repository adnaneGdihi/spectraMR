"""The reverse_shootout arms are C0 with another reverse process, and cover every one there is.

The control of ``experiments/inprogress/kspace_filling/reverse_shootout/`` is its ``single_call`` arm:
``relaunch_c0/experiment_11_c0.yaml`` with every seed from the SeedPlan and
``network_log_scale: matched`` and coil maps from 24 readout rows (``acs_rows``). C0 pins ``mask_seed``, which
draws other masks than ``run.seeds.mask`` at the same number, so C0 is not the control. Each arm names the arm it is read against (``metadata.baseline``) and may differ from it only in the
keys listed here; the registries of reverse options must all be reached by some arm.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.renames import RENAMES
from spectramr.config.settings import TrainingSettings
from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES
from spectramr.models.diffusion.reverse_physics_constants import (
    VALID_DC_TRUST,
    VALID_DECAY_ENVELOPES,
    VALID_OBSERVED_INPUT,
    VALID_PROJECTIONS,
    VALID_REVERSE_DC,
)
from spectramr.models.losses.weights import build_loss_weight_table
from tests.audit.test_kspace_relaunch_c0_cohort_diff import _resolved, differing_keys
from tests.utils.corpus import tracked_yamls

_KSPACE = Path(__file__).resolve().parents[2] / "experiments" / "inprogress" / "kspace_filling"
_COHORT = _KSPACE / "reverse_shootout"
_CAMPAIGN = _KSPACE.parents[1] / "campaigns" / "kspace_filling_m4raw_reverse_shootout.yaml"
_C0 = "experiment_11_c0"
_PREFIX = "experiment_11_c0_rev_"
_CONTROL = f"{_PREFIX}single_call"

_MK = "model.model_kwargs."
_MODE = f"{_MK}reverse_sampling_mode"
_ENVELOPE = f"{_MK}reverse_decay_envelope"
_PROJECTION = f"{_MK}reverse_projection"
_CLIP = f"{_MK}reverse_clip_ratio"
_DC = "physics.data_consistency."
_BLEND_DC = frozenset(
    {
        f"{_DC}method",
        f"{_DC}weight",
        f"{_DC}guard_radius",
        "losses.reconstruction.lambda_pre_dc_acquired",
    }
)

#: Arm -> (the arm it is read against, the resolved keys it may change). A key the reverse mode
#: refuses to run with is listed with the mode and named in the arm's YAML comment.
ARMS: dict[str, tuple[str, frozenset[str]]] = {
    "single_call": (
        _C0,
        frozenset(
            {
                "physics.coil_processing.estimation.acs_rows",
                "undersampling.mask_seed",
                f"{_MK}network_log_scale",
                f"{_MK}sampler_seed",
                "run.seeds.mask",
                "run.seeds.strict",
            }
        ),
    ),
    "additive": (_CONTROL, frozenset({_MODE, _ENVELOPE, _CLIP})),
    "additive_normalized": (_CONTROL, frozenset({_MODE})),
    "replace_freeze": (
        f"{_PREFIX}replace_freeze_dc",
        frozenset(
            {_MODE, _ENVELOPE, f"{_DC}method", f"{_DC}guard_radius", f"{_DC}noise_sigma_source"}
        ),
    ),
    "replace_freeze_dc": (_CONTROL, frozenset({_MODE})),
    "replace_freeze_dc_t0": (f"{_PREFIX}replace_freeze_dc", frozenset({_MODE})),
    "reveal_refine": (
        f"{_PREFIX}replace_freeze_dc",
        frozenset({_MODE, f"{_MK}reverse_refine_alpha"}),
    ),
    "support_ordered": (
        f"{_PREFIX}replace_freeze_dc",
        frozenset({_MODE, f"{_MK}reverse_support_radius"}),
    ),
    "measurement_input": (
        f"{_PREFIX}replace_freeze_dc",
        frozenset({f"{_MK}reverse_observed_input"}),
    ),
    "unconstrained": (f"{_PREFIX}replace_freeze_dc", frozenset({f"{_MK}reverse_dc"})),
    "envelope_off": (_CONTROL, frozenset({_ENVELOPE})),
    "envelope_batch_pooled": (_CONTROL, frozenset({_ENVELOPE})),
    "envelope_radial": (_CONTROL, frozenset({_ENVELOPE})),
    "envelope_batch_pooled_radial": (_CONTROL, frozenset({_ENVELOPE})),
    "envelope_directional": (_CONTROL, frozenset({_ENVELOPE})),
    "spirit": (_CONTROL, frozenset({_PROJECTION})),
    "joint_tv": (_CONTROL, frozenset({_PROJECTION})),
    "noise_adaptive": (_CONTROL, _BLEND_DC),
    "fitted_trust": (f"{_PREFIX}noise_adaptive", frozenset({f"{_MK}reverse_dc_trust"})),
}

#: C0 still carries a category block whose weights are all zero. The arms leave it out; the loss-weight test below shows the objective does not move.
_RETIRED_IN_C0 = ("losses.physics.",)

#: Reverse option -> (its registry, the value an arm that omits the key runs).
#: ``reverse_noise_order`` is absent: it needs ``sampler_sigma > 0``, which a training arm may not
#: declare because the training forward never injects that noise.
OPTIONS: dict[str, tuple[frozenset[str], str | None]] = {
    "reverse_sampling_mode": (VALID_REVERSE_MODES, None),
    "reverse_decay_envelope": (VALID_DECAY_ENVELOPES, "off"),
    "reverse_projection": (VALID_PROJECTIONS, "none"),
    "reverse_dc_trust": (VALID_DC_TRUST, "measured"),
    "reverse_dc": (VALID_REVERSE_DC, "per_step"),
    "reverse_observed_input": (VALID_OBSERVED_INPUT, "state"),
}


def _path(stem: str) -> Path:
    return (_KSPACE / "relaunch_c0" if stem == _C0 else _COHORT) / f"{stem}.yaml"


def _yaml(stem: str) -> dict:
    return yaml.safe_load(_path(stem).read_text())


def uncovered(option: str, model_kwargs: Iterable[dict]) -> set[str]:
    """The registered values of ``option`` that none of ``model_kwargs`` runs."""
    registry, default = OPTIONS[option]
    return set(registry) - {kwargs.get(option, default) for kwargs in model_kwargs}


def _cohort_kwargs() -> list[dict]:
    return [_yaml(s)["model"]["model_kwargs"] for s in (_PREFIX + a for a in ARMS)]


def test_the_folder_holds_exactly_the_declared_arms() -> None:
    assert {p.stem for p in tracked_yamls(_COHORT)} == {_PREFIX + arm for arm in ARMS}


def test_the_campaign_runs_every_arm_against_its_reference() -> None:
    entries = CampaignConfigSchema.from_yaml(str(_CAMPAIGN)).enabled_experiments
    assert {e.name: e.compare_to for e in entries} == {
        _PREFIX + arm: [] if _PREFIX + arm == _CONTROL else [reference]
        for arm, (reference, _) in ARMS.items()
    }
    assert all(_KSPACE.parents[2] / e.config == _path(e.name) for e in entries)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_differs_from_its_reference_only_in_its_reverse_process(arm: str) -> None:
    reference, allowed = ARMS[arm]
    stem = _PREFIX + arm
    if stem != _CONTROL:
        assert _yaml(stem)["metadata"]["baseline"] == reference
    differing = differing_keys(_resolved(_path(reference)), _resolved(_path(stem)))
    assert {key for key in differing if not key.startswith(_RETIRED_IN_C0)} == allowed


def _weights(stem: str) -> tuple[dict[str, float], frozenset[str]]:
    table = build_loss_weight_table(TrainingSettings.from_yaml(str(_path(stem))).losses)
    weights = {name: spec.weight for name, spec in table.items() if spec.weight}
    return weights, table.warmup_losses


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_trains_the_objective_of_its_reference(arm: str) -> None:
    weights, warmup = _weights(_PREFIX + arm)
    reference, reference_warmup = _weights(ARMS[arm][0])
    if arm == "noise_adaptive":
        assert weights.pop("pre_dc_acquired") == 0.5
    assert (weights, warmup) == (reference, reference_warmup)


def undeclared_keys(path: Path) -> list[str]:
    """Keys of a v1.0 arm that the schema does not declare or has renamed, as dotted paths."""

    def walk(model: object, raw: dict, prefix: str) -> list[str]:
        found: list[str] = []
        for key, value in raw.items():
            path = f"{prefix}{key}"
            if path in RENAMES or key not in type(model).model_fields:
                found.append(path)
            elif isinstance(value, dict) and isinstance(getattr(model, key), BaseModel):
                found += walk(getattr(model, key), value, f"{path}.")
        return found

    # config_version binds onto run.config_version; metadata.role is read by the held-out-test witness.
    found = walk(TrainingSettings.from_yaml(str(path)), yaml.safe_load(path.read_text()), "")
    return sorted(set(found) - {"config_version", "metadata.role"})


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_is_strict_v1(arm: str) -> None:
    doc = _yaml(_PREFIX + arm)
    assert doc["config_version"] == CANONICAL_CONFIG_VERSION
    assert undeclared_keys(_path(_PREFIX + arm)) == []
    categories = {k for k in doc["losses"] if k not in {"kspace_losses", "policy"}}
    assert categories == {"reconstruction"}


def test_a_planted_undeclared_key_is_caught(tmp_path: Path) -> None:
    doc = _yaml(_PREFIX + "spirit")
    doc["training"]["planted_knob"] = 4
    planted = tmp_path / "arm.yaml"
    planted.write_text(yaml.safe_dump(doc))
    assert undeclared_keys(planted) == ["training.planted_knob"]


@pytest.mark.parametrize("option", sorted(OPTIONS))
def test_every_registered_reverse_process_has_an_arm(option: str) -> None:
    assert uncovered(option, _cohort_kwargs()) == set()


@pytest.mark.parametrize("option", sorted(OPTIONS))
def test_a_planted_missing_process_is_caught(option: str) -> None:
    registry, default = OPTIONS[option]
    dropped = next(value for value in sorted(registry) if value != default)
    kept = [k for k in _cohort_kwargs() if k.get(option, default) != dropped]
    assert uncovered(option, kept) == {dropped}
